//! Regression coverage for the memtable budget enforcement.
//!
//! The bug: `Options::max_memtable_size` sized only the artmap arena, which
//! stores structural nodes and the `Vec` handles of keys/values. The key and
//! value payloads live in heap allocations outside the arena, so for batches of
//! large values the arena cursor stayed far below the configured limit and the
//! active memtable never rotated; one table accumulated the whole write stream
//! and the process RSS grew past 200 MiB at a 16 MiB quota. The fix charges each
//! applied batch's logical key/value payload to the memtable and rotates on that
//! durable budget (the artmap worst-case estimate still guards the arena), and
//! the stall controller bounds the queued byte backlog with
//! `memtable_stall_threshold * max_memtable_size`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use crate::batch::Batch;
use crate::memtable::MemTable;
use crate::stall::{StallCounts, StallThresholds, WriteStallController, WriteStallCountProvider};
use crate::{Options, Tree};

/// A provider whose counts a test can move, including the byte backlog.
struct ByteMockProvider {
	memtables: std::sync::atomic::AtomicUsize,
	bytes: AtomicU64,
	l0: std::sync::atomic::AtomicUsize,
}

impl ByteMockProvider {
	fn new(memtables: usize, bytes: u64) -> Arc<Self> {
		Arc::new(Self {
			memtables: std::sync::atomic::AtomicUsize::new(memtables),
			bytes: AtomicU64::new(bytes),
			l0: std::sync::atomic::AtomicUsize::new(0),
		})
	}

	fn set(&self, memtables: usize, bytes: u64) {
		self.memtables.store(memtables, Ordering::Release);
		self.bytes.store(bytes, Ordering::Release);
	}
}

impl WriteStallCountProvider for ByteMockProvider {
	fn get_stall_counts(&self) -> StallCounts {
		StallCounts {
			immutable_memtables: self.memtables.load(Ordering::Acquire),
			immutable_memtable_bytes: self.bytes.load(Ordering::Acquire),
			l0_files: self.l0.load(Ordering::Acquire),
		}
	}
}

async fn wait_until<F>(mut pred: F, timeout: Duration) -> bool
where
	F: FnMut() -> bool,
{
	let start = std::time::Instant::now();
	while start.elapsed() < timeout {
		if pred() {
			return true;
		}
		// Yield to the runtime so the spawned stall-check task gets polled.
		tokio::time::sleep(Duration::from_millis(5)).await;
	}
	pred()
}

#[test]
fn memtable_budget_charges_payload_and_gates_rotation() {
	// A 64 KiB budget/arena. A batch of eight 2 KiB values has an estimate well
	// above the arena's structural cost but its payload is real heap memory the
	// arena cursor never counts.
	let mt = MemTable::new(64 * 1024);
	assert_eq!(mt.charged_bytes(), 0);

	let mut batch = Batch::new(0);
	for i in 0..8u32 {
		let key = format!("key{i:04}").into_bytes();
		let value = vec![0xABu8; 2048];
		batch.add_record(crate::InternalKeyKind::Set, key, Some(value), 0).unwrap();
	}
	let estimate = batch.memtable_size_estimate();
	assert!(estimate > 8 * 2048, "estimate must include value payload: {estimate}");
	// The durable budget charge is the logical key/value payload, not the
	// worst-case arena reservation.
	let logical = batch.logical_memtable_bytes();
	assert_eq!(logical, 8 * 2048 + 8 * "key0000".len() as u64);

	// The first batch fits the budget and is applied in full.
	assert!(mt.budget_can_fit(logical));
	mt.add(&batch).unwrap();
	assert_eq!(mt.charged_bytes(), logical);

	// After a few batches the durable logical charge reaches the quota even
	// though the arena itself is still mostly empty: the budget gate (not the
	// arena cursor) is what says the table must rotate.
	let mut applied = 1usize;
	while mt.budget_can_fit(logical) && applied < 16 {
		mt.add(&batch).unwrap();
		applied += 1;
	}
	assert!(applied >= 2, "expected several batches to charge the budget");
	assert!(
		!mt.budget_can_fit(logical),
		"budget must be full after {applied} batches (charged={})",
		mt.charged_bytes()
	);
	assert!(
		mt.charged_bytes() <= 64 * 1024 + logical,
		"charge must never overshoot the quota by more than one batch"
	);
	// The arena's structural footprint is a small fraction of the budget for
	// large values: this is exactly the accounting gap the fix closes.
	assert!(
		mt.size() < 32 * 1024,
		"arena structural bytes {} should stay far below the 64KiB budget",
		mt.size()
	);

	// Every applied entry is still readable from the table.
	for i in 0..8u32 {
		let key = format!("key{i:04}");
		let got = mt.get(key.as_bytes(), None);
		assert!(got.is_some(), "missing key {key}");
		let (_ikey, value) = got.unwrap();
		assert_eq!(value.len(), 2048);
		assert!(value.iter().all(|b| *b == 0xAB));
	}
}

#[tokio::test]
async fn stall_byte_limit_blocks_and_clears_without_failure() {
	// quota 1 KiB, count threshold 2 -> byte hard limit 2 KiB, soft 1 KiB.
	let thresholds = StallThresholds::new(2, 12).with_memtable_quota(1024);
	assert_eq!(thresholds.memtable_byte_limit, 2048);
	assert_eq!(thresholds.memtable_byte_soft_limit, 1024);

	// Count is below the count gate, but the queued byte backlog is at the byte
	// gate: the writer must stall on the byte dimension.
	let provider = ByteMockProvider::new(1, 2048);
	let controller = Arc::new(WriteStallController::new(
		Arc::clone(&provider) as Arc<dyn WriteStallCountProvider>,
		thresholds,
	));

	let c = Arc::clone(&controller);
	let waiter = tokio::spawn(async move { c.check().await });

	assert!(
		wait_until(|| controller.is_stalled(), Duration::from_secs(2)).await,
		"writer should observe the byte backlog stall"
	);

	// The flusher drains the queue: bytes and count drop, and work-done wakes
	// the waiter. This is a normal clear, not a failure signal.
	provider.set(0, 0);
	controller.signal_work_done();

	let info = tokio::time::timeout(Duration::from_secs(5), waiter)
		.await
		.expect("stalled writer did not wake")
		.expect("spawned check task panicked")
		.expect("check should succeed after the backlog clears");
	let info = info.expect("check returns stall info when it was stalled");
	assert_eq!(info.reason, crate::error::WriteStallReason::MemtableLimit);
	assert_eq!(info.threshold, 2048);
	assert_eq!(info.current_value, 2048);
	assert!(!controller.is_stalled());

	// A fresh check with no backlog returns immediately.
	assert!(controller.check().await.unwrap().is_none());
}

/// Mirrors the acceptance workload at reduced scale: 16 entries of 2 KiB per
/// batch, a 256 KiB memtable quota, 2 MiB total. The old arena-only budget
/// never rotated this stream (the active arena stayed tiny); the fixed budget
/// produces several flushes, and every key survives close and reopen.
#[tokio::test]
async fn large_value_batches_rotate_and_survive_reopen() {
	let dir = tempfile::tempdir().unwrap();
	let opts = Options {
		path: dir.path().to_path_buf(),
		max_memtable_size: 256 * 1024,
		memtable_stall_threshold: 4,
		l0_stall_threshold: 12,
		block_cache: Arc::new(crate::cache::BlockCache::with_capacity_bytes(1 << 20)),
		..Options::default()
	};

	let flush_count = Arc::new(AtomicU64::new(0));
	let tree = Tree::new(Arc::new(opts)).unwrap();
	{
		let flush_count = Arc::clone(&flush_count);
		*tree.core.inner.flush_hook.lock() = Some(Arc::new(move |_table_id| {
			flush_count.fetch_add(1, Ordering::AcqRel);
			Ok(())
		}));
	}

	const BATCHES: usize = 64;
	const PER_BATCH: usize = 16;
	const VAL_LEN: usize = 2048;

	let mut global = 0usize;
	for b in 0..BATCHES {
		let mut txn = tree.begin().unwrap();
		for i in 0..PER_BATCH {
			let key = format!("k{b:04}_{i:02}").into_bytes();
			let mut value = vec![0u8; VAL_LEN];
			value[0..8].copy_from_slice(&(global as u64).to_le_bytes());
			for (idx, byte) in value.iter_mut().enumerate().skip(8) {
				*byte = ((global.wrapping_mul(31) + idx) % 251) as u8;
			}
			txn.set(&key, &value).unwrap();
			global += 1;
		}
		txn.commit().await.expect("batch commit succeeds");
	}

	// Synchronously rotate and drain everything so the assertion is independent
	// of background scheduling. The hook counts every memtable flush, including
	// the ones the background task already performed.
	tree.flush().unwrap();
	let flushes = flush_count.load(Ordering::Acquire);
	assert!(flushes >= 4, "expected several budget-driven rotations/flushes, got {flushes}");

	// Every written key is readable before close as well.
	let rtxn = tree.begin().unwrap();
	for g in 0..global {
		let b = g / PER_BATCH;
		let i = g % PER_BATCH;
		let key = format!("k{b:04}_{i:02}");
		assert!(rtxn.get(key.as_bytes()).unwrap().is_some(), "missing {key}");
	}
	drop(rtxn);
	tree.close().await.unwrap();

	// Reopen and verify payloads byte-for-byte.
	let opts2 = Options {
		path: dir.path().to_path_buf(),
		max_memtable_size: 256 * 1024,
		memtable_stall_threshold: 4,
		l0_stall_threshold: 12,
		..Options::default()
	};
	let tree2 = Tree::new(Arc::new(opts2)).unwrap();
	let rtxn = tree2.begin().unwrap();
	let mut g = 0usize;
	for b in 0..BATCHES {
		for i in 0..PER_BATCH {
			let key = format!("k{b:04}_{i:02}").into_bytes();
			let got = rtxn.get(&key).unwrap().expect("key survives reopen");
			let mut expected = vec![0u8; VAL_LEN];
			expected[0..8].copy_from_slice(&(g as u64).to_le_bytes());
			for (idx, byte) in expected.iter_mut().enumerate().skip(8) {
				*byte = ((g.wrapping_mul(31) + idx) % 251) as u8;
			}
			assert_eq!(got, expected, "value mismatch at global {g}");
			g += 1;
		}
	}
	tree2.close().await.unwrap();
}

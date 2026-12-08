//! Acceptance tests for the corrected WAL recovery admission policy.
//!
//! The bug being fixed: a fully committed WAL with corruption in its interior
//! (or in a sealed/older segment) used to be "repaired" by rewriting the
//! segment to its valid prefix and reopening successfully, silently dropping
//! every confirmed write after the damage point.
//!
//! The required policy, implemented by the default [`WalRecoveryMode::TolerateTornTail`]:
//!
//! * interior corruption, or corruption of a sealed/older segment, refuses to
//!   open and leaves every WAL file unchanged (no truncation, no quarantine);
//! * only an incomplete write at the end of the newest (active) segment may be
//!   discarded — it is trimmed to the last complete record and the original
//!   is preserved as a `*.wal.corrupt` quarantine copy;
//! * every intact record of a valid WAL is recovered.
//!
//! The explicit [`WalRecoveryMode::SalvageValidPrefix`] mode keeps the old
//! prefix-salvage behaviour for operators who opt in.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use tempfile::TempDir;

use crate::batch::Batch;
use crate::wal::manager::Wal;
use crate::wal::recovery::quarantine_wal_segment;
use crate::wal::{CompressionType, Options as WalOptions};
use crate::{Error, Options, Tree, WalRecoveryMode};

const GOOD: [u8; 64] = [b'x'; 64];
const NEW: [u8; 64] = [b'z'; 64];

fn opts(path: &Path, mode: WalRecoveryMode) -> Arc<Options> {
	Arc::new(Options {
		path: path.to_path_buf(),
		vlog_value_threshold: 0,
		enable_vlog: false,
		max_memtable_size: 64 * 1024 * 1024,
		flush_on_close: false,
		wal_recovery_mode: mode,
		memtable_stall_threshold: 1000,
		..Default::default()
	})
}

fn wal_path(o: &Options, id: u64) -> PathBuf {
	o.wal_dir().join(format!("{id:020}.wal"))
}

fn active_segment(tree: &Tree) -> u64 {
	tree.core.inner.wal.read().get_active_log_number()
}

/// Simulates a kill: releases the lock file and drops the tree without
/// `close()`.
fn crash(tree: Tree) {
	tree.core.inner.lockfile.lock().unwrap().release().unwrap();
	drop(tree);
}

async fn put(tree: &Tree, key: &str, value: &[u8]) {
	let mut txn = tree.begin().unwrap();
	txn.set(key.as_bytes(), value).unwrap();
	txn.commit().await.unwrap();
}

fn get(tree: &Tree, key: &str) -> Option<Vec<u8>> {
	tree.begin().unwrap().get(key.as_bytes()).unwrap()
}

fn file_len(path: &Path) -> u64 {
	fs::metadata(path).unwrap().len()
}

fn copy_dir(src: &Path, dst: &Path) {
	fs::create_dir_all(dst).unwrap();
	for entry in fs::read_dir(src).unwrap() {
		let entry = entry.unwrap();
		let to = dst.join(entry.file_name());
		if entry.file_type().unwrap().is_dir() {
			copy_dir(&entry.path(), &to);
		} else {
			fs::copy(entry.path(), &to).unwrap();
		}
	}
}

/// Starts a new WAL segment together with a memtable rotation, so the new
/// memtable's tag follows the new segment.
fn rotate_wal(tree: &Tree) {
	tree.core.inner.rotate_memtable().unwrap();
}

/// Writes `n` equal-sized commits to the tree and returns the segment they
/// landed in and the framed size of one record.
async fn write_equal_commits(o: &Arc<Options>, n: usize) -> (PathBuf, u64, u64) {
	let tree = Tree::new(Arc::clone(o)).unwrap();
	let segment = active_segment(&tree);
	let wal = wal_path(o, segment);
	for i in 0..n {
		put(&tree, &format!("good{i}"), &GOOD).await;
	}
	crash(tree);
	let len = file_len(&wal);
	assert_eq!(len % n as u64, 0, "equal-sized records expected");
	(wal, segment, len / n as u64)
}

/// Flips one payload byte of record `n` (records are equal-sized).
fn flip_byte_in_record(path: &Path, record_len: u64, n: u64) {
	let mut bytes = fs::read(path).unwrap();
	bytes[(record_len * n + 20) as usize] ^= 0xff;
	fs::write(path, bytes).unwrap();
}

fn wal_dir_entries(dir: &Path) -> Vec<String> {
	fs::read_dir(dir)
		.unwrap()
		.map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
		.collect()
}

#[test]
fn default_recovery_mode_is_tolerate_torn_tail() {
	assert_eq!(WalRecoveryMode::default(), WalRecoveryMode::TolerateTornTail);
}

/// The headline scenario: corruption in the middle of a WAL that still has
/// fully committed records after it. The default open must fail with
/// `WalCorruption`, and the damaged file (and the whole WAL directory) must
/// be untouched — no truncation and no quarantine/repair artefacts.
#[test_log::test(tokio::test)]
async fn interior_corruption_refuses_open_and_preserves_files() {
	let dir = TempDir::new().unwrap();
	let o = opts(dir.path(), WalRecoveryMode::TolerateTornTail);
	let (wal, segment, record_len) = write_equal_commits(&o, 10).await;

	// Damage record 5; records 6..9 remain intact after it.
	flip_byte_in_record(&wal, record_len, 5);
	let before = fs::read(&wal).unwrap();
	let wal_dir = o.wal_dir();
	let mut entries_before = wal_dir_entries(&wal_dir);
	entries_before.sort();

	// Refused open on the original image.
	let err = Tree::new(Arc::clone(&o))
		.err()
		.expect("default TolerateTornTail must refuse interior corruption");
	match &err {
		Error::WalCorruption {
			segment_id,
			message,
			..
		} => {
			assert_eq!(*segment_id as u64, segment, "error must name the damaged segment");
			assert!(
				message.contains("interior corruption"),
				"error must classify the damage as interior: {message}"
			);
		}
		other => panic!("expected structured WalCorruption, got: {other}"),
	}
	let msg = err.to_string();
	assert!(
		msg.contains("interior corruption") || msg.contains("intact record"),
		"error must explain the data-loss risk: {msg}"
	);

	// The refused open must not modify the segment or create repair artefacts.
	assert_eq!(fs::read(&wal).unwrap(), before, "the damaged WAL was modified");
	let entries_after = wal_dir_entries(&wal_dir);
	let mut after_sorted = entries_after.clone();
	after_sorted.sort();
	assert_eq!(
		after_sorted, entries_before,
		"a refused open must not create or remove WAL directory entries: {entries_after:?}"
	);
	assert!(
		!wal_dir.join("repair_temp").exists(),
		"refusal must not start the old rewrite repair"
	);
	assert!(
		!entries_after.iter().any(|n| n.ends_with(".wal.corrupt")
			|| n.contains(".wal.corrupt.")),
		"refusal must not quarantine anything: {entries_after:?}"
	);
}

/// The same damaged image, opened with the explicit salvage mode on a copy
/// (the refused open above leaves its background tasks and lock alive until
/// the test runtime ends, as elsewhere in the suite), recovers exactly the
/// prefix before the damage, quarantines the original and reports the
/// discarded intact records. A subsequent default-mode restart of the
/// salvaged image is stable.
#[test_log::test(tokio::test)]
async fn salvage_mode_recovers_prefix_and_stays_repaired() {
	let dir = TempDir::new().unwrap();
	let o = opts(dir.path(), WalRecoveryMode::TolerateTornTail);
	let (wal, _segment, record_len) = write_equal_commits(&o, 10).await;
	flip_byte_in_record(&wal, record_len, 5);

	let copy = TempDir::new().unwrap();
	copy_dir(dir.path(), copy.path());
	let salvage_o = opts(copy.path(), WalRecoveryMode::SalvageValidPrefix);
	let salvage_wal = wal_path(&salvage_o, _segment);
	let original_damaged = fs::read(&salvage_wal).unwrap();

	let tree = Tree::new(Arc::clone(&salvage_o)).expect("SalvageValidPrefix must open");
	for i in 0..5 {
		assert_eq!(get(&tree, &format!("good{i}")).as_deref(), Some(&GOOD[..]), "good{i}");
	}
	for i in 5..10 {
		assert!(get(&tree, &format!("good{i}")).is_none(), "good{i} follows the damage");
	}
	let report = tree.recovery_report();
	assert_eq!(report.records_replayed, 5, "only the valid prefix is replayed");
	assert!(report.records_dropped >= 1, "intact records after damage counted as dropped: {report:?}");
	assert!(report.bytes_trimmed > 0, "the segment was trimmed: {report:?}");
	assert_eq!(report.quarantined_files.len(), 1);
	assert!(report.quarantined_files[0].exists());
	assert!(
		report.quarantined_files[0]
			.file_name()
			.is_some_and(|n| n.to_string_lossy().ends_with(".wal.corrupt"))
	);
	// The quarantine copy holds the exact damaged bytes.
	assert_eq!(fs::read(&report.quarantined_files[0]).unwrap(), original_damaged);
	// The live segment now ends at the valid prefix.
	assert_eq!(file_len(&salvage_wal), record_len * 5);
	crash(tree);

	// Second restart with the default mode: the trimmed segment is clean and
	// every recovered prefix key survives.
	let tree = Tree::new(Arc::clone(&salvage_o)).expect("second open must succeed");
	for i in 0..5 {
		assert_eq!(get(&tree, &format!("good{i}")).as_deref(), Some(&GOOD[..]), "restart good{i}");
	}
	for i in 5..10 {
		assert!(get(&tree, &format!("good{i}")).is_none());
	}
	let report2 = tree.recovery_report();
	assert_eq!(report2.bytes_trimmed, 0, "no second trim on the repaired log");
	assert_eq!(report2.records_dropped, 0);
	crash(tree);
}

/// Damage in a sealed/older segment (while a newer segment holds later
/// commits) must be refused by the default mode and leave the older file
/// unchanged.
#[test_log::test(tokio::test)]
async fn corruption_in_older_segment_refused_and_preserved() {
	let dir = TempDir::new().unwrap();
	let o = opts(dir.path(), WalRecoveryMode::TolerateTornTail);

	let tree = Tree::new(Arc::clone(&o)).unwrap();
	let first = active_segment(&tree);
	let first_wal = wal_path(&o, first);
	for i in 0..10 {
		put(&tree, &format!("a{i}"), &GOOD).await;
	}
	let record_len = file_len(&first_wal) / 10;
	rotate_wal(&tree);
	let second = active_segment(&tree);
	assert!(second > first);
	for i in 0..10 {
		put(&tree, &format!("b{i}"), &NEW).await;
	}
	crash(tree);

	// Damage the older segment at record 5; the newest segment is intact.
	flip_byte_in_record(&first_wal, record_len, 5);
	let before_first = fs::read(&first_wal).unwrap();
	let second_wal = wal_path(&o, second);
	let before_second = fs::read(&second_wal).unwrap();

	let err = Tree::new(Arc::clone(&o))
		.err()
		.expect("default mode must refuse corruption in an older segment");
	match &err {
		Error::WalCorruption { segment_id, .. } => assert_eq!(*segment_id as u64, first),
		other => panic!("expected WalCorruption, got: {other}"),
	}
	assert!(
		err.to_string().contains("older segment") || err.to_string().contains("interior corruption"),
		"error must name the sealed/older segment: {err}"
	);
	assert_eq!(fs::read(&first_wal).unwrap(), before_first, "older segment modified");
	assert_eq!(fs::read(&second_wal).unwrap(), before_second, "newer segment modified");
	assert!(
		!o.wal_dir().join("repair_temp").exists(),
		"no repair directory may be created on refusal"
	);
}

/// A genuine incomplete write at the tail of the newest segment is accepted
/// by the default mode: the preceding committed records are all recovered,
/// the torn record is absent, the tail is trimmed and the original is
/// quarantined. A later restart keeps everything.
#[test_log::test(tokio::test)]
async fn torn_tail_of_active_segment_is_trimmed_and_recovered() {
	let dir = TempDir::new().unwrap();
	let o = opts(dir.path(), WalRecoveryMode::TolerateTornTail);

	let tree = Tree::new(Arc::clone(&o)).unwrap();
	let wal = wal_path(&o, active_segment(&tree));
	for i in 0..5 {
		put(&tree, &format!("good{i}"), &GOOD).await;
	}
	let valid_len = file_len(&wal);
	// A sixth commit that is then cut short by a simulated crash mid-write.
	put(&tree, "torn", &vec![b'y'; 64]).await;
	crash(tree);
	fs::OpenOptions::new()
		.write(true)
		.open(&wal)
		.unwrap()
		.set_len(valid_len + 15)
		.unwrap();

	let tree = Tree::new(Arc::clone(&o)).expect("a proven torn tail is accepted");
	for i in 0..5 {
		assert_eq!(get(&tree, &format!("good{i}")).as_deref(), Some(&GOOD[..]), "good{i}");
	}
	assert!(get(&tree, "torn").is_none(), "the incomplete write must not appear");

	let report = tree.recovery_report();
	assert_eq!(report.records_replayed, 5);
	assert_eq!(report.records_dropped, 0, "no intact record is dropped for a torn tail");
	assert!(report.bytes_trimmed > 0, "the torn bytes are trimmed: {report:?}");
	assert_eq!(report.quarantined_files.len(), 1);
	assert!(report.quarantined_files[0].exists());
	assert_eq!(file_len(&wal), valid_len, "segment trimmed to the last good record");

	// New commits go to a fresh segment; a further restart keeps all data.
	for i in 0..5 {
		put(&tree, &format!("new{i}"), &NEW).await;
	}
	crash(tree);

	let tree = Tree::new(Arc::clone(&o)).expect("second restart must open");
	for i in 0..5 {
		assert_eq!(get(&tree, &format!("good{i}")).as_deref(), Some(&GOOD[..]));
		assert_eq!(get(&tree, &format!("new{i}")).as_deref(), Some(&NEW[..]));
	}
	assert!(get(&tree, "torn").is_none());
	let report = tree.recovery_report();
	assert_eq!(report.bytes_trimmed, 0);
	crash(tree);
}

/// An intact, valid WAL is replayed in full with a zeroed report.
#[test_log::test(tokio::test)]
async fn valid_wal_is_fully_recovered_without_modification() {
	let dir = TempDir::new().unwrap();
	let o = opts(dir.path(), WalRecoveryMode::TolerateTornTail);
	let tree = Tree::new(Arc::clone(&o)).unwrap();
	for i in 0..200 {
		put(&tree, &format!("key{i:04}"), &GOOD).await;
	}
	crash(tree);

	// The bootstrap open leaves an empty segment 0 and rotates the commits
	// into segment 1; find the newest `.wal` for the snapshot comparison.
	let segment = {
		let mut ids: Vec<u64> = fs::read_dir(o.wal_dir())
			.unwrap()
			.filter_map(|e| e.ok())
			.filter_map(|e| {
				let n = e.file_name().to_string_lossy().to_string();
				n.strip_suffix(".wal")?.parse().ok()
			})
			.collect();
		ids.sort();
		*ids.last().unwrap()
	};
	let wal = wal_path(&o, segment);
	let before = fs::read(&wal).unwrap();

	let tree = Tree::new(Arc::clone(&o)).expect("valid WAL opens");
	for i in 0..200 {
		assert_eq!(get(&tree, &format!("key{i:04}")).as_deref(), Some(&GOOD[..]), "key{i}");
	}
	let report = tree.recovery_report();
	assert_eq!(report.records_replayed, 200);
	assert_eq!(report.segments_replayed, 1);
	assert_eq!(report.bytes_trimmed, 0);
	assert_eq!(report.records_dropped, 0);
	assert!(report.quarantined_files.is_empty());
	assert_eq!(fs::read(&wal).unwrap(), before, "a valid WAL is never rewritten");
	crash(tree);
}

/// Quarantine keeps three generations per segment and evicts the oldest.
#[test]
fn quarantine_retention_keeps_three_generations() {
	let dir = TempDir::new().unwrap();
	let wal_dir = dir.path().join("wal");
	fs::create_dir_all(&wal_dir).unwrap();
	let seg0 = wal_dir.join("00000000000000000000.wal");
	fs::write(&seg0, b"original content").unwrap();

	let q0 = quarantine_wal_segment(&wal_dir, 0).unwrap();
	assert_eq!(q0, wal_dir.join("00000000000000000000.wal.corrupt"));
	assert_eq!(fs::read(&q0).unwrap(), b"original content");

	fs::write(&seg0, b"content v2").unwrap();
	let q1 = quarantine_wal_segment(&wal_dir, 0).unwrap();
	assert_eq!(q1, wal_dir.join("00000000000000000000.wal.corrupt"));
	assert_eq!(fs::read(wal_dir.join("00000000000000000000.wal.corrupt.1")).unwrap(), b"original content");
	assert_eq!(fs::read(&q1).unwrap(), b"content v2");

	fs::write(&seg0, b"content v3").unwrap();
	quarantine_wal_segment(&wal_dir, 0).unwrap();
	assert_eq!(fs::read(wal_dir.join("00000000000000000000.wal.corrupt.2")).unwrap(), b"original content");
	assert_eq!(fs::read(wal_dir.join("00000000000000000000.wal.corrupt.1")).unwrap(), b"content v2");

	fs::write(&seg0, b"content v4").unwrap();
	quarantine_wal_segment(&wal_dir, 0).unwrap();
	assert_eq!(fs::read(wal_dir.join("00000000000000000000.wal.corrupt.2")).unwrap(), b"content v2");
	assert_eq!(fs::read(wal_dir.join("00000000000000000000.wal.corrupt.1")).unwrap(), b"content v3");
	assert!(!wal_dir.join("00000000000000000000.wal.corrupt.3").exists());
}

/// A segment containing only a 3-byte partial header is trimmed to length 0
/// (the file is kept, not deleted) and later commits land in a fresh segment.
#[test_log::test(tokio::test)]
async fn zero_valid_segment_is_truncated_in_place_not_deleted() {
	let dir = TempDir::new().unwrap();
	let o = opts(dir.path(), WalRecoveryMode::TolerateTornTail);

	let tree = Tree::new(Arc::clone(&o)).unwrap();
	let wal = wal_path(&o, active_segment(&tree));
	crash(tree);
	fs::write(&wal, [0x01, 0x00, 0x05]).unwrap();

	let tree = Tree::new(Arc::clone(&o)).expect("a zero-valid tail opens");
	assert!(wal.exists(), "the segment file must not be deleted");
	assert_eq!(file_len(&wal), 0, "the segment is truncated to zero length");

	for i in 0..5 {
		put(&tree, &format!("new{i}"), &NEW).await;
	}
	crash(tree);

	let tree = Tree::new(Arc::clone(&o)).expect("recovery after new commits");
	for i in 0..5 {
		assert_eq!(get(&tree, &format!("new{i}")).as_deref(), Some(&NEW[..]));
	}
	crash(tree);
}

/// The classifier's structural scanner counts intact records around damage on
/// a crafted plaintext image and on a compressed segment.
#[test]
fn scanner_distinguishes_tail_from_interior_on_crafted_log() {
	let dir = TempDir::new().unwrap();
	let wal_dir = dir.path().join("wal");
	fs::create_dir_all(&wal_dir).unwrap();
	let seg = wal_dir.join("00000000000000000000.wal");

	// Hand-built image: a valid record, a garbage frame with a bad CRC, then
	// a second valid record.
	let mut image = Vec::new();
	let record_payload = {
		let mut b = Batch::new(1);
		b.set(b"a".to_vec(), b"va".to_vec(), 0).unwrap();
		b.encode().unwrap()
	};
	push_full_record(&mut image, 1, &record_payload);
	// A frame with a bad CRC.
	let bad = [0x00u8; 20];
	image.extend_from_slice(&bad);
	let record_payload2 = {
		let mut b = Batch::new(2);
		b.set(b"b".to_vec(), b"vb".to_vec(), 0).unwrap();
		b.encode().unwrap()
	};
	push_full_record(&mut image, 2, &record_payload2);
	fs::write(&seg, &image).unwrap();

	let count = crate::wal::recovery::scan_valid_records_after(&seg, 0).unwrap();
	assert!(count >= 2, "both valid records (before and after the garbage) must be found: {count}");
	let damage = crate::wal::recovery::classify_wal_damage(&seg, 0, true).unwrap();
	assert!(
		matches!(damage, crate::wal::recovery::WalDamage::InteriorCorruption { .. }),
		"garbage with valid records around it is interior: {damage:?}"
	);

	// Same image but the damage is at EOF with nothing after it -> torn tail.
	let tail_image = {
		let mut v = Vec::new();
		push_full_record(&mut v, 1, &record_payload);
		v.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
		v
	};
	fs::write(&seg, &tail_image).unwrap();
	let damage = crate::wal::recovery::classify_wal_damage(&seg, record_payload.len() + 7, true)
		.unwrap();
	assert!(
		matches!(damage, crate::wal::recovery::WalDamage::TornTail { .. }),
		"damage at EOF with no intact record after is a torn tail: {damage:?}"
	);

	// Compressed segment: the scanner validates LZ4-framed batches too.
	let cdir = TempDir::new().unwrap();
	let cwal = cdir.path().join("wal");
	fs::create_dir_all(&cwal).unwrap();
	let cseg = cwal.join("00000000000000000000.wal");
	{
		let mut wal =
			Wal::open(&cwal, WalOptions::default().with_compression(CompressionType::Lz4)).unwrap();
		for i in 0..3 {
			let mut batch = Batch::new(i as u64 + 1);
			batch.set(format!("ck{i}").into_bytes(), vec![b'z'; 64], 0).unwrap();
			wal.append(&batch.encode().unwrap()).unwrap();
		}
		wal.close().unwrap();
	}
	let count = crate::wal::recovery::scan_valid_records_after(&cseg, 0).unwrap();
	assert_eq!(count, 3, "all three compressed records scan as valid: {count}");
}

/// Pushes a well-formed Full WAL record (7-byte header + payload) for `data`.
fn push_full_record(out: &mut Vec<u8>, _seq: u64, data: &[u8]) {
	let type_byte = crate::wal::RecordType::Full as u8;
	let crc = crate::wal::calculate_crc32(&[type_byte], data);
	out.extend_from_slice(&crc.to_be_bytes());
	out.extend_from_slice(&(data.len() as u16).to_be_bytes());
	out.push(type_byte);
	out.extend_from_slice(data);
}

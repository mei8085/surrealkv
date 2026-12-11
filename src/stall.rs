//! Write stall controller for backpressure management.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::Notify;

use crate::error::{Error, Result, WriteStallReason};

/// Current counts of resources that can trigger write stalls.
#[derive(Debug, Clone, Copy)]
pub struct StallCounts {
	/// Number of immutable memtables queued for flush
	pub immutable_memtables: usize,
	/// Total budget-charged bytes of the immutable memtables queued for flush.
	///
	/// This counts the logical footprint of the queued tables, including the
	/// key/value payloads whose heap allocations are outside the memtable arena,
	/// so a queue of tables that each respect `max_memtable_size` is still
	/// bounded in bytes by the stall configuration.
	pub immutable_memtable_bytes: u64,
	/// Number of L0 SSTable files awaiting compaction
	pub l0_files: usize,
}

/// Thresholds that trigger write stalls when exceeded.
#[derive(Debug, Clone, Copy)]
pub struct StallThresholds {
	/// Maximum immutable memtable count before hard stalling writes
	pub memtable_limit: usize,
	/// Soft threshold where proactive pacing delays start for memtables
	pub memtable_soft_limit: usize,
	/// Maximum total budget-charged bytes of queued immutable memtables before
	/// hard stalling writes. `u64::MAX` disables the byte dimension (the generic
	/// [`StallThresholds::new`] constructor does so; production wiring enables it
	/// via [`StallThresholds::with_memtable_quota`]).
	pub memtable_byte_limit: u64,
	/// Soft byte threshold where proactive pacing delays start for the queued
	/// memtable byte backlog.
	pub memtable_byte_soft_limit: u64,
	/// Maximum L0 file count before hard stalling writes
	pub l0_file_limit: usize,
	/// Soft threshold where proactive pacing delays start for L0 files
	pub l0_file_soft_limit: usize,
}

impl StallThresholds {
	pub fn new(memtable_limit: usize, l0_file_limit: usize) -> Self {
		Self {
			memtable_limit,
			memtable_soft_limit: memtable_limit.saturating_sub(2).max(1),
			// No memtable byte quota is known to the generic constructor, so the
			// byte gates stay disabled and callers that only configure counts keep
			// their previous behaviour.
			memtable_byte_limit: u64::MAX,
			memtable_byte_soft_limit: 0,
			l0_file_limit,
			l0_file_soft_limit: l0_file_limit.saturating_sub(4).max(1),
		}
	}

	/// Enables the memtable byte backpressure dimension from the engine's
	/// existing memtable quota (`Options::max_memtable_size`).
	///
	/// Each memtable is rotated at `memtable_quota` charged bytes, so the queue
	/// may hold at most `memtable_limit` full tables by count and
	/// `memtable_limit * memtable_quota` charged bytes by budget; the soft byte
	/// threshold mirrors the count soft threshold. This composes the existing
	/// memtable quota with the existing stall count configuration instead of
	/// introducing a separate memory limit.
	pub fn with_memtable_quota(mut self, memtable_quota: usize) -> Self {
		let quota = memtable_quota as u64;
		self.memtable_byte_limit = (self.memtable_limit as u64).saturating_mul(quota);
		self.memtable_byte_soft_limit = (self.memtable_soft_limit as u64).saturating_mul(quota);
		self
	}
}

/// Waits for a pacing delay, which is a few hundred microseconds at most.
///
/// The wait happens on a thread of the blocking pool and not on a tokio timer, so that a runtime
/// that was built without the time driver, which is what `tokio::runtime::Builder` gives unless
/// `enable_time` or `enable_all` is called, does not panic in the commit path.
#[cfg(not(target_arch = "wasm32"))]
async fn pace(delay: Duration) {
	let _ = tokio::task::spawn_blocking(move || std::thread::sleep(delay)).await;
}

/// There are no threads to block on wasm32, so the delay is a timer there, as it was.
#[cfg(target_arch = "wasm32")]
async fn pace(delay: Duration) {
	tokio::time::sleep(delay).await;
}

/// Trait for getting current stall condition counts.
/// Implementors provide live resource counts that the controller
/// checks against its configured thresholds.
pub trait WriteStallCountProvider: Send + Sync + 'static {
	/// Get current immutable memtable count and L0 file count.
	fn get_stall_counts(&self) -> StallCounts;
}

/// Information about a write stall event.
#[derive(Debug, Clone)]
pub struct WriteStallInfo {
	/// The reason for the stall
	pub reason: WriteStallReason,
	/// The current value that triggered the stall
	pub current_value: usize,
	/// The threshold that was exceeded
	pub threshold: usize,
	/// Duration spent stalled
	pub duration: Duration,
}

/// Controller that manages write stall state and signaling.
///
/// Owns its count provider and thresholds, providing a self-contained
/// API for the commit path to check backpressure conditions.
pub struct WriteStallController {
	/// Notification for when stall conditions clear
	stall_cleared: Notify,

	/// Current stall state (for fast-path check)
	is_stalled: AtomicBool,

	/// Shutdown flag - checked in stall loop for graceful exit
	shutdown: AtomicBool,

	/// Counts `signal_failure` calls: a stalled writer gives up when it changes while it waits
	failures: AtomicU64,

	/// Provider for live stall count readings
	provider: Arc<dyn WriteStallCountProvider>,

	/// Static thresholds configured at startup
	thresholds: StallThresholds,
}

impl WriteStallController {
	pub fn new(provider: Arc<dyn WriteStallCountProvider>, thresholds: StallThresholds) -> Self {
		Self {
			stall_cleared: Notify::new(),
			is_stalled: AtomicBool::new(false),
			shutdown: AtomicBool::new(false),
			failures: AtomicU64::new(0),
			provider,
			thresholds,
		}
	}

	/// Check stall conditions and wait if stalled. Called before each write.
	///
	/// Returns `Ok(Some(WriteStallInfo))` if was stalled and then cleared,
	/// `Ok(None)` if not stalled, `Err(Error::PipelineStall)` on shutdown or when a failure is
	/// signalled while waiting.
	///
	/// Re-reads counts each iteration because background work (flushes,
	/// compactions) may complete while waiting.
	///
	/// IMPORTANT: The `Notified` future is created at the start of each loop
	/// iteration, BEFORE checking conditions. This ensures we receive any
	/// `notify_waiters()` calls that happen after we register but before we
	/// check. Per tokio docs: "The Notified future is guaranteed to receive
	/// wakeups from notify_waiters() as soon as it has been created."
	pub async fn check(&self) -> Result<Option<WriteStallInfo>> {
		let mut stall_start: Option<Instant> = None;
		let mut stall_reason: Option<WriteStallReason> = None;
		let mut stall_value: usize = 0;
		let mut stall_threshold: usize = 0;
		let failures = self.failures.load(Ordering::Acquire);

		loop {
			// Create Notified FIRST to register for wakeups.
			// Any notify_waiters() call after this point will wake us.
			let notified = self.stall_cleared.notified();

			// Check shutdown, and a failure signalled since this writer began to wait
			if self.shutdown.load(Ordering::Acquire)
				|| self.failures.load(Ordering::Acquire) != failures
			{
				if stall_reason.is_some() {
					self.is_stalled.store(false, Ordering::Release);
				}
				return Err(Error::PipelineStall);
			}

			// Re-read counts (now any notify_waiters() after notified creation will wake us)
			let counts = self.provider.get_stall_counts();

			let mem_count_hard = counts.immutable_memtables >= self.thresholds.memtable_limit;
			let mem_bytes_hard =
				counts.immutable_memtable_bytes >= self.thresholds.memtable_byte_limit;
			let l0_hard = counts.l0_files >= self.thresholds.l0_file_limit;

			// Check if NOT hard-stalled
			if !mem_count_hard && !mem_bytes_hard && !l0_hard {
				// If we were stalled, clean up and return
				if let Some(reason) = stall_reason {
					self.is_stalled.store(false, Ordering::Release);
					let duration = stall_start.map(|s| s.elapsed()).unwrap_or(Duration::ZERO);
					tracing::debug!("Write stall cleared after {:?}", duration);
					return Ok(Some(WriteStallInfo {
						reason,
						current_value: stall_value,
						threshold: stall_threshold,
						duration,
					}));
				}

				// Proactive Write Pacing: apply microsecond delays if above soft limits
				let mut pacing_micros: u64 = 0;
				if counts.immutable_memtables > self.thresholds.memtable_soft_limit {
					let excess = counts.immutable_memtables - self.thresholds.memtable_soft_limit;
					pacing_micros = pacing_micros.max((excess as u64) * 200);
				}
				if counts.immutable_memtable_bytes > self.thresholds.memtable_byte_soft_limit {
					let excess =
						counts.immutable_memtable_bytes - self.thresholds.memtable_byte_soft_limit;
					// Pace a few tens of microseconds per MiB of backlog above the
					// soft byte threshold, capped so a single check never sleeps long.
					let per_mib = (excess / (1024 * 1024)).saturating_mul(25);
					pacing_micros = pacing_micros.max(per_mib.min(500));
				}
				if counts.l0_files > self.thresholds.l0_file_soft_limit {
					let excess = counts.l0_files - self.thresholds.l0_file_soft_limit;
					pacing_micros = pacing_micros.max((excess as u64) * 100);
				}

				if pacing_micros > 0 {
					pace(Duration::from_micros(pacing_micros)).await;
				}

				return Ok(None);
			}

			// Stalled - determine which condition triggered it. The byte condition
			// reports the same memtable-backlog reason; WriteStallInfo carries the
			// byte value and byte threshold for that case.
			let (reason, value, threshold) = if mem_count_hard {
				(
					WriteStallReason::MemtableLimit,
					counts.immutable_memtables,
					self.thresholds.memtable_limit,
				)
			} else if mem_bytes_hard {
				(
					WriteStallReason::MemtableLimit,
					counts.immutable_memtable_bytes as usize,
					self.thresholds.memtable_byte_limit as usize,
				)
			} else {
				(WriteStallReason::L0FileLimit, counts.l0_files, self.thresholds.l0_file_limit)
			};

			// Record stall reason if first time
			if stall_reason.is_none() {
				stall_reason = Some(reason);
				stall_value = value;
				stall_threshold = threshold;
				stall_start = Some(Instant::now());
				self.is_stalled.store(true, Ordering::Release);
				tracing::warn!("Write stall: {:?} ({} >= {})", reason, value, threshold);
			}

			// Wait
			notified.await;
		}
	}

	/// Signal that stall conditions may have changed.
	/// Called after flush or compaction completes.
	pub fn signal_work_done(&self) {
		self.stall_cleared.notify_waiters();
	}

	/// Signal shutdown - wakes all stalled writers to exit.
	pub fn signal_shutdown(&self) {
		self.shutdown.store(true, Ordering::Release);
		self.stall_cleared.notify_waiters();
	}

	/// Signal a failure that may pass - wakes the stalled writers to exit like `signal_shutdown`,
	/// but does not refuse the writers that come after.
	pub fn signal_failure(&self) {
		self.failures.fetch_add(1, Ordering::Release);
		self.stall_cleared.notify_waiters();
	}

	/// Fast check if currently stalled (for metrics).
	#[cfg(test)]
	pub fn is_stalled(&self) -> bool {
		self.is_stalled.load(Ordering::Acquire)
	}
}

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::sync::Notify;

use crate::compaction::leveled::Strategy;
use crate::compaction::CompactionStrategy;
use crate::error::{BackgroundErrorReason, ErrorSeverity};
use crate::lsm::CompactionOperations;
use crate::stall::WriteStallController;
use crate::Options;

/// The wait before a failed memtable flush is run again; it doubles with every failure. The
/// commit pipeline spaces out the replacements of a failed WAL segment the same way.
pub(crate) const FLUSH_RETRY_MIN: Duration = Duration::from_millis(50);
/// The longest wait between two attempts at a memtable flush.
pub(crate) const FLUSH_RETRY_MAX: Duration = Duration::from_secs(2);

/// Runs a piece of blocking flush or compaction work off the runtime's worker threads. A flush
/// or compaction spends its time in file writes and fsyncs: on a runtime with few worker
/// threads, running it inline would leave no worker to poll the writers stalled on the write
/// stall controller, so the stall could never clear.
#[cfg(not(target_arch = "wasm32"))]
async fn run_blocking<F, R>(f: F) -> R
where
	F: FnOnce() -> R + Send + 'static,
	R: Send + 'static,
{
	match tokio::task::spawn_blocking(f).await {
		Ok(value) => value,
		Err(join_error) => std::panic::resume_unwind(join_error.into_panic()),
	}
}

/// There is no blocking pool on wasm32, so the work runs inline, as it did before.
#[cfg(target_arch = "wasm32")]
async fn run_blocking<F, R>(f: F) -> R
where
	F: FnOnce() -> R + Send + 'static,
	R: Send + 'static,
{
	f()
}

/// The outcome of one memtable flush round, decided entirely from synchronous calls so it can be
/// produced on a blocking thread.
enum FlushOutcome {
	/// A flush round finished (a memtable was written, or the queue was already empty).
	/// `more` says whether immutable memtables are still queued afterwards.
	Ok { more: bool },
	/// A transient failure: the memtable stays queued and the flush must be retried.
	Retry,
	/// A fatal failure, or one on a database a commit group stopped: the task must give up.
	Fatal,
}

/// Flushes one immutable memtable and classifies the result.
fn flush_one(core: &dyn CompactionOperations) -> FlushOutcome {
	match core.compact_memtable() {
		Ok(()) => {
			// A flush that succeeds ends the failure of the one before it. This only removes the
			// error of the flush reason: a failed commit group's error has another reason and lives
			// in `commit_group_stop`, which nothing recovers, so the database stays stopped.
			core.error_handler().recover(BackgroundErrorReason::MemtablaFlush);
			FlushOutcome::Ok {
				more: core.has_pending_immutables(),
			}
		}
		Err(e) => {
			// A flush the core refuses because a commit group stopped the database is not a new
			// flush failure: it records nothing and ends the round, leaving the queued memtables
			// for recovery. Recording it would leave an error nothing can end while the stop lasts.
			if core.error_handler().commit_group_error().is_some() {
				return FlushOutcome::Fatal;
			}
			let severity =
				core.error_handler().set_error(e, BackgroundErrorReason::MemtablaFlush);
			if severity >= ErrorSeverity::FatalError {
				FlushOutcome::Fatal
			} else {
				FlushOutcome::Retry
			}
		}
	}
}

/// Runs one level compaction and reports whether the levels are still over their thresholds.
fn compact_one(core: &dyn CompactionOperations, opts: &Arc<Options>) -> crate::Result<bool> {
	let strategy: Arc<dyn CompactionStrategy> = Arc::new(Strategy::from_options(Arc::clone(opts)));
	core.compact(strategy)?;
	Ok(core.has_pending_compaction())
}

/// Manages background tasks for the LSM tree
pub(crate) struct TaskManager {
	/// Flag to signal tasks to stop
	stop_flag: Arc<AtomicBool>,

	/// Notification for memtable compaction task
	memtable_notify: Arc<Notify>,

	/// Notification for level compaction task
	level_notify: Arc<Notify>,

	/// Set by every memtable wake-up and cleared once the task parks, so a wake-up that arrives
	/// while the flush task is running is remembered and not lost.
	memtable_pending: Arc<AtomicBool>,

	/// Set by every level wake-up and cleared once the task parks, so a wake-up that arrives
	/// while the compaction task is running is remembered and not lost.
	level_pending: Arc<AtomicBool>,

	/// Flag indicating if memtable compaction is running
	memtable_running: Arc<AtomicBool>,

	/// Flag indicating if level compaction is running
	level_running: Arc<AtomicBool>,

	/// Task handles for cleanup
	task_handles: Mutex<Option<Vec<tokio::task::JoinHandle<()>>>>,
}

impl fmt::Debug for TaskManager {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.debug_struct("TaskManager")
			.field("memtable_running", &self.memtable_running.load(Ordering::Acquire))
			.field("level_running", &self.level_running.load(Ordering::Acquire))
			.finish()
	}
}

impl TaskManager {
	pub(crate) fn new(
		core: Arc<dyn CompactionOperations>,
		opts: Arc<Options>,
		write_stall: Arc<WriteStallController>,
	) -> Self {
		let stop_flag = Arc::new(AtomicBool::new(false));
		let memtable_notify = Arc::new(Notify::new());
		let level_notify = Arc::new(Notify::new());
		let memtable_pending = Arc::new(AtomicBool::new(false));
		let level_pending = Arc::new(AtomicBool::new(false));
		let memtable_running = Arc::new(AtomicBool::new(false));
		let level_running = Arc::new(AtomicBool::new(false));
		let task_handles = Mutex::new(Some(Vec::new()));

		// Spawn memtable compaction task
		{
			let core = Arc::clone(&core);
			let stop_flag = Arc::clone(&stop_flag);
			let notify = Arc::clone(&memtable_notify);
			let pending = Arc::clone(&memtable_pending);
			let running = Arc::clone(&memtable_running);
			let level_notify = Arc::clone(&level_notify);
			let write_stall = Arc::clone(&write_stall);

			let handle = tokio::spawn(async move {
				'task: loop {
					// Park only when no wake-up was recorded while the previous round ran. The
					// swap consumes the flag for this iteration: a wake-up that arrives while the
					// inner loop is draining the queue only starts another round if it is still
					// set once the drain finishes, and an empty extra wake-up never re-runs a
					// flush whose queue is already gone.
					if !pending.swap(false, Ordering::AcqRel) {
						notify.notified().await;
					}

					if stop_flag.load(Ordering::SeqCst) {
						break;
					}

					running.store(true, Ordering::SeqCst);
					tracing::debug!("Memtable flush task starting");

					// Flush ALL pending immutable memtables in a loop. Every flush round runs on a
					// blocking thread so its file writes and fsyncs never tie up a runtime worker
					// the stalled writers need.
					let mut flush_count = 0u32;
					let mut retry_wait = FLUSH_RETRY_MIN;
					// Set when a flush fails for good: the round ends and the wake it recorded is
					// discarded, so nothing retries a fatal failure until an explicit later wake.
					let mut fatal = false;
					loop {
						let block_core = Arc::clone(&core);
						let outcome =
							run_blocking(move || flush_one(block_core.as_ref())).await;
						match outcome {
							FlushOutcome::Ok { more } => {
								flush_count += 1;
								retry_wait = FLUSH_RETRY_MIN;
								// `flush_one` ended the failure of the flush before it when allowed.
								write_stall.signal_work_done();
								if !more {
									break;
								}
							}
							FlushOutcome::Retry => {
								tracing::error!("Memtable compaction task error: retrying");
								// The memtable stays queued and the manifest is as it was,
								// so the flush is run again until it succeeds. Commits fail
								// meanwhile, and the writers stalled on it are let go.
								write_stall.signal_failure();
								let _ =
									tokio::time::timeout(retry_wait, notify.notified()).await;
								if stop_flag.load(Ordering::SeqCst) {
									running.store(false, Ordering::SeqCst);
									break 'task;
								}
								retry_wait = (retry_wait * 2).min(FLUSH_RETRY_MAX);
							}
							FlushOutcome::Fatal => {
								// A database a commit group stopped refuses every flush for good,
								// so there is nothing to retry.
								write_stall.signal_shutdown();
								fatal = true;
								break;
							}
						}
					}

					if flush_count > 0 {
						tracing::debug!(
							"Memtable flush task completed: flushed {} memtables",
							flush_count
						);
						// Trigger level compaction after successful flushes
						level_notify.notify_one();
					} else {
						tracing::debug!("Memtable flush task: no immutables to flush");
					}

					running.store(false, Ordering::SeqCst);
					if stop_flag.load(Ordering::SeqCst) {
						break;
					}
					if fatal {
						// Clear the wake the fatal round itself recorded so it does not re-run on
						// the next loop; park until a fresh, explicit wake arrives.
						pending.store(false, Ordering::Release);
					}
					// Loop back: the swap at the top decides whether a wake-up recorded during the
					// drain starts another round.
				}
			});
			task_handles.lock().unwrap().as_mut().unwrap().push(handle);
		}

		// Spawn level compaction task
		{
			let core = Arc::clone(&core);
			let stop_flag = Arc::clone(&stop_flag);
			let notify = Arc::clone(&level_notify);
			let pending = Arc::clone(&level_pending);
			let running = Arc::clone(&level_running);
			let write_stall = Arc::clone(&write_stall);

			let handle = tokio::spawn(async move {
				loop {
					// Park only when no wake-up was recorded while the previous round ran.
					if !pending.swap(false, Ordering::AcqRel) {
						notify.notified().await;
					}

					if stop_flag.load(Ordering::SeqCst) {
						break;
					}

					running.store(true, Ordering::SeqCst);
					tracing::debug!("Level compaction task starting");

					// Keep compacting while the levels are over their thresholds. One compaction
					// can leave L0 at or above the stall threshold (or push the next level over),
					// and a wake-up that arrived while this task was running would otherwise be
					// dropped: parking then leaves the writers stalled forever. Each compaction
					// runs on a blocking thread so its fsyncs cannot starve the runtime workers.
					loop {
						let block_core = Arc::clone(&core);
						let block_opts = Arc::clone(&opts);
						let result = run_blocking(move || {
							compact_one(block_core.as_ref(), &block_opts)
						})
						.await;
						let more = match result {
							Ok(more) => more,
							Err(e) => {
								tracing::error!("Level compaction task error: {e:?}");
								core.error_handler().set_error(e, BackgroundErrorReason::Compaction);
								write_stall.signal_shutdown();
								break;
							}
						};
						tracing::debug!("Level compaction completed successfully");
						write_stall.signal_work_done();

						// Drain the backlog before parking: another round is needed while a level
						// is still over its thresholds. The pending flag is deliberately not part
						// of this check: new work is constantly woken while writes flow, and only
						// the strategy can say whether another compaction would move a table. A
						// stop request always wins so `TaskManager::stop` does not wait on a drain.
						if stop_flag.load(Ordering::SeqCst) || !more {
							break;
						}
					}
					running.store(false, Ordering::SeqCst);
				}
			});
			task_handles.lock().unwrap().as_mut().unwrap().push(handle);
		}

		Self {
			stop_flag,
			memtable_notify,
			level_notify,
			memtable_pending,
			level_pending,
			memtable_running,
			level_running,
			task_handles,
		}
	}

	pub(crate) fn wake_up_memtable(&self) {
		// Record the wake-up whether or not the task is running: the task re-checks the flag
		// before parking, so a signal that arrives mid-flush starts another round instead of
		// being dropped by the `running` guard.
		self.memtable_pending.store(true, Ordering::Release);
		self.memtable_notify.notify_one();
	}

	pub(crate) fn wake_up_level(&self) {
		// See `wake_up_memtable`: a wake-up while the compaction task is busy is remembered.
		self.level_pending.store(true, Ordering::Release);
		self.level_notify.notify_one();
	}

	/// Test-only: ends the background tasks without waiting for them, the way a crash does, so
	/// that a tree a test abandons does not stay alive until the runtime is dropped.
	#[cfg(all(test, not(target_arch = "wasm32")))]
	pub(crate) fn abort(&self) {
		self.stop_flag.store(true, Ordering::SeqCst);
		if let Some(handles) = self.task_handles.lock().unwrap().take() {
			for handle in handles {
				handle.abort();
			}
		}
	}

	pub async fn stop(&self) {
		// Set the stop flag to prevent new operations from starting
		self.stop_flag.store(true, Ordering::SeqCst);

		// Wake up any waiting tasks so they can check the stop flag and exit. Setting the pending
		// flags as well unblocks a task that is between rounds, where it may not be parked on the
		// notification yet.
		self.memtable_pending.store(true, Ordering::Release);
		self.level_pending.store(true, Ordering::Release);
		self.memtable_notify.notify_one();
		self.level_notify.notify_one();

		// Wait for any in-progress compactions to complete (no timeout - wait
		// indefinitely)
		while self.memtable_running.load(Ordering::Acquire)
			|| self.level_running.load(Ordering::Acquire)
		{
			// Yield to other tasks and wait a short time before checking again
			tokio::time::sleep(tokio::time::Duration::from_millis(50)).await;
		}

		// Now it's safe to wait for all tasks to complete
		let task_handles = self.task_handles.lock().unwrap().take().unwrap();
		for handle in task_handles {
			if let Err(e) = handle.await {
				tracing::error!("Error shutting down task: {e:?}");
			}
		}
	}
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
	use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
	use std::sync::Arc;
	use std::time::Duration;

	use test_log::test;
	use tokio::time;

	use crate::compaction::CompactionStrategy;
	use crate::error::{BackgroundErrorHandler, Result};
	use crate::lsm::CompactionOperations;
	use crate::stall::{
		StallCounts,
		StallThresholds,
		WriteStallController,
		WriteStallCountProvider,
	};
	use crate::task::TaskManager;
	use crate::{Error, Options};

	struct NoopStallProvider;

	impl WriteStallCountProvider for NoopStallProvider {
		fn get_stall_counts(&self) -> StallCounts {
			StallCounts {
				immutable_memtables: 0,
				l0_files: 0,
			}
		}
	}

	fn test_write_stall() -> Arc<WriteStallController> {
		let provider: Arc<dyn WriteStallCountProvider> = Arc::new(NoopStallProvider);
		let thresholds = StallThresholds::new(2, 12);
		Arc::new(WriteStallController::new(provider, thresholds))
	}

	// Mock CoreInner for testing
	struct MockCoreInner {
		memtable_compactions: Arc<AtomicUsize>,
		level_compactions: Arc<AtomicUsize>,
		// Add delay configuration to test different scenarios
		memtable_delay_ms: u64,
		level_delay_ms: u64,
		fail_memtable: Arc<AtomicBool>,
		fail_level: Arc<AtomicBool>,
		/// The next calls of `compact_memtable` that fail, as `fail_memtable` does
		memtable_failures: AtomicUsize,
		/// Whether a failed `compact_memtable` is an I/O error, which is fatal
		memtable_failure_is_io: AtomicBool,
		memtable_attempts: AtomicUsize,
		error_handler: Arc<BackgroundErrorHandler>,
	}

	impl MockCoreInner {
		fn new() -> Self {
			Self {
				memtable_compactions: Arc::new(AtomicUsize::new(0)),
				level_compactions: Arc::new(AtomicUsize::new(0)),
				memtable_delay_ms: 20,
				level_delay_ms: 20,
				fail_memtable: Arc::new(AtomicBool::new(false)),
				fail_level: Arc::new(AtomicBool::new(false)),
				memtable_failures: AtomicUsize::new(0),
				memtable_failure_is_io: AtomicBool::new(false),
				memtable_attempts: AtomicUsize::new(0),
				error_handler: Arc::new(BackgroundErrorHandler::new()),
			}
		}

		fn with_delays(memtable_delay_ms: u64, level_delay_ms: u64) -> Self {
			Self {
				memtable_compactions: Arc::new(AtomicUsize::new(0)),
				level_compactions: Arc::new(AtomicUsize::new(0)),
				memtable_delay_ms,
				level_delay_ms,
				fail_memtable: Arc::new(AtomicBool::new(false)),
				fail_level: Arc::new(AtomicBool::new(false)),
				memtable_failures: AtomicUsize::new(0),
				memtable_failure_is_io: AtomicBool::new(false),
				memtable_attempts: AtomicUsize::new(0),
				error_handler: Arc::new(BackgroundErrorHandler::new()),
			}
		}
	}

	impl CompactionOperations for MockCoreInner {
		fn compact_memtable(&self) -> Result<()> {
			let start = std::time::Instant::now();
			while start.elapsed() < Duration::from_millis(self.memtable_delay_ms) {
				std::hint::spin_loop();
			}

			self.memtable_attempts.fetch_add(1, Ordering::SeqCst);

			// Check if should fail
			let mut left = self.memtable_failures.load(Ordering::SeqCst);
			let failing = loop {
				if left == 0 {
					break false;
				}
				match self.memtable_failures.compare_exchange(
					left,
					left - 1,
					Ordering::SeqCst,
					Ordering::SeqCst,
				) {
					Ok(_) => break true,
					Err(now) => left = now,
				}
			};
			if failing || self.fail_memtable.load(Ordering::SeqCst) {
				if self.memtable_failure_is_io.load(Ordering::SeqCst) {
					return Err(Error::Io(Arc::new(std::io::Error::other("memtable error"))));
				}
				return Err(Error::Other("memtable error".into()));
			}

			// Only increment counter on success
			self.memtable_compactions.fetch_add(1, Ordering::SeqCst);
			Ok(())
		}

		fn compact(&self, _strategy: Arc<dyn CompactionStrategy>) -> Result<()> {
			let start = std::time::Instant::now();
			while start.elapsed() < Duration::from_millis(self.level_delay_ms) {
				std::hint::spin_loop();
			}

			// Check if should fail
			if self.fail_level.load(Ordering::SeqCst) {
				return Err(Error::Other("level error".into()));
			}

			// Only increment counter on success
			self.level_compactions.fetch_add(1, Ordering::SeqCst);
			Ok(())
		}

		fn error_handler(&self) -> Arc<BackgroundErrorHandler> {
			Arc::clone(&self.error_handler)
		}

		fn has_pending_immutables(&self) -> bool {
			false // Mock always returns false (no immutables)
		}

		fn has_pending_compaction(&self) -> bool {
			false
		}
	}

	#[test(tokio::test(flavor = "multi_thread"))]
	async fn test_wake_up_memtable() {
		let opts = Arc::new(Options::default());
		let core = Arc::new(MockCoreInner::new());
		let task_manager = TaskManager::new(
			Arc::clone(&core) as Arc<dyn CompactionOperations>,
			opts,
			test_write_stall(),
		);

		task_manager.wake_up_memtable();
		time::sleep(Duration::from_millis(100)).await; // Allow time for task to complete

		assert!(core.memtable_compactions.load(Ordering::SeqCst) >= 1);
		assert!(core.level_compactions.load(Ordering::SeqCst) >= 1); // Level compaction should
																		// follow

		task_manager.stop().await;
	}

	#[test(tokio::test(flavor = "multi_thread"))]
	async fn test_multiple_wake_up_memtable() {
		let opts = Arc::new(Options::default());
		let core = Arc::new(MockCoreInner::new());
		let task_manager = TaskManager::new(
			Arc::clone(&core) as Arc<dyn CompactionOperations>,
			opts,
			test_write_stall(),
		);

		for _ in 0..3 {
			task_manager.wake_up_memtable();
			time::sleep(Duration::from_millis(100)).await; // Allow time for task to
			                                               // complete
		}

		// Wait for all operations to complete
		time::sleep(Duration::from_millis(300)).await;

		// Every wake-up runs at least one round; a wake-up that lands while a round is running
		// starts one more instead of being dropped, so the counts are at least the wake-up count.
		assert!(core.memtable_compactions.load(Ordering::SeqCst) >= 3);
		assert!(core.level_compactions.load(Ordering::SeqCst) >= 3); // Each memtable compaction
																	  // triggers a level compaction

		task_manager.stop().await;
	}

	#[test(tokio::test(flavor = "multi_thread"))]
	async fn test_wake_up_level() {
		let opts = Arc::new(Options::default());
		let core = Arc::new(MockCoreInner::new());
		let task_manager = TaskManager::new(
			Arc::clone(&core) as Arc<dyn CompactionOperations>,
			opts,
			test_write_stall(),
		);

		task_manager.wake_up_level();
		time::sleep(Duration::from_millis(100)).await; // Allow time for task to complete

		assert!(core.level_compactions.load(Ordering::SeqCst) >= 1);
		assert_eq!(core.memtable_compactions.load(Ordering::SeqCst), 0); // Memtable should not be
																		 // affected

		task_manager.stop().await;
	}

	#[test(tokio::test(flavor = "multi_thread"))]
	async fn test_multiple_wake_up_level() {
		let opts = Arc::new(Options::default());
		let core = Arc::new(MockCoreInner::new());
		let task_manager = TaskManager::new(
			Arc::clone(&core) as Arc<dyn CompactionOperations>,
			opts,
			test_write_stall(),
		);

		for _ in 0..3 {
			task_manager.wake_up_level();
			time::sleep(Duration::from_millis(100)).await; // Allow time for task to
			                                               // complete
		}

		// Wait for all operations to complete
		time::sleep(Duration::from_millis(300)).await;

		// Each of the three wake-ups produces at least one compaction round.
		assert!(core.level_compactions.load(Ordering::SeqCst) >= 3);
		assert_eq!(core.memtable_compactions.load(Ordering::SeqCst), 0); // Memtable should not be
																		 // affected

		task_manager.stop().await;
	}

	#[test(tokio::test(flavor = "multi_thread"))]
	async fn test_alternating_compactions() {
		let opts = Arc::new(Options::default());
		let core = Arc::new(MockCoreInner::new());
		let task_manager = TaskManager::new(
			Arc::clone(&core) as Arc<dyn CompactionOperations>,
			opts,
			test_write_stall(),
		);

		// Alternating between memtable and level compactions
		for i in 0..4 {
			if i % 2 == 0 {
				task_manager.wake_up_memtable();
			} else {
				task_manager.wake_up_level();
			}
			time::sleep(Duration::from_millis(100)).await;
		}

		// Wait for all operations to complete
		time::sleep(Duration::from_millis(300)).await;

		// Two memtable wake-ups and two level wake-ups, each producing at least one round. A
		// memtable round also triggers a level compaction, and wake-ups that land mid-run add a
		// round rather than being dropped.
		assert!(core.memtable_compactions.load(Ordering::SeqCst) >= 2);
		assert!(core.level_compactions.load(Ordering::SeqCst) >= 4);

		task_manager.stop().await;
	}

	#[test(tokio::test(flavor = "multi_thread"))]
	async fn test_already_running_tasks() {
		let opts = Arc::new(Options::default());
		// Create core with longer delays to ensure tasks are still running when we try
		// to wake them again
		let core = Arc::new(MockCoreInner::with_delays(100, 100));
		let task_manager = TaskManager::new(
			Arc::clone(&core) as Arc<dyn CompactionOperations>,
			opts,
			test_write_stall(),
		);

		// Wake up memtable and immediately try again while it's still running
		task_manager.wake_up_memtable();
		task_manager.wake_up_memtable(); // Recorded as a pending wake-up, not dropped

		// The first wake-up ran a flush; the second guarantees at least one more round. Wait for
		// the rounds rather than assume how long the blocking hop and the mock delay take.
		wait_for(|| core.memtable_compactions.load(Ordering::SeqCst) >= 2).await;

		// Do the same test with level compaction
		task_manager.wake_up_level();
		task_manager.wake_up_level(); // Recorded, not dropped

		// At least the level round the memtable flushes triggered, plus one per direct wake-up.
		wait_for(|| core.level_compactions.load(Ordering::SeqCst) >= 3).await;

		task_manager.stop().await;
	}

	#[test(tokio::test(flavor = "multi_thread"))]
	async fn test_concurrent_wake_up_memtable() {
		let opts = Arc::new(Options::default());
		let core = Arc::new(MockCoreInner::new());
		let task_manager = Arc::new(TaskManager::new(
			Arc::clone(&core) as Arc<dyn CompactionOperations>,
			opts,
			test_write_stall(),
		));

		let mut handles = vec![];
		for _ in 0..10 {
			let tm = Arc::clone(&task_manager);
			handles.push(tokio::spawn(async move {
				tm.wake_up_memtable();
			}));
			// Small sleep to ensure some interleaving
			time::sleep(Duration::from_millis(100)).await; // Allow time for all tasks to
			                                               // complete
		}

		for handle in handles {
			handle.await.unwrap();
		}

		// Allow time for all tasks to complete
		time::sleep(Duration::from_millis(1000)).await;

		// Each of the ten wake-ups runs at least one round; wake-ups that arrive while a round
		// is running may coalesce into one pending flag, so the count is bounded below, not above.
		assert!(core.memtable_compactions.load(Ordering::SeqCst) >= 10);
		assert!(core.level_compactions.load(Ordering::SeqCst) >= 10);

		Arc::try_unwrap(task_manager).expect("Task manager still has references").stop().await;
	}

	#[test(tokio::test(flavor = "multi_thread"))]
	async fn test_concurrent_wake_up_level() {
		let opts = Arc::new(Options::default());
		let core = Arc::new(MockCoreInner::new());
		let task_manager = Arc::new(TaskManager::new(
			Arc::clone(&core) as Arc<dyn CompactionOperations>,
			opts,
			test_write_stall(),
		));

		let mut handles = vec![];
		for _ in 0..5 {
			let tm = Arc::clone(&task_manager);
			handles.push(tokio::spawn(async move {
				tm.wake_up_level();
				// Small sleep to ensure some interleaving
				time::sleep(Duration::from_millis(5)).await;
			}));
		}

		for handle in handles {
			handle.await.unwrap();
		}

		// Allow time for all tasks to complete
		time::sleep(Duration::from_millis(500)).await;

		// Due to the running flag mechanism, we expect fewer compactions than wake-ups
		let level_count = core.level_compactions.load(Ordering::SeqCst);

		assert!(
			level_count > 0 && level_count <= 5,
			"Expected between 1-5 level compactions, got {level_count}"
		);

		Arc::try_unwrap(task_manager).expect("Task manager still has references").stop().await;
	}

	#[test(tokio::test(flavor = "multi_thread"))]
	async fn test_error_handling() {
		// This test verifies the correct error handling behavior

		// Create a mock with error simulation capability
		let core = Arc::new(MockCoreInner::new());

		// First, check how the mock behaves with a direct call to verify our
		// understanding
		core.fail_memtable.store(true, Ordering::SeqCst);
		let direct_result = core.compact_memtable();
		assert!(direct_result.is_err(), "Should return an error when fail_memtable is true");
		let memtable_count_after_direct = core.memtable_compactions.load(Ordering::SeqCst);
		println!("Memtable count after direct call: {memtable_count_after_direct}");

		// Reset counters
		core.memtable_compactions.store(0, Ordering::SeqCst);
		core.level_compactions.store(0, Ordering::SeqCst);

		// Now create the task manager and run the actual test
		let opts = Arc::new(Options::default());
		let task_manager = TaskManager::new(
			Arc::clone(&core) as Arc<dyn CompactionOperations>,
			opts,
			test_write_stall(),
		);

		// Trigger memtable compaction that will fail
		task_manager.wake_up_memtable();
		time::sleep(Duration::from_millis(100)).await;

		// Read the actual counts to understand the real behavior
		let memtable_count = core.memtable_compactions.load(Ordering::SeqCst);
		let level_count = core.level_compactions.load(Ordering::SeqCst);

		println!(
            "After wake_up_memtable with failure: memtable_count={memtable_count}, level_count={level_count}"
        );

		assert!(
			level_count == 0,
			"Level compaction was triggered after memtable failure. Expected 0, got {level_count}"
		);

		// Reset counters
		core.memtable_compactions.store(0, Ordering::SeqCst);
		core.level_compactions.store(0, Ordering::SeqCst);

		// Set memtable to succeed but level to fail
		core.fail_memtable.store(false, Ordering::SeqCst);
		core.fail_level.store(true, Ordering::SeqCst);

		// Trigger memtable compaction (which should succeed)
		task_manager.wake_up_memtable();
		time::sleep(Duration::from_millis(100)).await;

		// Read counts again
		let memtable_count = core.memtable_compactions.load(Ordering::SeqCst);
		let level_count = core.level_compactions.load(Ordering::SeqCst);
		println!("After wake_up_memtable with success but level failure: memtable_count={memtable_count}, level_count={level_count}");

		// Reset counters
		core.memtable_compactions.store(0, Ordering::SeqCst);
		core.level_compactions.store(0, Ordering::SeqCst);

		// Fix level compaction and try direct level compaction
		core.fail_level.store(false, Ordering::SeqCst);
		task_manager.wake_up_level();
		time::sleep(Duration::from_millis(100)).await;

		// Read final counts
		let level_count = core.level_compactions.load(Ordering::SeqCst);
		println!("After wake_up_level with success: level_count={level_count}");

		stop_within_a_bound(task_manager).await;
	}

	#[test(tokio::test(flavor = "multi_thread"))]
	async fn test_task_from_fail() {
		let opts = Arc::new(Options::default());
		// Create a core that will fail on the first attempt but succeed on subsequent
		// attempts
		let core = Arc::new(MockCoreInner::new());
		let task_manager = TaskManager::new(
			Arc::clone(&core) as Arc<dyn CompactionOperations>,
			opts,
			test_write_stall(),
		);

		// Make first memtable compaction fail
		core.fail_memtable.store(true, Ordering::SeqCst);

		// Trigger a failing compaction
		task_manager.wake_up_memtable();
		time::sleep(Duration::from_millis(100)).await;

		assert_eq!(core.memtable_compactions.load(Ordering::SeqCst), 0);

		// Make next memtable compaction succeed
		core.fail_memtable.store(false, Ordering::SeqCst);

		// The task runs the failed flush again by itself, and that succeeds
		wait_for(|| core.memtable_compactions.load(Ordering::SeqCst) == 1).await;

		// Task should still be responsive after error
		stop_within_a_bound(task_manager).await;
	}

	/// Waits for `condition`, which the tasks make true.
	async fn wait_for(condition: impl Fn() -> bool) {
		time::timeout(Duration::from_secs(10), async {
			while !condition() {
				time::sleep(Duration::from_millis(10)).await;
			}
		})
		.await
		.expect("timed out waiting for the background task");
	}

	/// Stops the tasks, failing the test if a flush that keeps failing is not let go of.
	async fn stop_within_a_bound(task_manager: TaskManager) {
		time::timeout(Duration::from_secs(10), task_manager.stop())
			.await
			.expect("stop returns while a flush is waiting to be retried");
	}

	#[test(tokio::test(flavor = "multi_thread"))]
	async fn test_failed_memtable_flush_is_retried_until_it_succeeds() {
		let core = Arc::new(MockCoreInner::new());
		core.memtable_failures.store(2, Ordering::SeqCst);
		let task_manager = TaskManager::new(
			Arc::clone(&core) as Arc<dyn CompactionOperations>,
			Arc::new(Options::default()),
			test_write_stall(),
		);

		task_manager.wake_up_memtable();
		wait_for(|| core.memtable_compactions.load(Ordering::SeqCst) == 1).await;

		assert_eq!(core.memtable_attempts.load(Ordering::SeqCst), 3);
		// The failure was recorded once, and the success ended it.
		assert_eq!(core.error_handler.error_count(), 1);
		assert!(core.error_handler.check_error().is_ok());
		task_manager.stop().await;
	}

	#[test(tokio::test(flavor = "multi_thread"))]
	async fn test_fatal_memtable_flush_failure_is_not_retried() {
		let write_stall = test_write_stall();
		let core = Arc::new(MockCoreInner::new());
		core.fail_memtable.store(true, Ordering::SeqCst);
		core.memtable_failure_is_io.store(true, Ordering::SeqCst);
		let task_manager = TaskManager::new(
			Arc::clone(&core) as Arc<dyn CompactionOperations>,
			Arc::new(Options::default()),
			Arc::clone(&write_stall),
		);

		task_manager.wake_up_memtable();
		wait_for(|| core.error_handler.is_db_stopped()).await;
		time::sleep(Duration::from_millis(300)).await;

		// The fatal failure is not retried: the only extra attempt is an empty queue check from a
		// wake-up that landed while the fatal round was running (its pending flag was already set).
		assert!(core.memtable_attempts.load(Ordering::SeqCst) <= 2);
		// A fatal failure refuses every writer after it, and no success ends it.
		assert!(write_stall.check().await.is_err());
		core.fail_memtable.store(false, Ordering::SeqCst);
		task_manager.wake_up_memtable();
		wait_for(|| core.memtable_compactions.load(Ordering::SeqCst) >= 1).await;
		assert!(core.error_handler.check_error().is_err());
		task_manager.stop().await;
	}

	/// A flush that fails once a commit group stopped the database is refused for good, not a
	/// failure that passes: it is not run again, and a later success does not end the stop.
	#[test(tokio::test(flavor = "multi_thread"))]
	async fn test_flush_failing_on_a_database_a_commit_group_stopped_is_not_retried() {
		let write_stall = test_write_stall();
		let core = Arc::new(MockCoreInner::new());
		core.error_handler.stop_commit_group(Error::DatabaseStopped("group".into()));
		core.fail_memtable.store(true, Ordering::SeqCst);
		let task_manager = TaskManager::new(
			Arc::clone(&core) as Arc<dyn CompactionOperations>,
			Arc::new(Options::default()),
			Arc::clone(&write_stall),
		);

		task_manager.wake_up_memtable();
		wait_for(|| core.memtable_attempts.load(Ordering::SeqCst) >= 1).await;
		// The first wait of a retry is 50 ms: a retry would have run again by now. The only extra
		// attempt is an empty queue check from a wake-up that landed while the first round ran.
		time::sleep(Duration::from_millis(400)).await;
		assert!(core.memtable_attempts.load(Ordering::SeqCst) <= 2);

		// A flush that succeeds on a later wake ends its own failure, not the stop.
		core.fail_memtable.store(false, Ordering::SeqCst);
		task_manager.wake_up_memtable();
		wait_for(|| core.memtable_compactions.load(Ordering::SeqCst) >= 1).await;
		assert!(matches!(core.error_handler.check_error(), Err(Error::DatabaseStopped(_))));
		assert!(core.error_handler.commit_group_error().is_some());
		assert!(write_stall.check().await.is_err(), "writers stay refused");
		task_manager.stop().await;
	}

	#[test(tokio::test(flavor = "multi_thread"))]
	async fn test_stop_does_not_wait_for_a_flush_that_keeps_failing() {
		let core = Arc::new(MockCoreInner::new());
		core.fail_memtable.store(true, Ordering::SeqCst);
		let task_manager = TaskManager::new(
			Arc::clone(&core) as Arc<dyn CompactionOperations>,
			Arc::new(Options::default()),
			test_write_stall(),
		);

		task_manager.wake_up_memtable();
		wait_for(|| core.memtable_attempts.load(Ordering::SeqCst) >= 3).await;

		stop_within_a_bound(task_manager).await;
	}

	struct AboveThresholdProvider {
		l0_files: usize,
	}

	impl WriteStallCountProvider for AboveThresholdProvider {
		fn get_stall_counts(&self) -> StallCounts {
			StallCounts {
				immutable_memtables: 0,
				l0_files: self.l0_files,
			}
		}
	}

	fn stalled_write_stall(l0_files: usize) -> Arc<WriteStallController> {
		let provider: Arc<dyn WriteStallCountProvider> = Arc::new(AboveThresholdProvider {
			l0_files,
		});
		let thresholds = StallThresholds::new(2, 12);
		Arc::new(WriteStallController::new(provider, thresholds))
	}

	#[test(tokio::test(flavor = "multi_thread"))]
	async fn test_stalled_writer_unblocked_on_level_compaction_failure() {
		let write_stall = stalled_write_stall(20);
		let core = Arc::new(MockCoreInner::new());
		core.fail_level.store(true, Ordering::SeqCst);

		let opts = Arc::new(Options::default());
		let task_manager = TaskManager::new(
			Arc::clone(&core) as Arc<dyn CompactionOperations>,
			opts,
			Arc::clone(&write_stall),
		);

		let stall_clone = Arc::clone(&write_stall);
		let writer_handle = tokio::spawn(async move { stall_clone.check().await });

		// Let the writer enter the stall loop
		time::sleep(Duration::from_millis(50)).await;

		// Trigger level compaction that will fail, which should call signal_shutdown()
		task_manager.wake_up_level();

		let result = time::timeout(Duration::from_secs(2), writer_handle).await;
		let writer_result = result
			.expect("Writer should not timeout (was it unblocked?)")
			.expect("Writer task should not panic");

		assert!(
			writer_result.is_err(),
			"Stalled writer should return Err(PipelineStall) after compaction failure"
		);

		task_manager.stop().await;
	}

	#[test(tokio::test(flavor = "multi_thread"))]
	async fn test_stalled_writer_unblocked_on_memtable_flush_failure() {
		let write_stall = stalled_write_stall(20);
		let core = Arc::new(MockCoreInner::new());
		core.fail_memtable.store(true, Ordering::SeqCst);

		let opts = Arc::new(Options::default());
		let task_manager = TaskManager::new(
			Arc::clone(&core) as Arc<dyn CompactionOperations>,
			opts,
			Arc::clone(&write_stall),
		);

		let stall_clone = Arc::clone(&write_stall);
		let writer_handle = tokio::spawn(async move { stall_clone.check().await });

		// Let the writer enter the stall loop
		time::sleep(Duration::from_millis(50)).await;

		// Trigger memtable flush that will fail, which should call signal_shutdown()
		task_manager.wake_up_memtable();

		let result = time::timeout(Duration::from_secs(2), writer_handle).await;
		let writer_result = result
			.expect("Writer should not timeout (was it unblocked?)")
			.expect("Writer task should not panic");

		assert!(
			writer_result.is_err(),
			"Stalled writer should return Err(PipelineStall) after flush failure"
		);

		stop_within_a_bound(task_manager).await;
	}

	#[test(tokio::test(flavor = "multi_thread"))]
	async fn test_multiple_stalled_writers_unblocked_on_failure() {
		let write_stall = stalled_write_stall(20);
		let core = Arc::new(MockCoreInner::new());
		core.fail_level.store(true, Ordering::SeqCst);

		let opts = Arc::new(Options::default());
		let task_manager = TaskManager::new(
			Arc::clone(&core) as Arc<dyn CompactionOperations>,
			opts,
			Arc::clone(&write_stall),
		);

		let mut writer_handles = Vec::new();
		for _ in 0..5 {
			let stall_clone = Arc::clone(&write_stall);
			writer_handles.push(tokio::spawn(async move { stall_clone.check().await }));
		}

		// Let all writers enter the stall loop
		time::sleep(Duration::from_millis(50)).await;

		// Trigger level compaction failure — signal_shutdown uses notify_waiters
		// which must wake ALL 5 writers, not just one
		task_manager.wake_up_level();

		for (i, handle) in writer_handles.into_iter().enumerate() {
			let result = time::timeout(Duration::from_secs(2), handle).await;
			let writer_result = result
				.unwrap_or_else(|_| panic!("Writer {i} timed out (not unblocked)"))
				.unwrap_or_else(|e| panic!("Writer {i} panicked: {e}"));
			assert!(writer_result.is_err(), "Writer {i} should return Err(PipelineStall)");
		}

		task_manager.stop().await;
	}
}

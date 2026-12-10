//! Compaction failures an online recovery can end.
//!
//! A compaction that fails with an I/O error writes no live table: its inputs stay, its outputs
//! are removed, so the background task can run it again. The success ends the error the failure
//! recorded, and writes are accepted again without reopening the database. Corruption does not
//! heal by retrying, so it stays and refuses writes until the database is reopened.

use std::sync::Arc;
use std::time::{Duration, Instant};

use tempdir::TempDir;
use test_log::test;

use crate::error::BackgroundErrorReason;
use crate::levels::{fail_replacements, heal_replacements, ReplaceFailure};
use crate::{ErrorSeverity, Mode, Options, Tree};

/// How long a test waits for something the background task makes true.
const REACHED: Duration = Duration::from_secs(20);

fn open(path: &std::path::Path) -> Arc<Tree> {
	Arc::new(
		Tree::new(Arc::new(Options {
			path: path.to_path_buf(),
			// Two L0 files trigger a compaction.
			level0_max_files: 2,
			l0_stall_threshold: 100,
			memtable_stall_threshold: 1000,
			flush_on_close: false,
			..Default::default()
		}))
		.unwrap(),
	)
}

async fn put(tree: &Tree, range: std::ops::Range<usize>) {
	for chunk in range.collect::<Vec<_>>().chunks(25) {
		let mut txn = tree.begin().unwrap();
		txn.set_durability(crate::Durability::Immediate);
		for &i in chunk {
			txn.set(format!("key_{i:06}").into_bytes(), vec![b'v'; 80]).unwrap();
		}
		txn.commit().await.unwrap();
	}
}

fn contents(tree: &Tree) -> Vec<(Vec<u8>, Vec<u8>)> {
	let txn = tree.begin_with_mode(Mode::ReadOnly).unwrap();
	let all = super::collect_transaction_all(&mut txn.iter().unwrap()).unwrap();
	drop(txn);
	all
}

/// The sstable files on disk, by id.
fn disk_ids(tree: &Tree) -> Vec<u64> {
	let mut ids: Vec<u64> = std::fs::read_dir(tree.core.inner.opts.sstable_dir())
		.unwrap()
		.filter_map(|entry| {
			let name = entry.ok()?.file_name().to_string_lossy().into_owned();
			if name.ends_with(".sst") && name.len() == 24 {
				name[..20].parse().ok()
			} else {
				None
			}
		})
		.collect();
	ids.sort_unstable();
	ids
}

fn listed_ids(tree: &Tree) -> Vec<u64> {
	let mut ids: Vec<u64> =
		tree.core.inner.level_manifest.read().unwrap().iter().map(|t| t.id).collect();
	ids.sort_unstable();
	ids
}

/// Removes the failpoint when the test ends, however it ends.
struct Healed(std::path::PathBuf);

impl Drop for Healed {
	fn drop(&mut self) {
		heal_replacements(&self.0);
	}
}

async fn wait_until(what: &str, condition: impl Fn() -> bool) {
	let start = Instant::now();
	while !condition() {
		assert!(start.elapsed() < REACHED, "timed out waiting for {what}");
		tokio::time::sleep(Duration::from_millis(10)).await;
	}
}

/// A compaction whose manifest write fails before the rename (a temporary file that cannot be
/// created, as a full or flickering disk gives) fails with an I/O error, which may pass: the
/// background task runs it again, the success ends the error, and writes resume without a
/// restart. Neither the failed attempt nor the retry leaves a file that no manifest lists.
#[test(tokio::test(flavor = "multi_thread", worker_threads = 4))]
async fn a_compaction_that_cannot_write_its_manifest_recovers_online() {
	let dir = TempDir::new("compaction_recover_online").unwrap();
	let tree = open(dir.path());
	put(&tree, 0..40).await;
	tree.flush().unwrap();
	put(&tree, 40..80).await;
	tree.flush().unwrap();
	assert_eq!(tree.core.inner.l0_file_count(), 2, "two L0 files await a compaction");

	// Fail the first compaction's manifest write before the rename: the manifest stays as it
	// was, and the compaction may be run again.
	let manifest = tree.core.inner.opts.manifest_file_path(0);
	let _healed = Healed(manifest.clone());
	fail_replacements(&manifest, ReplaceFailure::BeforeRename, 0, 1);

	let before = contents(&tree);
	tree.core.task_manager.lock().unwrap().as_ref().unwrap().wake_up_level();

	wait_until("the failure to be recorded", || {
		tree.core.inner.error_handler.check_error().is_err()
	})
	.await;
	let failure = tree.core.inner.error_handler.get_error().unwrap();
	assert_eq!(failure.reason, BackgroundErrorReason::Compaction);
	assert_eq!(failure.severity, ErrorSeverity::HardError, "an I/O failure may pass");
	assert_eq!(tree.core.inner.l0_file_count(), 2, "the inputs stay");
	assert_eq!(contents(&tree), before, "reads keep working");
	assert_eq!(
		disk_ids(&tree),
		listed_ids(&tree),
		"the failed compaction left no file that no manifest lists"
	);

	// The retry (the failpoint is spent) succeeds, ends the error, and the tree takes writes.
	wait_until("the error to clear", || tree.core.inner.error_handler.check_error().is_ok()).await;
	assert!(tree.core.inner.error_handler.commit_group_error().is_none(), "no group stopped it");
	assert_eq!(tree.core.inner.l0_file_count(), 0, "the retry merged the inputs");
	assert_eq!(
		disk_ids(&tree),
		listed_ids(&tree),
		"the retry left no file that no manifest lists"
	);

	put(&tree, 80..120).await;
	let mut expected = before.clone();
	for i in 80..120 {
		expected.push((format!("key_{i:06}").into_bytes(), vec![b'v'; 80]));
	}
	expected.sort();
	let mut seen = contents(&tree);
	seen.sort();
	assert_eq!(seen, expected, "writes resume and every key is readable");

	tree.close().await.unwrap();
	let reopened = open(dir.path());
	let mut recovered = contents(&reopened);
	recovered.sort();
	assert_eq!(recovered, expected, "the reopened tree holds every commit");
	assert_eq!(disk_ids(&reopened), listed_ids(&reopened), "no orphan after a reopen");
	reopened.close().await.unwrap();
}

/// A compaction that reports corruption stops the database for good: the background task runs it
/// no more, and the error is reported to every committer without a restart ending it.
#[test(tokio::test(flavor = "multi_thread", worker_threads = 4))]
async fn a_compaction_corruption_stays_and_refuses_writes() {
	let dir = TempDir::new("compaction_corruption").unwrap();
	let tree = open(dir.path());
	put(&tree, 0..20).await;
	// A compaction reports that a table failed its checksum.
	tree.core.inner.error_handler.set_error(
		crate::Error::Corruption("a table failed its checksum".into()),
		BackgroundErrorReason::Compaction,
	);
	let mut txn = tree.begin().unwrap();
	txn.set(b"later", b"v").unwrap();
	let refused = txn.commit().await;
	assert!(matches!(refused, Err(crate::Error::Corruption(_))), "{refused:?}");
	assert!(tree.core.inner.error_handler.is_db_stopped());
	assert!(
		!tree.core.inner.error_handler.recover(BackgroundErrorReason::Compaction),
		"no success of a compaction ends corruption"
	);
	tree.close().await.ok();
}

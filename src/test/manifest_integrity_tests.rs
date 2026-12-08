//! Integrity protection of the manifest.
//!
//! A manifest written by this version carries a checksum and a magic at both
//! ends. Changing any byte of it must refuse the open instead of being read as
//! a different, still well-formed manifest (the version field and the table
//! list are the fields a silent flip used to change). A refused open must not
//! touch the manifest, so the damaged file can be replaced and the database
//! opened again. A manifest written by an older version has no envelope and
//! still opens; the next write protects it.

use std::fs;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use tempfile::TempDir;
use test_log::test;

use crate::levels::{
	wrap_manifest_payload, MANIFEST_INTEGRITY_HEADER_LEN, MANIFEST_INTEGRITY_TRAILER_LEN,
};
use crate::{Error, Options, Tree};

const KEY_COUNT: usize = 60;

fn key(i: usize) -> Vec<u8> {
	format!("key_{i:04}").into_bytes()
}

fn value(i: usize) -> Vec<u8> {
	format!("value_{i:04}_{}", "x".repeat(32)).into_bytes()
}

fn db_options(path: &Path) -> Arc<Options> {
	Arc::new(Options {
		path: path.to_path_buf(),
		flush_on_close: false,
		..Default::default()
	})
}

async fn commit_range(tree: &Tree, range: Range<usize>) {
	let mut txn = tree.begin().unwrap();
	for i in range {
		txn.set(key(i), value(i)).unwrap();
	}
	txn.commit().await.unwrap();
}

fn assert_all_keys_present(tree: &Tree) {
	let txn = tree.begin().unwrap();
	for i in 0..KEY_COUNT {
		assert_eq!(txn.get(key(i)).unwrap(), Some(value(i)), "key {i} must survive");
	}
}

/// Writes a database whose manifest holds at least one table and no live WAL
/// segment that recovery would flush, so opening it again writes nothing.
async fn closed_database() -> (TempDir, Arc<Options>) {
	let dir = TempDir::new().unwrap();
	let opts = db_options(dir.path());

	let tree = Tree::new(Arc::clone(&opts)).unwrap();
	commit_range(&tree, 0..KEY_COUNT).await;
	tree.flush().unwrap();
	tree.close().await.unwrap();

	(dir, opts)
}

fn manifest_bytes(opts: &Options) -> Vec<u8> {
	fs::read(opts.manifest_file_path(0)).unwrap()
}

/// The bare payload of a manifest written by this version, without its envelope.
fn payload(bytes: &[u8]) -> &[u8] {
	&bytes[MANIFEST_INTEGRITY_HEADER_LEN..bytes.len() - MANIFEST_INTEGRITY_TRAILER_LEN]
}

fn expect_refused_without_touching(opts: &Arc<Options>) -> Error {
	let manifest = opts.manifest_file_path(0);
	let before = fs::read(&manifest).unwrap();
	// Provenance of a rewrite: a refused open must not replace the file either.
	let before_meta = fs::metadata(&manifest).unwrap().modified().unwrap();

	fs::create_dir_all(&opts.path).unwrap();
	fs::write(opts.path.join("LOCK"), b"sentinel\n").unwrap();
	let lock_before = fs::read(opts.path.join("LOCK")).unwrap();

	let err = match Tree::new(Arc::clone(opts)) {
		Ok(tree) => {
			drop(tree);
			panic!("the open must be refused");
		}
		Err(err) => err,
	};

	assert_eq!(fs::read(&manifest).unwrap(), before, "the refused open rewrote the manifest");
	assert_eq!(
		fs::metadata(&manifest).unwrap().modified().unwrap(),
		before_meta,
		"the refused open replaced the manifest"
	);
	assert_eq!(
		fs::read(opts.path.join("LOCK")).unwrap(),
		lock_before,
		"the refused open ran past the manifest check and took the lock"
	);
	err
}

fn expect_corruption(err: Error, opts: &Options) {
	match err {
		Error::ManifestCorruption(msg) => assert!(
			msg.contains(opts.manifest_file_path(0).to_str().unwrap()),
			"the message must name the manifest: {msg}"
		),
		other => panic!("expected ManifestCorruption, got: {other}"),
	}
}

/// Damages the manifest of a healthy database with `damage`, requires the open
/// to be refused as corruption, then puts the original bytes back and shows
/// that the database still opens with every key.
async fn refuses_damaged_manifest(damage: impl FnOnce(&mut Vec<u8>)) {
	let (_dir, opts) = closed_database().await;
	let manifest = manifest_bytes(&opts);
	let mut damaged = manifest.clone();
	damage(&mut damaged);
	assert_ne!(damaged, manifest, "the damage must change the bytes");
	fs::write(opts.manifest_file_path(0), &damaged).unwrap();

	expect_corruption(expect_refused_without_touching(&opts), &opts);

	fs::write(opts.manifest_file_path(0), &manifest).unwrap();
	let tree = Tree::new(Arc::clone(&opts)).unwrap();
	assert_all_keys_present(&tree);
	tree.close().await.unwrap();
}

// ---------------------------------------------------------------------------
// Damage anywhere in a protected manifest is refused
// ---------------------------------------------------------------------------

#[test(tokio::test)]
async fn manifest_with_a_flipped_payload_byte_is_refused() {
	refuses_damaged_manifest(|bytes| {
		let offset = MANIFEST_INTEGRITY_HEADER_LEN + 25;
		bytes[offset] ^= 0x01;
	})
	.await;
}

/// The version field sits right behind the envelope. Flipping it used to be
/// read as "an unsupported version" for one value and as a valid V1 manifest
/// for another; with the envelope it is a checksum failure.
#[test(tokio::test)]
async fn manifest_with_a_flipped_version_inside_the_payload_is_refused() {
	refuses_damaged_manifest(|bytes| bytes[MANIFEST_INTEGRITY_HEADER_LEN + 1] ^= 0x01).await;
}

/// The reported case: a byte of the recovered metadata (here the table id in
/// level 0, at payload offset 31: after version, next_table_id, log_number,
/// last_sequence, level count and table count) changes. The file still parses
/// with a different table id, which is exactly the silent change to refuse.
#[test(tokio::test)]
async fn manifest_with_a_flipped_table_id_is_refused() {
	refuses_damaged_manifest(|bytes| {
		bytes[MANIFEST_INTEGRITY_HEADER_LEN + 31] ^= 0x01;
	})
	.await;
}

#[test(tokio::test)]
async fn manifest_with_a_flipped_checksum_is_refused() {
	refuses_damaged_manifest(|bytes| bytes[MANIFEST_INTEGRITY_HEADER_LEN - 1] ^= 0x01).await;
}

#[test(tokio::test)]
async fn manifest_with_a_flipped_length_is_refused() {
	refuses_damaged_manifest(|bytes| bytes[MANIFEST_INTEGRITY_HEADER_LEN - 16] ^= 0x01).await;
}

#[test(tokio::test)]
async fn manifest_with_a_damaged_leading_magic_is_refused() {
	refuses_damaged_manifest(|bytes| bytes[1] ^= 0x01).await;
}

#[test(tokio::test)]
async fn manifest_with_a_damaged_trailing_magic_is_refused() {
	refuses_damaged_manifest(|bytes| {
		let last = bytes.len() - 1;
		bytes[last] ^= 0x01;
	})
	.await;
}

/// A cut-off protected manifest cannot fall back to the older, unprotected
/// format even when its surviving prefix would decode: the leading magic keeps
/// it on the protected path.
#[test(tokio::test)]
async fn manifest_cut_off_at_various_points_is_refused() {
	for cut in [
		MANIFEST_INTEGRITY_HEADER_LEN - 1,
		1,
		MANIFEST_INTEGRITY_HEADER_LEN + 20,
		MANIFEST_INTEGRITY_HEADER_LEN + 60,
	] {
		refuses_damaged_manifest(|bytes| bytes.truncate(cut)).await;
	}
}

/// Removing the envelope's header leaves a file that ends with the magic, so
/// it is refused rather than decoded through the unprotected format.
#[test(tokio::test)]
async fn manifest_with_its_header_stripped_is_refused() {
	refuses_damaged_manifest(|bytes| {
		bytes.drain(..MANIFEST_INTEGRITY_HEADER_LEN);
	})
	.await;
}

// ---------------------------------------------------------------------------
// Older manifests still open, and the next write protects them
// ---------------------------------------------------------------------------

/// A file written before integrity protection is its bare payload. It opens
/// unchanged, and the first write the database makes replaces it with a
/// protected file.
#[test(tokio::test)]
async fn a_manifest_from_an_older_version_opens_and_is_protected_on_the_next_write() {
	let (_dir, opts) = closed_database().await;
	let protected = manifest_bytes(&opts);
	let legacy = payload(&protected).to_vec();
	fs::write(opts.manifest_file_path(0), &legacy).unwrap();

	// The bare payload really is the older layout: it no longer carries the magic.
	assert!(!legacy.starts_with(b"SKV-MANIFEST-v1"));

	let tree = Tree::new(Arc::clone(&opts)).unwrap();
	assert_all_keys_present(&tree);

	// A write makes the manifest be written again, now protected.
	commit_range(&tree, KEY_COUNT..KEY_COUNT + 10).await;
	tree.flush().unwrap();
	tree.close().await.unwrap();

	let written = manifest_bytes(&opts);
	assert!(
		written.len() >= MANIFEST_INTEGRITY_HEADER_LEN + MANIFEST_INTEGRITY_TRAILER_LEN,
		"the rewritten manifest must carry its envelope"
	);
	assert_eq!(written, wrap_manifest_payload(payload(&written)));

	reopen_and_verify(&opts).await;
}

async fn reopen_and_verify(opts: &Arc<Options>) {
	let tree = Tree::new(Arc::clone(opts)).unwrap();
	assert_all_keys_present(&tree);
	tree.close().await.unwrap();
}

/// Opening a healthy database does not write or replace its manifest: the
/// integrity check is a read of bytes the open already loads.
#[test(tokio::test)]
async fn a_healthy_open_does_not_rewrite_the_manifest() {
	let (_dir, opts) = closed_database().await;
	let manifest = opts.manifest_file_path(0);
	let before = fs::read(&manifest).unwrap();
	let before_meta = fs::metadata(&manifest).unwrap().modified().unwrap();

	let tree = Tree::new(Arc::clone(&opts)).unwrap();
	assert_all_keys_present(&tree);
	tree.close().await.unwrap();

	assert_eq!(fs::read(&manifest).unwrap(), before, "opening rewrote the manifest");
	assert_eq!(
		fs::metadata(&manifest).unwrap().modified().unwrap(),
		before_meta,
		"opening replaced the manifest"
	);
}

/// A manifest that is protected twice (the envelope of an envelope) is not a
/// manifest this version writes, and is refused instead of being guessed at.
#[test(tokio::test)]
async fn a_double_wrapped_manifest_is_refused() {
	refuses_damaged_manifest(|bytes| {
		let inner = bytes.clone();
		*bytes = wrap_manifest_payload(&inner);
	})
	.await;
}

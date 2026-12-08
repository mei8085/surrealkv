use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::batch::Batch;
use crate::error::{Error, Result};
use crate::lsm::fsync_directory;
use crate::memtable::MemTable;
use crate::wal::manager::Wal;
use crate::wal::reader::{Reader, Reporter};
use crate::wal::{
	calculate_crc32, get_segment_range, list_segment_ids, CompressionType, Error as WalError,
	RecordType, SegmentRef, BLOCK_SIZE, HEADER_SIZE,
};

/// Summary of the actions taken while replaying the WAL at database open.
///
/// The default (all zero/empty) is returned when recovery only read valid
/// records and modified nothing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WalRecoveryReport {
	/// Number of WAL segments that yielded at least one batch.
	pub segments_replayed: usize,
	/// Number of valid batches replayed across all segments.
	pub records_replayed: usize,
	/// Number of intact records after the damage point that were discarded by
	/// an explicit salvage (`WalRecoveryMode::SalvageValidPrefix` or the
	/// backward-compatible `TolerateCorruptedWithRepair`). Always zero for
	/// the default `TolerateTornTail` mode, which refuses such damage.
	pub records_dropped: usize,
	/// Number of bytes trimmed from WAL segment files.
	pub bytes_trimmed: u64,
	/// Quarantine copies (`<id>.wal.corrupt[.n]`) made before a segment was
	/// truncated.
	pub quarantined_files: Vec<PathBuf>,
}

/// How a read failure during replay is classified, which decides whether
/// recovery may discard the damaged bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum WalDamage {
	/// An incomplete write at the end of the newest segment: nothing valid
	/// follows the damage. The damaged tail may be trimmed.
	TornTail {
		/// File offset of the end of the last complete record.
		last_valid_offset: usize,
		file_size: u64,
	},
	/// Damage that is not a removable tail: it sits inside a segment with
	/// intact records after it, or in a segment that is not the newest one
	/// (a sealed/older log cannot end in a write that was still in progress
	/// when the database stopped). Opening must be refused and the files left
	/// untouched unless the caller explicitly salvages.
	InteriorCorruption {
		last_valid_offset: usize,
		/// Intact, fully framed batches found after the damage point.
		intact_records_after: usize,
		is_last_segment: bool,
		file_size: u64,
	},
}

/// Default implementation of the Reporter trait for standard
/// recovery operations.
pub struct DefaultReporter {
	/// Count of corruption events encountered
	corruption_count: usize,
}

impl DefaultReporter {
	/// Creates a new DefaultReporter.
	pub fn new(_log_number: u64) -> Self {
		Self {
			corruption_count: 0,
		}
	}
}

impl Reporter for DefaultReporter {
	fn corruption(&mut self, bytes: usize, reason: &str, log_number: u64) {
		tracing::error!("Corruption in WAL {}: {} bytes lost - {}", log_number, bytes, reason);
		self.corruption_count += 1;
	}
}

/// Applies `batch` to `current_memtable`, handling the case where it doesn't fit.
///
/// The decoded batch is consumed: its keys and values move directly into the
/// ART arena (`MemTable::add_owned`), which is the same path the live commit
/// pipeline uses and avoids cloning every recovered entry several times.
///
/// On `Error::ArenaFull`:
/// - If `current_memtable` is already empty, the batch alone exceeds `arena_size` (this happens
///   when a live commit used the direct-to-L0 path for an oversized batch, see
///   `CoreInner::write_batch_direct_to_l0_sst`, and a crash then forces WAL replay of that same
///   batch). A dedicated memtable sized to fit exactly this batch is created and pushed to
///   `memtables` so recovery can still succeed, instead of failing hard.
/// - Otherwise, `current_memtable` is pushed to `memtables` as-is and a fresh,
///   `arena_size`-capacity memtable is created and the batch retried on it; if the batch still
///   doesn't fit on a fresh, empty memtable, the oversized-memtable fallback above is applied to it
///   instead.
///
/// Returns the memtable that should keep receiving subsequent batches for this segment
/// (either `current_memtable` unchanged, or a fresh `arena_size`-capacity replacement).
pub(crate) fn apply_batch_with_oversized_fallback(
	current_memtable: Arc<MemTable>,
	batch: &mut Batch,
	arena_size: usize,
	segment_id: u64,
	memtables: &mut Vec<(Arc<MemTable>, bool, u64)>,
) -> Result<Arc<MemTable>> {
	let needed = batch.memtable_size_estimate();
	match current_memtable.add_owned(batch, needed) {
		Ok(()) => Ok(current_memtable),
		Err(Error::ArenaFull) => {
			// `add_owned` only fails with ArenaFull at the upfront reservation, before any
			// entry is moved, so the batch is still intact here.
			if current_memtable.is_empty() {
				let capacity = needed as usize + 4096;
				let oversized = Arc::new(MemTable::new(capacity));
				oversized.add_owned(batch, needed)?;
				memtables.push((oversized, true, segment_id));
				return Ok(Arc::new(MemTable::new(arena_size)));
			}

			tracing::warn!(
				"WAL segment #{:020} exceeds single memtable capacity, splitting",
				segment_id
			);
			memtables.push((Arc::clone(&current_memtable), false, segment_id));
			let fresh = Arc::new(MemTable::new(arena_size));
			match fresh.add_owned(batch, needed) {
				Ok(()) => Ok(fresh),
				Err(Error::ArenaFull) => {
					let capacity = needed as usize + 4096;
					let oversized = Arc::new(MemTable::new(capacity));
					oversized.add_owned(batch, needed)?;
					memtables.push((oversized, true, segment_id));
					Ok(Arc::new(MemTable::new(arena_size)))
				}
				Err(e) => Err(e),
			}
		}
		Err(e) => Err(e),
	}
}

/// Result of [`replay_wal`]: the highest recovered sequence number and one
/// memtable per replayed segment (plus oversized fallback memtables).
#[cfg(test)]
type ReplayResult = (Option<u64>, Vec<(Arc<MemTable>, bool, u64)>);
/// Result of [`replay_wal_inner`], additionally counting replayed batches and
/// segments that held data.
pub(crate) type ReplayInnerResult =
	(Option<u64>, Vec<(Arc<MemTable>, bool, u64)>, usize, usize);

/// Replays the Write-Ahead Log (WAL) to recover recent writes.
///
/// Thin wrapper around [`replay_wal_inner`] for the in-crate tests that only
/// need the sequence number and memtables. The production open path uses
/// [`replay_wal_inner`] directly to collect a [`WalRecoveryReport`].
#[cfg(test)]
pub(crate) fn replay_wal(
	wal_dir: &Path,
	min_wal_number: u64,
	arena_size: usize,
) -> Result<ReplayResult> {
	let (max_seq_num, memtables, _batches, _segments) =
		replay_wal_inner(wal_dir, min_wal_number, arena_size)?;
	Ok((max_seq_num, memtables))
}

/// Replays the Write-Ahead Log (WAL) to recover recent writes, reporting the
/// number of batches and non-empty segments replayed.
///
/// Creates one memtable per WAL segment, matching the original design where
/// each WAL segment corresponds to one memtable.
///
/// # Arguments
/// * `wal_dir` - Path to the WAL directory
/// * `min_wal_number` - Minimum WAL number to replay (older segments are skipped)
/// * `arena_size` - Size for each memtable arena
///
/// # Returns
/// * `Ok((Some(max_seq_num), memtables, batches, segments))` - Recovered state
/// * `Ok((None, vec![], 0, 0))` - No data recovered
/// * `Err(...)` - Error during replay
pub(crate) fn replay_wal_inner(
	wal_dir: &Path,
	min_wal_number: u64,
	arena_size: usize,
) -> Result<ReplayInnerResult> {
	tracing::debug!("Starting WAL recovery from directory: {:?}", wal_dir);
	tracing::debug!(
		"WAL recovery parameters: min_wal_number={}, arena_size={}",
		min_wal_number,
		arena_size
	);

	// Check if WAL directory exists
	if !wal_dir.exists() {
		tracing::debug!("WAL directory does not exist, skipping recovery");
		return Ok((None, vec![], 0, 0));
	}

	if list_segment_ids(wal_dir, Some("wal"))?.is_empty() {
		tracing::debug!("No WAL segments found, skipping recovery");
		return Ok((None, vec![], 0, 0));
	}

	// Get range of segment IDs (looking for .wal files)
	let (first, last) = match get_segment_range(wal_dir, Some("wal")) {
		Ok(range) => range,
		Err(WalError::IO(ref io_err)) if io_err.kind() == std::io::ErrorKind::NotFound => {
			tracing::debug!("WAL segment range not found, skipping recovery");
			return Ok((None, vec![], 0, 0));
		}
		Err(e) => return Err(e.into()),
	};

	// If no segments, nothing to replay
	if first > last {
		tracing::debug!("No valid WAL segment range, skipping recovery");
		return Ok((None, vec![], 0, 0));
	}

	// Determine the range of segments to replay
	let start_segment = std::cmp::max(first, min_wal_number);

	if start_segment > last {
		tracing::debug!(
			"All WAL segments already flushed (last={:020}, min_log_number={:020})",
			last,
			min_wal_number
		);
		return Ok((None, vec![], 0, 0));
	}

	tracing::debug!("Replaying WAL segments #{:020} to #{:020}", start_segment, last);

	// Track statistics
	let mut max_seq_num: u64 = 0;
	let mut total_batches_replayed = 0;
	let mut segments_processed = 0;

	// Collect memtables - one per WAL segment
	let mut memtables: Vec<(Arc<MemTable>, bool, u64)> = Vec::new();

	// Get all segments in the directory
	let all_segments = SegmentRef::read_segments_from_directory(wal_dir, Some("wal"))?;

	// Collect segments to replay in order
	let mut segments_to_replay: Vec<SegmentRef> = Vec::new();
	for segment_id in start_segment..=last {
		if let Some(seg) = all_segments.iter().find(|seg| seg.id == segment_id) {
			segments_to_replay.push((*seg).clone());
		}
	}

	// Use parallel WAL decoder if multiple segments exist
	if segments_to_replay.len() > 1 {
		return crate::wal::parallel_recovery::replay_segments_sync(
			&segments_to_replay,
			arena_size,
		);
	}

	// Process single segment in order
	for segment_id in start_segment..=last {
		// Find this segment in the list
		let segment = match all_segments.iter().find(|seg| seg.id == segment_id) {
			Some(seg) => seg,
			None => {
				tracing::warn!(
					"WAL segment #{:020} not found in range [{:020}..{:020}], skipping.",
					segment_id,
					start_segment,
					last
				);
				continue;
			}
		};

		tracing::debug!("Processing WAL segment #{:020}", segment_id);

		// Create a new memtable for this segment
		let mut current_memtable = Arc::new(MemTable::new(arena_size));

		// Open the segment file
		let file = File::open(&segment.file_path)?;
		let reporter = Box::new(DefaultReporter::new(segment_id));
		let mut reader = Reader::with_options(file, Some(reporter), segment_id);

		let mut batches_in_segment = 0;
		let mut last_valid_offset = 0;

		// Process each record in this segment
		loop {
			match reader.read() {
				Ok((record_data, offset)) => {
					last_valid_offset = offset as usize;
					let mut batch = Batch::decode(record_data)?;
					let batch_highest_seq_num = batch.get_highest_seq_num();

					if batch_highest_seq_num > max_seq_num {
						max_seq_num = batch_highest_seq_num;
					}

					batches_in_segment += 1;

					tracing::debug!(
						"Replayed batch from WAL #{:020}: seq_num={}, entries={}, offset={}",
						segment_id,
						batch_highest_seq_num,
						batch.count(),
						offset
					);

					// Apply batch to current memtable, moving its keys/values into the
					// arena. Falls back to a dedicated oversized memtable if it (or a
					// fresh replacement) can't hold it.
					current_memtable = apply_batch_with_oversized_fallback(
						current_memtable,
						&mut batch,
						arena_size,
						segment_id,
						&mut memtables,
					)?;
				}
				Err(WalError::Corruption(err)) => {
					tracing::error!(
						"Corrupted WAL record detected in segment {:020} at offset {}: {}",
						segment_id,
						last_valid_offset,
						err
					);
					return Err(Error::wal_corruption(
						segment_id as usize,
						last_valid_offset,
						format!("Corrupted WAL record: {}", err),
					));
				}
				Err(WalError::IO(err)) if err.kind() == std::io::ErrorKind::UnexpectedEof => {
					break; // End of this segment
				}
				Err(err) => return Err(err.into()),
			}
		}

		// Save this segment's memtable if it has data
		if !current_memtable.is_empty() {
			memtables.push((current_memtable, false, segment_id));
		}

		if batches_in_segment > 0 {
			tracing::debug!(
				"Replayed {} batches from WAL segment #{:020}",
				batches_in_segment,
				segment_id
			);
			total_batches_replayed += batches_in_segment;
			segments_processed += 1;
		}
	}

	// Return results
	let result = if max_seq_num > 0 {
		Some(max_seq_num)
	} else {
		None
	};

	tracing::debug!(
		"WAL recovery complete: {} batches across {} segments, {} memtables created, max_seq_num={:?}",
		total_batches_replayed,
		segments_processed,
		memtables.len(),
		result
	);

	Ok((
		result,
		memtables,
		total_batches_replayed,
		segments_processed,
	))
}

// ===== Damage classification and controlled trimming =====

/// Whether `payload` is a decodable batch, directly or as a size-prefixed
/// LZ4 block (segments may carry a `SetCompressionType` record).
fn is_valid_batch_payload(payload: &[u8], compression: CompressionType) -> bool {
	if Batch::decode(payload).is_ok() {
		return true;
	}
	if compression == CompressionType::Lz4 {
		return lz4_flex::decompress_size_prepended(payload)
			.map(|decompressed| Batch::decode(&decompressed).is_ok())
			.unwrap_or(false);
	}
	false
}

/// Validates the WAL physical record starting at `data[pos]` (whose absolute
/// file offset is `start_offset + pos`). On success returns the position
/// immediately after the complete record (for a `Full` record) or after a
/// complete `First..Middle*..Last` fragmented batch. Returns `None` when the
/// bytes do not form a fully present, checksum-valid record chain ending in a
/// decodable batch.
fn try_validate_record(
	data: &[u8],
	start_offset: u64,
	pos: usize,
	compression: CompressionType,
) -> Option<usize> {
	if pos + HEADER_SIZE > data.len() {
		return None;
	}

	let abs_pos = start_offset + pos as u64;
	let offset_in_block = (abs_pos % BLOCK_SIZE as u64) as usize;

	// A record header never crosses a 32 KiB block boundary.
	if offset_in_block + HEADER_SIZE > BLOCK_SIZE {
		return None;
	}

	let header = &data[pos..pos + HEADER_SIZE];
	let crc = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
	let length = u16::from_be_bytes([header[4], header[5]]) as usize;
	let type_byte = header[6];

	if offset_in_block + HEADER_SIZE + length > BLOCK_SIZE
		|| pos + HEADER_SIZE + length > data.len()
	{
		return None;
	}

	let payload = &data[pos + HEADER_SIZE..pos + HEADER_SIZE + length];
	let expected_crc = calculate_crc32(&[type_byte], payload);
	if crc != expected_crc {
		return None;
	}

	if type_byte == RecordType::Full as u8 {
		return if is_valid_batch_payload(payload, compression) {
			Some(pos + HEADER_SIZE + length)
		} else {
			None
		};
	}

	if type_byte == RecordType::First as u8 {
		let mut accumulated = payload.to_vec();
		let mut cur_pos = pos + HEADER_SIZE + length;

		loop {
			let cur_abs_pos = start_offset + cur_pos as u64;
			let cur_offset_in_block = (cur_abs_pos % BLOCK_SIZE as u64) as usize;

			// Skip 1..6 bytes of zero padding at a block end, or an Empty
			// (type 0) padding record that fills the rest of a block.
			let remaining_in_block = BLOCK_SIZE - cur_offset_in_block;
			if remaining_in_block < HEADER_SIZE {
				if cur_pos + remaining_in_block > data.len() {
					return None;
				}
				let padding = &data[cur_pos..cur_pos + remaining_in_block];
				if !padding.iter().all(|&b| b == 0) {
					return None;
				}
				cur_pos += remaining_in_block;
				continue;
			} else if cur_pos + HEADER_SIZE <= data.len()
				&& data[cur_pos + 6] == RecordType::Empty as u8
			{
				if cur_pos + remaining_in_block > data.len() {
					return None;
				}
				cur_pos += remaining_in_block;
				continue;
			}

			if cur_pos + HEADER_SIZE > data.len() {
				return None;
			}

			let frag_abs_pos = start_offset + cur_pos as u64;
			let frag_offset_in_block = (frag_abs_pos % BLOCK_SIZE as u64) as usize;
			if frag_offset_in_block + HEADER_SIZE > BLOCK_SIZE {
				return None;
			}

			let frag_header = &data[cur_pos..cur_pos + HEADER_SIZE];
			let frag_crc =
				u32::from_be_bytes([frag_header[0], frag_header[1], frag_header[2], frag_header[3]]);
			let frag_length = u16::from_be_bytes([frag_header[4], frag_header[5]]) as usize;
			let frag_type = frag_header[6];

			if frag_offset_in_block + HEADER_SIZE + frag_length > BLOCK_SIZE
				|| cur_pos + HEADER_SIZE + frag_length > data.len()
			{
				return None;
			}

			let frag_payload =
				&data[cur_pos + HEADER_SIZE..cur_pos + HEADER_SIZE + frag_length];
			let frag_expected_crc = calculate_crc32(&[frag_type], frag_payload);
			if frag_crc != frag_expected_crc {
				return None;
			}

			if frag_type == RecordType::Middle as u8 {
				accumulated.extend_from_slice(frag_payload);
				cur_pos += HEADER_SIZE + frag_length;
				continue;
			} else if frag_type == RecordType::Last as u8 {
				accumulated.extend_from_slice(frag_payload);
				cur_pos += HEADER_SIZE + frag_length;
				return if is_valid_batch_payload(&accumulated, compression) {
					Some(cur_pos)
				} else {
					None
				};
			} else {
				return None;
			}
		}
	}

	// A Middle/Last/SetCompressionType at the start of a chain is not a
	// complete record at this position.
	None
}

/// Scans the segment file from `start_offset` onward and counts intact,
/// checksum-valid batch records reachable after it.
///
/// The scan is a best-effort structural probe used only to distinguish a
/// torn tail (no intact record follows the damage) from interior corruption
/// (confirmed records survive after the damage point). It never modifies the
/// file and is O(file tail) with a byte-wise resynchronisation on bad frames.
pub(crate) fn scan_valid_records_after(file_path: &Path, start_offset: u64) -> Result<usize> {
	let mut file = File::open(file_path)?;
	let file_size = file.metadata()?.len();
	if start_offset >= file_size {
		return Ok(0);
	}

	let compression = Wal::detect_compression_type(file_path).unwrap_or(CompressionType::None);

	file.seek(SeekFrom::Start(start_offset))?;
	let mut data = Vec::new();
	file.read_to_end(&mut data)?;

	let mut intact_count = 0;
	let mut pos = 0;

	while pos + HEADER_SIZE <= data.len() {
		let abs_pos = start_offset + pos as u64;
		let offset_in_block = (abs_pos % BLOCK_SIZE as u64) as usize;

		// A header cannot straddle a block boundary: skip to the next block.
		if offset_in_block + HEADER_SIZE > BLOCK_SIZE {
			pos += BLOCK_SIZE - offset_in_block;
			continue;
		}

		if let Some(next_pos) = try_validate_record(&data, start_offset, pos, compression) {
			intact_count += 1;
			pos = next_pos;
		} else {
			// Resynchronise one byte at a time; a valid frame later in the
			// tail is what proves the damage was interior.
			pos += 1;
		}
	}

	Ok(intact_count)
}

/// Classifies the failure at `last_valid_offset` in `file_path`.
///
/// `is_last_segment` says whether the segment is the newest `.wal` file in
/// the directory — the only segment that can hold an incomplete write from
/// the moment the database stopped.
pub(crate) fn classify_wal_damage(
	file_path: &Path,
	last_valid_offset: usize,
	is_last_segment: bool,
) -> Result<WalDamage> {
	let file_size = fs::metadata(file_path)?.len();
	let intact_records_after = scan_valid_records_after(file_path, last_valid_offset as u64)?;

	if is_last_segment && intact_records_after == 0 {
		Ok(WalDamage::TornTail {
			last_valid_offset,
			file_size,
		})
	} else {
		Ok(WalDamage::InteriorCorruption {
			last_valid_offset,
			intact_records_after,
			is_last_segment,
			file_size,
		})
	}
}

/// Copies `segment_id`'s WAL file to a quarantine path before it is trimmed,
/// keeping the last three generations per segment:
/// `<id>.wal.corrupt`, `<id>.wal.corrupt.1`, `<id>.wal.corrupt.2`.
///
/// The original segment is never moved or deleted: recovery truncates it in
/// place afterwards, and the quarantine copy preserves the damaged bytes for
/// offline analysis or manual recovery.
pub(crate) fn quarantine_wal_segment(wal_dir: &Path, segment_id: usize) -> Result<PathBuf> {
	let segment_path = wal_dir.join(format!("{segment_id:020}.wal"));
	if !segment_path.exists() {
		return Err(Error::Other(format!(
			"WAL segment {segment_id:020}.wal does not exist"
		)));
	}

	let corrupt_base = wal_dir.join(format!("{segment_id:020}.wal.corrupt"));
	let corrupt_1 = wal_dir.join(format!("{segment_id:020}.wal.corrupt.1"));
	let corrupt_2 = wal_dir.join(format!("{segment_id:020}.wal.corrupt.2"));

	if corrupt_2.exists() {
		let _ = fs::remove_file(&corrupt_2);
	}
	if corrupt_1.exists() {
		let _ = fs::rename(&corrupt_1, &corrupt_2);
	}
	if corrupt_base.exists() {
		let _ = fs::rename(&corrupt_base, &corrupt_1);
	}

	fs::copy(&segment_path, &corrupt_base)?;
	fsync_directory(wal_dir)?;

	Ok(corrupt_base)
}

/// Trims `segment_id`'s WAL in place to `last_valid_offset` after quarantining
/// the current bytes.
///
/// Returns the quarantine path and the number of bytes removed. The caller is
/// responsible for having classified the damage as either a proven torn tail
/// or an explicitly requested salvage.
pub(crate) fn repair_corrupted_wal_segment(
	wal_dir: &Path,
	segment_id: usize,
	last_valid_offset: usize,
) -> Result<(PathBuf, u64)> {
	let segment_path = wal_dir.join(format!("{segment_id:020}.wal"));
	if !segment_path.exists() {
		return Err(Error::Other(format!(
			"WAL segment {segment_id:020}.wal does not exist"
		)));
	}

	// 1. Preserve the damaged segment before touching it.
	let quarantine_path = quarantine_wal_segment(wal_dir, segment_id)?;

	// 2. Truncate the same inode to the end of the last complete record and
	//    persist the truncation.
	let file = OpenOptions::new().write(true).open(&segment_path)?;
	let old_len = file.metadata()?.len();
	if last_valid_offset as u64 > old_len {
		return Err(Error::Other(format!(
			"refusing to trim WAL segment {segment_id} to offset {last_valid_offset} past its length {old_len}"
		)));
	}
	file.set_len(last_valid_offset as u64)?;
	file.sync_all()?;
	drop(file);
	fsync_directory(wal_dir)?;

	// 3. Remove a leftover repair directory from the old rewrite-based repair.
	let repair_dir = wal_dir.join("repair_temp");
	if repair_dir.exists() {
		let _ = fs::remove_dir_all(&repair_dir);
	}

	let bytes_trimmed = old_len.saturating_sub(last_valid_offset as u64);
	tracing::info!(
		"Trimmed WAL segment {segment_id:020} to offset {last_valid_offset} (removed {bytes_trimmed} bytes); \
		 damaged original preserved at {}",
		quarantine_path.display()
	);
	Ok((quarantine_path, bytes_trimmed))
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
	use std::fs;
	use std::io::{Seek, Write};

	use tempfile::TempDir;
	use test_log::test;

	use super::*;
	use crate::wal::manager::Wal;
	use crate::wal::Options;
	use crate::{LSMIterator, WalRecoveryMode};

	#[test]
	fn test_replay_wal_sequence_number_tracking() {
		// Create a temporary directory for WAL files
		let temp_dir = TempDir::new().unwrap();
		let wal_dir = temp_dir.path();

		// Create WAL directory
		fs::create_dir_all(wal_dir).unwrap();

		// No need to create memtable - replay_wal creates its own

		// Test case: Multiple batches across multiple WAL segments
		// This verifies that ALL segments are replayed, not just the latest

		// Batch 1: Starting at 100, with 3 entries (100, 101, 102)
		let mut batch1 = Batch::new(100);
		batch1.set(b"key1".to_vec(), b"value1".to_vec(), 0).unwrap(); // seq_num 100
		batch1.set(b"key2".to_vec(), b"value2".to_vec(), 0).unwrap(); // seq_num 101
		batch1.set(b"key3".to_vec(), b"value3".to_vec(), 0).unwrap(); // seq_num 102
																	  // Highest sequence number
																	  // should be 102

		// Batch 2: Starting at 200, with 4 entries (200, 201, 202, 203)
		let mut batch2 = Batch::new(200);
		batch2.set(b"key4".to_vec(), b"value4".to_vec(), 0).unwrap(); // seq_num 200
		batch2.set(b"key5".to_vec(), b"value5".to_vec(), 0).unwrap(); // seq_num 201
		batch2.delete(b"key6".to_vec(), 0).unwrap(); // seq_num 202
		batch2.set(b"key7".to_vec(), b"value7".to_vec(), 0).unwrap(); // seq_num 203
																	  // Highest sequence number
																	  // should be 203

		// Create WAL and rotate to create 2 segments
		let opts = Options::default();
		let mut wal = Wal::open(wal_dir, opts).unwrap();

		wal.append(&batch1.encode().unwrap()).unwrap();
		wal.rotate().unwrap(); // Rotate to segment 1

		wal.append(&batch2.encode().unwrap()).unwrap();
		wal.close().unwrap();

		// Replay the WAL - should replay BOTH segments
		let arena_size = 1024 * 1024; // 1MB for tests
		let (max_seq_num_opt, memtables) = replay_wal(wal_dir, 0, arena_size).unwrap();

		// Verify both segments are replayed: max_seq_num should be 203 (highest from
		// batch2)
		assert_eq!(
			max_seq_num_opt,
			Some(203),
			"WAL recovery should track highest sequence number (203) across all segments"
		);

		// Verify we created one memtable per segment
		assert_eq!(memtables.len(), 2, "Should create one memtable per WAL segment");

		// Verify the memtables contain entries from BOTH segments
		let mut entry_count = 0;
		for (memtable, _, _) in memtables {
			let mut iter = memtable.iter();
			while iter.valid() {
				entry_count += 1;
				iter.next().unwrap();
			}
		}
		assert_eq!(
			entry_count, 7,
			"Memtables should contain all 7 entries from both WAL segments (6 sets + 1 delete)"
		);
	}

	#[test]
	fn test_replay_wal_empty_directory() {
		let temp_dir = TempDir::new().unwrap();
		let wal_dir = temp_dir.path();
		let arena_size = 1024 * 1024; // 1MB for tests
		let (max_seq_num_opt, memtables) = replay_wal(wal_dir, 0, arena_size).unwrap();

		assert_eq!(max_seq_num_opt, None, "Empty WAL directory should return None");
		assert_eq!(memtables.len(), 0, "Empty WAL directory should return no memtables");
	}

	#[test]
	fn test_replay_wal_single_entry_batches() {
		let temp_dir = TempDir::new().unwrap();
		let wal_dir = temp_dir.path();
		fs::create_dir_all(wal_dir).unwrap();

		// Test with multiple single-entry batches across 3 WAL segments
		// This tests that ALL segments are replayed, not just the latest
		let mut batch1 = Batch::new(500);
		batch1.set(b"key1".to_vec(), b"value1".to_vec(), 0).unwrap(); // seq_num 500

		let mut batch2 = Batch::new(600);
		batch2.set(b"key2".to_vec(), b"value2".to_vec(), 0).unwrap(); // seq_num 600

		let mut batch3 = Batch::new(700);
		batch3.set(b"key3".to_vec(), b"value3".to_vec(), 0).unwrap(); // seq_num 700

		// Create WAL for all batches (use rotation to create three segments)
		let opts = Options::default();
		let mut wal = Wal::open(wal_dir, opts).unwrap();

		wal.append(&batch1.encode().unwrap()).unwrap();
		wal.rotate().unwrap(); // Rotate to WAL 1

		wal.append(&batch2.encode().unwrap()).unwrap();
		wal.rotate().unwrap(); // Rotate to WAL 2

		wal.append(&batch3.encode().unwrap()).unwrap();
		wal.close().unwrap();

		let arena_size = 1024 * 1024; // 1MB for tests
		let (max_seq_num_opt, memtables) = replay_wal(wal_dir, 0, arena_size).unwrap();

		// All three segments should be replayed, max should be 700
		assert_eq!(
			max_seq_num_opt,
			Some(700),
			"Should replay all 3 segments and return highest sequence number (700)"
		);

		// Verify we created one memtable per segment
		assert_eq!(memtables.len(), 3, "Should create one memtable per WAL segment");

		// Verify all 3 entries are in the memtables (from all 3 segments)
		let mut entry_count = 0;
		for (memtable, _, _) in memtables {
			let mut iter = memtable.iter();
			while iter.valid() {
				entry_count += 1;
				iter.next().unwrap();
			}
		}
		assert_eq!(
			entry_count, 3,
			"Memtables should contain all 3 entries from all 3 WAL segments"
		);
	}

	#[test]
	fn test_replay_wal_multiple_batches() {
		let temp_dir = TempDir::new().unwrap();
		let wal_dir = temp_dir.path();
		fs::create_dir_all(wal_dir).unwrap();

		// Test case: Multiple batches across 2 WAL segments
		// This ensures ALL segments are replayed and max tracking works correctly
		let mut batch1 = Batch::new(200); // Starting sequence number 200
		batch1.set(b"key1".to_vec(), b"value1".to_vec(), 0).unwrap(); // seq_num 200
		batch1.set(b"key2".to_vec(), b"value2".to_vec(), 0).unwrap(); // seq_num 201
																	  // Highest sequence number
																	  // should be 201

		let mut batch2 = Batch::new(300); // Starting sequence number 300
		batch2.set(b"key3".to_vec(), b"value3".to_vec(), 0).unwrap(); // seq_num 300
		batch2.set(b"key4".to_vec(), b"value4".to_vec(), 0).unwrap(); // seq_num 301
																	  // Highest sequence number
																	  // should be 301

		// Create WAL and rotate to create 2 segments
		let opts = Options::default();
		let mut wal = Wal::open(wal_dir, opts).unwrap();

		wal.append(&batch1.encode().unwrap()).unwrap();
		wal.rotate().unwrap(); // Rotate to segment 1

		wal.append(&batch2.encode().unwrap()).unwrap();
		wal.close().unwrap();

		// Replay WAL
		let arena_size = 1024 * 1024; // 1MB for tests
		let (max_seq_num_opt, memtables) = replay_wal(wal_dir, 0, arena_size).unwrap();

		// Both segments should be replayed, max should be 301
		assert_eq!(
			max_seq_num_opt,
			Some(301),
			"WAL recovery should track highest sequence number (301) across all segments"
		);

		// Verify we created one memtable per segment
		assert_eq!(memtables.len(), 2, "Should create one memtable per WAL segment");

		// Verify all 4 entries from both segments are in the memtables
		let mut entry_count = 0;
		for (memtable, _, _) in memtables {
			let mut iter = memtable.iter();
			while iter.valid() {
				entry_count += 1;
				iter.next().unwrap();
			}
		}

		assert_eq!(entry_count, 4, "Memtables should contain all 4 entries from both WAL segments");
	}

	#[test]
	fn test_repair_corrupted_wal_segment_nonexistent() {
		let temp_dir = TempDir::new().unwrap();
		let wal_dir = temp_dir.path();
		fs::create_dir_all(wal_dir).unwrap();

		// Test repair of non-existent segment
		let result = repair_corrupted_wal_segment(wal_dir, 999, 0);
		assert!(result.is_err(), "Should fail when segment doesn't exist");
	}

	#[test]
	fn test_post_corruption_replay() {
		let temp_dir = TempDir::new().unwrap();
		let wal_dir = temp_dir.path();
		fs::create_dir_all(wal_dir).unwrap();

		// Create a valid WAL first
		let opts = Options::default();
		let mut wal = Wal::open(wal_dir, opts).unwrap();

		// Add some valid data
		let mut batch1 = Batch::new(100);
		batch1.set(b"key1".to_vec(), b"value1".to_vec(), 0).unwrap();
		batch1.set(b"key2".to_vec(), b"value2".to_vec(), 0).unwrap();

		wal.append(&batch1.encode().unwrap()).unwrap();
		wal.close().unwrap();

		// Now manually corrupt the segment to reproduce the exact error
		let segment_path = wal_dir.join("00000000000000000000.wal");
		let mut file =
			std::fs::OpenOptions::new().read(true).write(true).open(&segment_path).unwrap();

		// Corrupt the first record (at offset 0, no file header)
		file.seek(std::io::SeekFrom::Start(0)).unwrap();

		// Write a Middle record where a First/Full record should be
		let record_type = 3u8;
		let length = 10u16; // Length of data
		let data = vec![0xFF; 10]; // Some data
		let crc = crate::wal::calculate_crc32(&[record_type], &data);

		file.write_all(&[record_type]).unwrap(); // Record type: Middle (WRONG!)
		file.write_all(&length.to_be_bytes()).unwrap(); // Length
		file.write_all(&crc.to_be_bytes()).unwrap(); // CRC
		file.write_all(&data).unwrap(); // Data
		drop(file);

		// Test using Core::replay_wal_with_repair (the actual production flow)
		let (max_seq_num, memtable_opt, _report) = crate::lsm::Core::replay_wal_with_repair(
			wal_dir,
			0,
			"Test repair",
			WalRecoveryMode::TolerateCorruptedWithRepair,
			1024,
			|_memtable, _wal_number, _continues| {
				// Flush callback - not needed for this test
				Ok(())
			},
		)
		.unwrap();

		// Verify the repair worked correctly
		// Since the first record is corrupted, we should recover None (no valid data)
		assert_eq!(max_seq_num, None, "Should have recovered None when first record is corrupted");

		// Verify that no memtable was returned (since first record was corrupted)
		assert!(memtable_opt.is_none(), "Should have no memtable when first record is corrupted");
	}

	#[test]
	fn test_repair_with_three_batches_corrupt_third() {
		let temp_dir = TempDir::new().unwrap();
		let wal_dir = temp_dir.path();
		fs::create_dir_all(wal_dir).unwrap();

		// Create a valid WAL with three batches
		let opts = Options::default();
		let mut wal = Wal::open(wal_dir, opts).unwrap();

		// Create three batches with different sequence numbers
		let mut batch1 = Batch::new(100);
		batch1.set(b"key1".to_vec(), b"value1".to_vec(), 0).unwrap();
		batch1.set(b"key2".to_vec(), b"value2".to_vec(), 0).unwrap();

		let mut batch2 = Batch::new(200);
		batch2.set(b"key3".to_vec(), b"value3".to_vec(), 0).unwrap();
		batch2.set(b"key4".to_vec(), b"value4".to_vec(), 0).unwrap();

		let mut batch3 = Batch::new(300);
		batch3.set(b"key5".to_vec(), b"value5".to_vec(), 0).unwrap();
		batch3.set(b"key6".to_vec(), b"value6".to_vec(), 0).unwrap();

		// Encode all batches
		let encoded1 = batch1.encode().unwrap();
		let encoded2 = batch2.encode().unwrap();
		let encoded3 = batch3.encode().unwrap();

		// Append all batches
		wal.append(&encoded1).unwrap();
		wal.append(&encoded2).unwrap();
		wal.append(&encoded3).unwrap();
		wal.close().unwrap();

		// Now manually corrupt the segment by corrupting the third batch
		let segment_path = wal_dir.join("00000000000000000000.wal");
		let mut file =
			std::fs::OpenOptions::new().read(true).write(true).open(&segment_path).unwrap();

		// Calculate the offset for the third batch (no file header)
		file.seek(std::io::SeekFrom::Start(0)).unwrap();

		// Each batch is written as a WAL record with a 7-byte header
		let batch1_size = encoded1.len() + 7; // encoded data + WAL record header
		let batch2_size = encoded2.len() + 7; // encoded data + WAL record header
		let third_batch_offset = batch1_size as u64 + batch2_size as u64;

		// Corrupt the third batch by changing its record type to Middle
		file.seek(std::io::SeekFrom::Start(third_batch_offset)).unwrap();
		let record_type = 3u8;
		let length = 10u16;
		let data = vec![0xFF; 10];
		let crc = crate::wal::calculate_crc32(&[record_type], &data);

		file.write_all(&[record_type]).unwrap();
		file.write_all(&length.to_be_bytes()).unwrap(); // Length
		file.write_all(&crc.to_be_bytes()).unwrap(); // CRC
		file.write_all(&data).unwrap(); // Data
		drop(file);

		let (max_seq_num, memtable_opt, _report) = crate::lsm::Core::replay_wal_with_repair(
			wal_dir,
			0,
			"Test repair",
			WalRecoveryMode::TolerateCorruptedWithRepair,
			64 * 1024,
			|_memtable, _wal_number, _continues| {
				// Flush callback - not needed for this test
				Ok(())
			},
		)
		.unwrap();

		// Verify the repair worked correctly
		// Since the third batch is corrupted, we should recover data from the first two
		// batches The max sequence number should be from batch 2 (201), not batch 3
		// (301)
		assert_eq!(
			max_seq_num,
			Some(201),
			"Should have recovered sequence numbers from first two batches only"
		);

		// Verify that we got a memtable with entries from the first two batches
		if let Some(memtable) = memtable_opt {
			let mut entry_count = 0;
			let mut iter = memtable.iter();
			while iter.valid() {
				entry_count += 1;
				iter.next().unwrap();
			}

			assert_eq!(entry_count, 4, "Should have recovered 4 entries from first two batches");
		} else {
			panic!("Should have recovered a memtable");
		}
	}

	#[test]
	fn test_recovery_mode_tolerate_tail_corruption() {
		use crate::batch::Batch;

		let temp_dir = TempDir::new().unwrap();
		let wal_dir = temp_dir.path();
		fs::create_dir_all(wal_dir).unwrap();

		// Write valid batches first
		let opts = Options::default();
		let mut wal = Wal::open(wal_dir, opts).unwrap();

		let mut batch1 = Batch::new(100);
		batch1.set(b"key1".to_vec(), b"value1".to_vec(), 0).unwrap();
		wal.append(&batch1.encode().unwrap()).unwrap();

		let mut batch2 = Batch::new(200);
		batch2.set(b"key2".to_vec(), b"value2".to_vec(), 0).unwrap();
		wal.append(&batch2.encode().unwrap()).unwrap();

		wal.close().unwrap();

		// Manually corrupt the end of the file
		let segment_path = wal_dir.join("00000000000000000000.wal");
		let mut file = fs::OpenOptions::new().append(true).open(&segment_path).unwrap();
		file.write_all(b"CORRUPTED_DATA_AT_END").unwrap();

		// Replay with TolerateCorruptedTailRecords (default)
		let arena_size = 1024 * 1024; // 1MB for tests
		let result = replay_wal(wal_dir, 0, arena_size);

		// Should report corruption as an error
		match result {
			Err(Error::WalCorruption {
				segment_id,
				..
			}) => {
				assert_eq!(segment_id, 0, "Should detect corruption in segment 0");
			}
			_ => panic!("Expected WalCorruption error"),
		}
	}

	#[test]
	fn test_recovery_mode_skip_corrupted() {
		// This test would require injecting corruption in the middle of records
		// For now, verify the mode parameter works
		let temp_dir = TempDir::new().unwrap();
		let wal_dir = temp_dir.path();
		fs::create_dir_all(wal_dir).unwrap();

		let opts = Options::default();
		let mut wal = Wal::open(wal_dir, opts).unwrap();

		let mut batch = Batch::new(100);
		batch.set(b"key".to_vec(), b"value".to_vec(), 0).unwrap();
		wal.append(&batch.encode().unwrap()).unwrap();
		wal.close().unwrap();

		let arena_size = 1024 * 1024; // 1MB for tests
		let result = replay_wal(wal_dir, 0, arena_size);

		assert!(result.is_ok());
	}

	#[test]
	fn test_default_reporter_usage() {
		use crate::batch::Batch;

		let temp_dir = TempDir::new().unwrap();
		let wal_dir = temp_dir.path();
		fs::create_dir_all(wal_dir).unwrap();

		// Write a valid batch
		let opts = Options::default();
		let mut wal = Wal::open(wal_dir, opts).unwrap();

		let mut batch = Batch::new(100);
		batch.set(b"key".to_vec(), b"value".to_vec(), 0).unwrap();
		wal.append(&batch.encode().unwrap()).unwrap();
		wal.close().unwrap();

		// Replay - DefaultReporter is created internally
		let arena_size = 1024 * 1024; // 1MB for tests
		let (seq_num_opt, memtables) = replay_wal(wal_dir, 0, arena_size).unwrap();

		assert_eq!(seq_num_opt, Some(100));
		assert_eq!(memtables.len(), 1, "Should create one memtable for single segment");
		// Reporter is used internally for logging
	}

	#[test]
	fn test_multi_segment_recovery_after_crash() {
		use crate::batch::Batch;

		let temp_dir = TempDir::new().unwrap();
		let wal_dir = temp_dir.path();
		fs::create_dir_all(wal_dir).unwrap();

		// Simulate: rotate WAL, crash before flush
		// This is the critical bug scenario that was causing data loss

		// Create first batch in WAL segment 0
		let mut batch1 = Batch::new(100);
		batch1.set(b"key1".to_vec(), b"value1".to_vec(), 0).unwrap();
		batch1.set(b"key2".to_vec(), b"value2".to_vec(), 0).unwrap();

		let opts = Options::default();
		let mut wal = Wal::open(wal_dir, opts).unwrap();
		wal.append(&batch1.encode().unwrap()).unwrap();

		// Rotate to WAL segment 1 (simulating memtable rotation)
		wal.rotate().unwrap();

		// Create second batch in WAL segment 1
		let mut batch2 = Batch::new(200);
		batch2.set(b"key3".to_vec(), b"value3".to_vec(), 0).unwrap();
		batch2.set(b"key4".to_vec(), b"value4".to_vec(), 0).unwrap();

		wal.append(&batch2.encode().unwrap()).unwrap();

		// Close without flushing memtable (simulating crash)
		wal.close().unwrap();

		// Now attempt recovery - both WAL segments should be replayed
		let arena_size = 1024 * 1024; // 1MB for tests
		let (max_seq_num_opt, memtables) = replay_wal(wal_dir, 0, arena_size).unwrap();

		// Verify both segments were replayed
		assert_eq!(
			max_seq_num_opt,
			Some(201),
			"Should replay both WAL segments and return max seq from segment 1"
		);

		// Verify we created one memtable per segment
		assert_eq!(memtables.len(), 2, "Should create one memtable per WAL segment");

		// Verify all 4 entries from both segments are recovered
		let mut entry_count = 0;
		for (memtable, _, _) in memtables {
			let mut iter = memtable.iter();
			while iter.valid() {
				entry_count += 1;
				iter.next().unwrap();
			}
		}

		assert_eq!(
			entry_count, 4,
			"Should recover all 4 entries from both WAL segments (2 from each)"
		);
	}

	#[test]
	fn test_corruption_stops_at_segment_n() {
		use crate::batch::Batch;

		let temp_dir = TempDir::new().unwrap();
		let wal_dir = temp_dir.path();
		fs::create_dir_all(wal_dir).unwrap();

		// Create 3 segments with valid data
		let opts = Options::default();
		let mut wal = Wal::open(wal_dir, opts).unwrap();

		// Segment 0: valid data
		let mut batch0 = Batch::new(100);
		batch0.set(b"key0".to_vec(), b"value0".to_vec(), 0).unwrap();
		wal.append(&batch0.encode().unwrap()).unwrap();
		wal.rotate().unwrap();

		// Segment 1: will be corrupted
		let mut batch1 = Batch::new(200);
		batch1.set(b"key1".to_vec(), b"value1".to_vec(), 0).unwrap();
		let encoded1 = batch1.encode().unwrap();
		wal.append(&encoded1).unwrap();
		wal.rotate().unwrap();

		// Segment 2: valid data (should NOT be processed due to corruption in segment
		// 1)
		let mut batch2 = Batch::new(300);
		batch2.set(b"key2".to_vec(), b"value2".to_vec(), 0).unwrap();
		wal.append(&batch2.encode().unwrap()).unwrap();
		wal.close().unwrap();

		// Corrupt segment 1
		let segment1_path = wal_dir.join("00000000000000000001.wal");
		let mut file = fs::OpenOptions::new().read(true).write(true).open(&segment1_path).unwrap();

		// Corrupt at the beginning of the segment
		file.seek(std::io::SeekFrom::Start(0)).unwrap();
		let record_type = 3u8; // Middle record (invalid at start)
		let length = 10u16;
		let data = vec![0xFF; 10];
		let crc = crate::wal::calculate_crc32(&[record_type], &data);

		file.write_all(&[record_type]).unwrap();
		file.write_all(&length.to_be_bytes()).unwrap();
		file.write_all(&crc.to_be_bytes()).unwrap();
		file.write_all(&data).unwrap();
		drop(file);

		// Attempt recovery
		let arena_size = 1024 * 1024; // 1MB for tests
		let result = replay_wal(wal_dir, 0, arena_size);

		// Should report corruption in segment 1
		match result {
			Err(Error::WalCorruption {
				segment_id,
				..
			}) => {
				assert_eq!(segment_id, 1, "Corruption should be reported in segment 1");
			}
			_ => panic!("Expected WalCorruption error in segment 1"),
		}

		// On corruption, we should have only segment 0's memtable
		// (replay stops at corruption, so no memtables returned)
		// Actually, replay_wal returns error immediately on corruption, so no memtables
		// This is correct behavior - corruption stops recovery
	}

	#[test]
	fn test_multi_wal_recovery_creates_multiple_memtables() {
		let temp_dir = TempDir::new().unwrap();
		let wal_dir = temp_dir.path();
		fs::create_dir_all(wal_dir).unwrap();

		// Create 3 WAL segments with data
		let opts = Options::default();
		let mut wal = Wal::open(wal_dir, opts).unwrap();

		// Segment 0
		let mut batch0 = Batch::new(100);
		batch0.set(b"key0".to_vec(), b"value0".to_vec(), 0).unwrap();
		wal.append(&batch0.encode().unwrap()).unwrap();
		wal.rotate().unwrap();

		// Segment 1
		let mut batch1 = Batch::new(200);
		batch1.set(b"key1".to_vec(), b"value1".to_vec(), 0).unwrap();
		wal.append(&batch1.encode().unwrap()).unwrap();
		wal.rotate().unwrap();

		// Segment 2
		let mut batch2 = Batch::new(300);
		batch2.set(b"key2".to_vec(), b"value2".to_vec(), 0).unwrap();
		wal.append(&batch2.encode().unwrap()).unwrap();
		wal.close().unwrap();

		// Replay - should create 3 memtables
		let arena_size = 1024 * 1024;
		let (max_seq, memtables) = replay_wal(wal_dir, 0, arena_size).unwrap();

		assert_eq!(max_seq, Some(300), "Max seq should be from last batch");
		assert_eq!(memtables.len(), 3, "Should create one memtable per WAL segment");

		// Verify each memtable has correct WAL number
		assert_eq!(memtables[0].2, 0, "First memtable should have WAL 0");
		assert_eq!(memtables[1].2, 1, "Second memtable should have WAL 1");
		assert_eq!(memtables[2].2, 2, "Third memtable should have WAL 2");

		// Verify each memtable has correct data
		{
			let mut iter = memtables[0].0.iter();
			iter.seek_first().unwrap();
			let mut count = 0;
			while iter.valid() {
				count += 1;
				if !iter.next().unwrap() {
					break;
				}
			}
			assert_eq!(count, 1);
		}
		{
			let mut iter = memtables[1].0.iter();
			iter.seek_first().unwrap();
			let mut count = 0;
			while iter.valid() {
				count += 1;
				if !iter.next().unwrap() {
					break;
				}
			}
			assert_eq!(count, 1);
		}
		{
			let mut iter = memtables[2].0.iter();
			iter.seek_first().unwrap();
			let mut count = 0;
			while iter.valid() {
				count += 1;
				if !iter.next().unwrap() {
					break;
				}
			}
			assert_eq!(count, 1);
		}
	}

	/// Regression test: with >= 2 WAL segments to replay, `replay_wal` delegates to
	/// `parallel_recovery::replay_segments_sync`. Before the fix, that path still had
	/// the old "fail hard when a batch alone exceeds arena_size" logic that
	/// `replay_wal`'s own single-segment loop had already been fixed to handle
	/// gracefully -- so this exact scenario (an oversized batch, in one of several
	/// pending WAL segments, which is the common case after any WAL rotation before a
	/// crash) made the whole database fail to open.
	#[test]
	fn test_multi_segment_recovery_with_oversized_batch_does_not_fail() {
		let temp_dir = TempDir::new().unwrap();
		let wal_dir = temp_dir.path();
		fs::create_dir_all(wal_dir).unwrap();

		let opts = Options::default();
		let mut wal = Wal::open(wal_dir, opts).unwrap();

		// Segment 0: a normal, small batch.
		let mut batch0 = Batch::new(100);
		batch0.set(b"key0".to_vec(), b"value0".to_vec(), 0).unwrap();
		wal.append(&batch0.encode().unwrap()).unwrap();
		wal.rotate().unwrap();

		// Segment 1: a single batch whose own size exceeds `arena_size` -- what a live
		// commit's direct-to-L0 path (`CoreInner::write_batch_direct_to_l0_sst`) would
		// have durably written to the WAL before a crash.
		let arena_size = 4096usize;
		let big_value = vec![0xEFu8; arena_size * 2];
		let mut batch1 = Batch::new(200);
		batch1.set(b"key1".to_vec(), big_value.clone(), 0).unwrap();
		wal.append(&batch1.encode().unwrap()).unwrap();
		wal.close().unwrap();

		let (max_seq_num_opt, memtables) = replay_wal(wal_dir, 0, arena_size).unwrap();

		assert_eq!(max_seq_num_opt, Some(200));
		assert_eq!(
			memtables.len(),
			2,
			"expected one memtable for segment 0 and one oversized memtable for segment 1"
		);

		let (_ikey0, val0) = memtables
			.iter()
			.find_map(|(mt, _, _)| mt.get(b"key0", None))
			.expect("key0 must be recovered");
		assert_eq!(val0, b"value0".to_vec());

		let (_ikey1, val1) = memtables
			.iter()
			.find_map(|(mt, _, _)| mt.get(b"key1", None))
			.expect("key1 must be recovered");
		assert_eq!(val1, big_value);
	}
}

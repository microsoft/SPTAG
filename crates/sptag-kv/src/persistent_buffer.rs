use sptag_common::{KeyValueIO, SizeType, SptagResult};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;
use std::time::Duration;

const DEFAULT_WAL_TIMEOUT: Duration = Duration::from_secs(60);

/// Write-ahead log (WAL) assignment buffer matching `SPTAG::SPANN::PersistentBuffer`.
///
/// Assigns monotonically increasing `SizeType` IDs to each mutation assignment,
/// persists them into a `KeyValueIO` backend, replays them in order via
/// `start_to_scan` / `next_to_scan`, and truncates processed records via `clear_previous_record`.
pub struct PersistentBuffer {
    db: Arc<dyn KeyValueIO>,
    size: AtomicI64,
}

impl PersistentBuffer {
    pub fn new(db: Arc<dyn KeyValueIO>) -> Self {
        Self {
            db,
            size: AtomicI64::new(0),
        }
    }

    pub fn db(&self) -> &Arc<dyn KeyValueIO> {
        &self.db
    }

    #[inline]
    pub fn size(&self) -> SizeType {
        self.size.load(Ordering::Acquire) as SizeType
    }

    #[inline]
    pub fn get_new_assignment_id(&self) -> SizeType {
        self.size.fetch_add(1, Ordering::SeqCst) as SizeType
    }

    /// Allocates a new monotonically increasing assignment ID and persists `assignment` to WAL.
    pub fn put_assignment(&self, assignment: &[u8]) -> SptagResult<SizeType> {
        let assignment_id = self.get_new_assignment_id();
        self.db.put(assignment_id, assignment, DEFAULT_WAL_TIMEOUT)?;
        Ok(assignment_id)
    }

    /// Begins ordered replay from the beginning of the WAL, updating the internal assignment ID
    /// high-water mark to `key + 1` just like `PersistentBuffer::StartToScan`.
    pub fn start_to_scan(&self) -> SptagResult<Option<Vec<u8>>> {
        match self.db.start_to_scan()? {
            Some((key, assignment)) => {
                self.size.store((key as i64) + 1, Ordering::SeqCst);
                Ok(Some(assignment))
            }
            None => Ok(None),
        }
    }

    /// Advances ordered WAL replay to the next record, updating the internal assignment ID
    /// high-water mark to `key + 1` just like `PersistentBuffer::NextToScan`.
    pub fn next_to_scan(&self) -> SptagResult<Option<Vec<u8>>> {
        match self.db.next_to_scan()? {
            Some((key, assignment)) => {
                self.size.store((key as i64) + 1, Ordering::SeqCst);
                Ok(Some(assignment))
            }
            None => Ok(None),
        }
    }

    /// Deletes all previously recorded WAL entries `[0, size)` and resets the ID counter to `0`.
    pub fn clear_previous_record(&self) -> SptagResult<()> {
        let prev_size = self.size.swap(0, Ordering::SeqCst) as SizeType;
        if prev_size > 0 {
            self.db.delete_range(0, prev_size)?;
        }
        Ok(())
    }

    /// Shuts down the underlying `KeyValueIO` WAL store (`StopPB`).
    pub fn stop_pb(&self) -> i32 {
        self.db.shut_down();
        0
    }
}

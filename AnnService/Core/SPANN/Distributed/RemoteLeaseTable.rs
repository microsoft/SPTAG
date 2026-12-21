//! Owner-side per-bucket lease table with durable 32-bit incarnation prefix
//! (`StartIncarnation`) and `while_granted` pin guard closing check-then-use races.

use crate::Core::{ErrorCode, KeyValueIO, SizeType, SptagResult};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicI32, Ordering};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Default)]
struct BucketLease {
    expiry: Option<Instant>,
    token: u64,
    pins: u32,
}

struct TableInner {
    leases: Vec<BucketLease>,
    next_token: u64,
    limit: u64,
}

pub struct RemoteLeaseTable {
    count: usize,
    ttl_ms: AtomicI32,
    inner: Mutex<TableInner>,
}

impl RemoteLeaseTable {
    pub fn new(bucket_count: usize, ttl_ms: i32) -> Self {
        let count = bucket_count + 1;
        Self {
            count,
            ttl_ms: AtomicI32::new(ttl_ms.max(1)),
            inner: Mutex::new(TableInner {
                leases: vec![BucketLease::default(); count],
                next_token: 0,
                limit: u32::MAX as u64,
            }),
        }
    }

    pub fn set_ttl_ms(&self, ttl_ms: i32) {
        if ttl_ms > 0 {
            self.ttl_ms.store(ttl_ms, Ordering::Relaxed);
        }
    }

    pub fn ttl_ms(&self) -> i32 {
        self.ttl_ms.load(Ordering::Relaxed)
    }

    pub fn next_operation_id(&self) -> u64 {
        let mut g = self.inner.lock();
        if g.next_token == g.limit {
            0
        } else {
            g.next_token += 1;
            g.next_token
        }
    }

    /// Reserves a durable 32-bit incarnation epoch via shared-store CAS (`lease/epoch/<layer>/<node>`)
    /// so fencing tokens `(epoch << 32) | seq` are strictly monotonic across owner restarts.
    pub fn start_incarnation(&self, db: &dyn KeyValueIO, layer: i32, node: i32) -> bool {
        let mut g = self.inner.lock();
        if g.leases.iter().any(|l| l.pins > 0) {
            return false;
        }
        g.limit = 0;
        g.next_token = 0;
        for l in &mut g.leases {
            *l = BucketLease::default();
        }

        let key = format!("lease/epoch/{layer}/{node}");
        let timeout = Duration::from_secs(2);
        let (mut missing, mut prev) = match db.get_str(&key, timeout) {
            Ok(None) => (true, Vec::new()),
            Ok(Some(v)) => (false, v),
            Err(_) => return false,
        };

        for _ in 0..32 {
            let mut epoch: u32 = 0;
            if !missing {
                if prev.len() != 4 {
                    return false;
                }
                epoch = u32::from_le_bytes([prev[0], prev[1], prev[2], prev[3]]);
            }
            epoch = match epoch.checked_add(1) {
                Some(e) if e > 0 => e,
                _ => return false,
            };
            let next_bytes = epoch.to_le_bytes();
            let Ok(cas) = db.compare_and_swap(&key, &next_bytes, missing, &prev, timeout) else {
                return false;
            };
            if cas.swapped {
                g.next_token = (epoch as u64) << 32;
                g.limit = g.next_token | (u32::MAX as u64);
                return true;
            }
            missing = cas.actual_not_exist;
            prev = cas.actual_value;
        }
        false
    }

    pub fn try_acquire(&self, bucket: usize) -> u64 {
        if bucket >= self.count {
            return 0;
        }
        let mut g = self.inner.lock();
        let now = Instant::now();
        let ttl = Duration::from_millis(self.ttl_ms.load(Ordering::Relaxed).max(1) as u64);
        let cur = g.leases[bucket];
        if cur.pins > 0 || cur.expiry.is_some_and(|exp| exp > now) || g.next_token == g.limit {
            return 0;
        }
        g.next_token += 1;
        let token = g.next_token;
        g.leases[bucket] = BucketLease {
            expiry: Some(now + ttl),
            token,
            pins: 0,
        };
        token
    }

    pub fn validate(&self, bucket: usize, token: u64) -> bool {
        if bucket >= self.count || token == 0 {
            return false;
        }
        let g = self.inner.lock();
        let l = &g.leases[bucket];
        l.token == token && l.expiry.is_some_and(|exp| exp > Instant::now())
    }

    /// Pins `bucket`'s lease for the entire execution of `op`, preventing a next
    /// holder from acquiring the bucket while an admitted fenced mutation is in flight.
    pub fn while_granted<F>(&self, bucket: usize, token: u64, op: F) -> SptagResult<()>
    where
        F: FnOnce() -> SptagResult<()>,
    {
        if token == 0 || bucket >= self.count {
            return Err(ErrorCode::Fail);
        }
        {
            let mut g = self.inner.lock();
            let l = &mut g.leases[bucket];
            if l.token != token || !l.expiry.is_some_and(|exp| exp > Instant::now()) {
                return Err(ErrorCode::Fail);
            }
            l.pins += 1;
        }
        struct Unpin<'a> {
            table: &'a RemoteLeaseTable,
            bucket: usize,
        }
        impl Drop for Unpin<'_> {
            fn drop(&mut self) {
                let mut g = self.table.inner.lock();
                g.leases[self.bucket].pins = g.leases[self.bucket].pins.saturating_sub(1);
            }
        }
        let _guard = Unpin {
            table: self,
            bucket,
        };
        op()
    }

    pub fn release(&self, bucket: usize, token: u64) -> bool {
        if bucket >= self.count || token == 0 {
            return false;
        }
        let mut g = self.inner.lock();
        let l = &mut g.leases[bucket];
        if l.pins > 0 || l.token != token || !l.expiry.is_some_and(|exp| exp > Instant::now()) {
            return false;
        }
        *l = BucketLease::default();
        true
    }

    pub fn is_locked(&self, bucket: usize) -> bool {
        if bucket >= self.count {
            return false;
        }
        let g = self.inner.lock();
        let l = &g.leases[bucket];
        l.pins > 0 || l.expiry.is_some_and(|exp| exp > Instant::now())
    }
}

/// Trait implemented by `WorkerNode` to acquire/release remote bucket leases via RAII.
pub trait RemoteLockRouter {
    fn send_remote_lock(&self, node_index: i32, layer: i32, vid: SizeType, lock: bool, token: u64) -> u64;
}

/// RAII lease guard releasing a remote bucket lock on drop.
pub struct RemoteLeaseGuard<'a, R: RemoteLockRouter + ?Sized> {
    router: Option<&'a R>,
    pub node_index: i32,
    pub layer: i32,
    pub vid: SizeType,
    pub token: u64,
}

impl<'a, R: RemoteLockRouter + ?Sized> Default for RemoteLeaseGuard<'a, R> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a, R: RemoteLockRouter + ?Sized> RemoteLeaseGuard<'a, R> {
    pub fn new() -> Self {
        Self {
            router: None,
            node_index: -1,
            layer: 0,
            vid: -1,
            token: 0,
        }
    }

    pub fn acquire(&mut self, router: &'a R, node_index: i32, layer: i32, vid: SizeType) -> bool {
        self.release();
        let tok = router.send_remote_lock(node_index, layer, vid, true, 0);
        if tok == 0 {
            return false;
        }
        self.router = Some(router);
        self.node_index = node_index;
        self.layer = layer;
        self.vid = vid;
        self.token = tok;
        true
    }

    pub fn release(&mut self) {
        if let Some(r) = self.router.take() {
            if self.token != 0 {
                let _ = r.send_remote_lock(self.node_index, self.layer, self.vid, false, self.token);
            }
        }
        self.token = 0;
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.router.is_some() && self.token != 0
    }
}

impl<R: RemoteLockRouter + ?Sized> Drop for RemoteLeaseGuard<'_, R> {
    fn drop(&mut self) {
        self.release();
    }
}

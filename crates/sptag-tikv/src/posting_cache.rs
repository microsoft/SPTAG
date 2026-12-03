//! Sharded LRU cache for multi-chunk posting byte/vector counts (`PostingCountCache`).

use parking_lot::Mutex;
use sptag_common::SizeType;
use std::collections::HashMap;

pub const DEFAULT_POSTING_COUNT_CACHE_CAPACITY: usize = 100_000;
pub const DEFAULT_POSTING_COUNT_CACHE_SHARDS: usize = 16;

#[derive(Debug, Clone, Copy)]
struct LruNode {
    key: SizeType,
    value: i32,
    prev: Option<usize>,
    next: Option<usize>,
}

#[derive(Debug)]
struct ShardData {
    capacity: usize,
    nodes: Vec<LruNode>,
    free_list: Vec<usize>,
    map: HashMap<SizeType, usize>,
    head: Option<usize>, // MRU
    tail: Option<usize>, // LRU
}

impl ShardData {
    fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            nodes: Vec::new(),
            free_list: Vec::new(),
            map: HashMap::new(),
            head: None,
            tail: None,
        }
    }

    #[inline]
    fn unlink(&mut self, idx: usize) {
        let prev = self.nodes[idx].prev;
        let next = self.nodes[idx].next;

        if let Some(p) = prev {
            self.nodes[p].next = next;
        } else {
            self.head = next;
        }

        if let Some(n) = next {
            self.nodes[n].prev = prev;
        } else {
            self.tail = prev;
        }

        self.nodes[idx].prev = None;
        self.nodes[idx].next = None;
    }

    #[inline]
    fn push_front(&mut self, idx: usize) {
        self.nodes[idx].prev = None;
        self.nodes[idx].next = self.head;
        if let Some(old_head) = self.head {
            self.nodes[old_head].prev = Some(idx);
        } else {
            self.tail = Some(idx);
        }
        self.head = Some(idx);
    }

    #[inline]
    fn move_to_front(&mut self, idx: usize) {
        if self.head == Some(idx) {
            return;
        }
        self.unlink(idx);
        self.push_front(idx);
    }

    fn get(&mut self, key: SizeType) -> Option<i32> {
        let idx = *self.map.get(&key)?;
        let val = self.nodes[idx].value;
        self.move_to_front(idx);
        Some(val)
    }

    fn put(&mut self, key: SizeType, value: i32) {
        if let Some(&idx) = self.map.get(&key) {
            self.nodes[idx].value = value;
            self.move_to_front(idx);
            return;
        }

        let slot = if self.map.len() >= self.capacity {
            // Evict LRU tail and reuse its slab slot directly.
            let tail_idx = self.tail.expect("non-empty cache shard must have tail");
            let evicted_key = self.nodes[tail_idx].key;
            self.unlink(tail_idx);
            self.map.remove(&evicted_key);
            self.nodes[tail_idx] = LruNode {
                key,
                value,
                prev: None,
                next: None,
            };
            tail_idx
        } else if let Some(free_idx) = self.free_list.pop() {
            self.nodes[free_idx] = LruNode {
                key,
                value,
                prev: None,
                next: None,
            };
            free_idx
        } else {
            let idx = self.nodes.len();
            self.nodes.push(LruNode {
                key,
                value,
                prev: None,
                next: None,
            });
            idx
        };

        self.push_front(slot);
        self.map.insert(key, slot);
    }

    fn remove(&mut self, key: SizeType) -> bool {
        if let Some(idx) = self.map.remove(&key) {
            self.unlink(idx);
            self.free_list.push(idx);
            true
        } else {
            false
        }
    }

    fn clear(&mut self) {
        self.nodes.clear();
        self.free_list.clear();
        self.map.clear();
        self.head = None;
        self.tail = None;
    }
}

/// Thread-safe sharded LRU cache matching `SPTAG::SPANN::PostingCountCache` in `ExtraTiKVController.h`.
pub struct PostingCountCache {
    shards: Box<[Mutex<ShardData>]>,
    per_shard_capacity: usize,
}

impl Default for PostingCountCache {
    fn default() -> Self {
        Self::new(DEFAULT_POSTING_COUNT_CACHE_CAPACITY)
    }
}

impl PostingCountCache {
    pub fn new(capacity: usize) -> Self {
        Self::with_shards(capacity, DEFAULT_POSTING_COUNT_CACHE_SHARDS)
    }

    pub fn with_shards(capacity: usize, num_shards: usize) -> Self {
        let num_shards = num_shards.max(1);
        let per_shard_capacity = (capacity / num_shards).max(1);
        let mut shards = Vec::with_capacity(num_shards);
        for _ in 0..num_shards {
            shards.push(Mutex::new(ShardData::new(per_shard_capacity)));
        }
        Self {
            shards: shards.into_boxed_slice(),
            per_shard_capacity,
        }
    }

    #[inline]
    fn shard_index(&self, head_id: SizeType) -> usize {
        // Matches C++: static_cast<unsigned>(headID) % m_shards
        (head_id as u32 as usize) % self.shards.len()
    }

    #[inline]
    pub fn num_shards(&self) -> usize {
        self.shards.len()
    }

    #[inline]
    pub fn per_shard_capacity(&self) -> usize {
        self.per_shard_capacity
    }

    /// Returns `Some(count)` on cache hit (promoting `head_id` to MRU), or `None` on miss.
    pub fn get(&self, head_id: SizeType) -> Option<i32> {
        let mut shard = self.shards[self.shard_index(head_id)].lock();
        shard.get(head_id)
    }

    /// Inserts or updates `head_id -> count` as MRU, evicting the shard's LRU entry if full.
    pub fn put(&self, head_id: SizeType, count: i32) {
        let mut shard = self.shards[self.shard_index(head_id)].lock();
        shard.put(head_id, count);
    }

    /// Removes `head_id` from the cache if present.
    pub fn remove(&self, head_id: SizeType) -> bool {
        let mut shard = self.shards[self.shard_index(head_id)].lock();
        shard.remove(head_id)
    }

    pub fn clear(&self) {
        for shard in self.shards.iter() {
            shard.lock().clear();
        }
    }

    pub fn len(&self) -> usize {
        self.shards.iter().map(|s| s.lock().map.len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn test_lru_eviction_and_promotion() {
        let cache = PostingCountCache::with_shards(3, 1);
        assert_eq!(cache.num_shards(), 1);
        assert_eq!(cache.per_shard_capacity(), 3);

        cache.put(10, 100);
        cache.put(20, 200);
        cache.put(30, 300);
        assert_eq!(cache.len(), 3);

        // Promote 10 to MRU; order becomes [10, 30, 20] (20 is LRU).
        assert_eq!(cache.get(10), Some(100));

        // Insert 40 -> evicts 20.
        cache.put(40, 400);
        assert_eq!(cache.get(20), None);
        assert_eq!(cache.get(10), Some(100));
        assert_eq!(cache.get(30), Some(300));
        assert_eq!(cache.get(40), Some(400));

        // Update 30 and remove 10.
        cache.put(30, 350);
        assert_eq!(cache.get(30), Some(350));
        assert!(cache.remove(10));
        assert!(!cache.remove(10));
        assert_eq!(cache.get(10), None);
        assert_eq!(cache.len(), 2);

        // Reuse freed slot cleanly.
        cache.put(50, 500);
        assert_eq!(cache.get(50), Some(500));
        assert_eq!(cache.len(), 3);
    }

    #[test]
    fn test_concurrent_sharded_access() {
        let cache = Arc::new(PostingCountCache::new(1024));
        assert_eq!(cache.num_shards(), 16);

        let mut handles = Vec::new();
        for t in 0..8 {
            let c = cache.clone();
            handles.push(std::thread::spawn(move || {
                for i in 0..200 {
                    let key = (t * 1000 + i) as SizeType;
                    c.put(key, i * 4);
                    if i % 3 == 0 {
                        let _ = c.get(key);
                    }
                    if i % 7 == 0 {
                        c.remove(key);
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert!(cache.len() <= 16 * cache.per_shard_capacity());
    }
}

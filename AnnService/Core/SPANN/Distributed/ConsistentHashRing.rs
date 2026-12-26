//! Consistent hash ring for distributing `headID`s across compute worker nodes.
//!
//! Uses virtual nodes (`vnodes`) with Knuth golden-ratio pre-mixing so small
//! sequential worker node indices (`1..=N`) map evenly across the 32-bit ring,
//! matching the exact FNV-1a hash layout of `ConsistentHashRing.h`.

use crate::Core::SizeType;
use std::collections::BTreeSet;

#[derive(Debug, Clone)]
pub struct ConsistentHashRing {
    vnode_count: i32,
    ring: Vec<(u32, i32)>,
    nodes: BTreeSet<i32>,
}

impl Default for ConsistentHashRing {
    fn default() -> Self {
        Self::new(150)
    }
}

impl ConsistentHashRing {
    pub fn new(vnode_count: i32) -> Self {
        Self {
            vnode_count: vnode_count.max(1),
            ring: Vec::new(),
            nodes: BTreeSet::new(),
        }
    }

    /// Builds a ring for an entire set of node indices in one contiguous allocation and sort,
    /// preserving identical hash-collision overwrite order as sequential `add_node` calls.
    pub fn from_nodes(vnode_count: i32, node_indices: impl IntoIterator<Item = i32>) -> Self {
        let vc = vnode_count.max(1);
        let mut nodes = BTreeSet::new();
        let mut ordered = Vec::new();
        for n in node_indices {
            if nodes.insert(n) {
                ordered.push(n);
            } else {
                ordered.retain(|&x| x != n);
                ordered.push(n);
            }
        }
        if ordered.is_empty() {
            return Self::new(vc);
        }
        let total = ordered.len().saturating_mul(vc as usize);
        let mut tagged: Vec<(u32, usize, i32)> = Vec::with_capacity(total);
        for (seq, &node_idx) in ordered.iter().enumerate() {
            for vi in 0..vc {
                tagged.push((Self::hash_vnode(node_idx, vi), seq, node_idx));
            }
        }
        tagged.sort_unstable_by_key(|&(h, seq, _)| (h, seq));
        let mut ring: Vec<(u32, i32)> = Vec::with_capacity(tagged.len());
        for (h, _, node_idx) in tagged {
            if let Some(last) = ring.last_mut() {
                if last.0 == h {
                    last.1 = node_idx;
                    continue;
                }
            }
            ring.push((h, node_idx));
        }
        Self {
            vnode_count: vc,
            ring,
            nodes,
        }
    }

    pub fn add_node(&mut self, node_index: i32) {
        let vc = self.vnode_count as usize;
        let mut additions: Vec<(u32, usize, i32)> = Vec::with_capacity(vc);
        for i in 0..self.vnode_count {
            additions.push((Self::hash_vnode(node_index, i), i as usize, node_index));
        }
        additions.sort_unstable_by_key(|&(h, seq, _)| (h, seq));
        let mut dedup_add: Vec<(u32, i32)> = Vec::with_capacity(vc);
        for (h, _, n) in additions {
            if let Some(last) = dedup_add.last_mut() {
                if last.0 == h {
                    last.1 = n;
                    continue;
                }
            }
            dedup_add.push((h, n));
        }

        let mut merged = Vec::with_capacity(self.ring.len() + dedup_add.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < self.ring.len() && j < dedup_add.len() {
            let (hk, hv) = self.ring[i];
            let (ak, av) = dedup_add[j];
            if hk < ak {
                merged.push((hk, hv));
                i += 1;
            } else if ak < hk {
                merged.push((ak, av));
                j += 1;
            } else {
                merged.push((ak, av));
                i += 1;
                j += 1;
            }
        }
        if i < self.ring.len() {
            merged.extend_from_slice(&self.ring[i..]);
        }
        if j < dedup_add.len() {
            merged.extend_from_slice(&dedup_add[j..]);
        }
        self.ring = merged;
        self.nodes.insert(node_index);
    }

    pub fn remove_node(&mut self, node_index: i32) {
        if !self.nodes.remove(&node_index) {
            return;
        }
        for i in 0..self.vnode_count {
            let h = Self::hash_vnode(node_index, i);
            if let Ok(pos) = self.ring.binary_search_by_key(&h, |&(k, _)| k) {
                if self.ring[pos].1 == node_index {
                    self.ring.remove(pos);
                }
            }
        }
    }

    /// Returns the owner node index (`1..=N`) for `head_id`, or `-1` if the ring is empty.
    #[inline]
    pub fn get_owner(&self, head_id: SizeType) -> i32 {
        if self.ring.is_empty() {
            return -1;
        }
        let h = Self::hash_key(head_id);
        let idx = self.ring.partition_point(|&(k, _)| k < h);
        if idx < self.ring.len() {
            self.ring[idx].1
        } else {
            self.ring[0].1
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ring.is_empty()
    }

    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn has_node(&self, node_index: i32) -> bool {
        self.nodes.contains(&node_index)
    }

    #[inline]
    pub fn nodes(&self) -> &BTreeSet<i32> {
        &self.nodes
    }

    #[inline]
    pub fn vnode_count(&self) -> i32 {
        self.vnode_count
    }

    #[inline]
    fn hash_key(head_id: SizeType) -> u32 {
        let mut hash: u32 = 2_166_136_261;
        let val = head_id as u32;
        for i in 0..4 {
            hash ^= (val >> (i * 8)) & 0xFF;
            hash = hash.wrapping_mul(16_777_619);
        }
        hash
    }

    #[inline]
    fn hash_vnode(node_index: i32, vnode_idx: i32) -> u32 {
        let salted_vnode = (vnode_idx as u32) ^ ((node_index as u32).wrapping_mul(2_654_435_761));
        let mut hash: u32 = 2_166_136_261;
        for v in [salted_vnode, node_index as u32] {
            for i in 0..4 {
                hash ^= (v >> (i * 8)) & 0xFF;
                hash = hash.wrapping_mul(16_777_619);
            }
        }
        hash
    }
}

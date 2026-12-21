//! Consistent hash ring for distributing `headID`s across compute worker nodes.
//!
//! Uses virtual nodes (`vnodes`) with Knuth golden-ratio pre-mixing so small
//! sequential worker node indices (`1..=N`) map evenly across the 32-bit ring,
//! matching the exact FNV-1a hash layout of `ConsistentHashRing.h`.

use crate::Core::SizeType;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone)]
pub struct ConsistentHashRing {
    vnode_count: i32,
    ring: BTreeMap<u32, i32>,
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
            ring: BTreeMap::new(),
            nodes: BTreeSet::new(),
        }
    }

    pub fn add_node(&mut self, node_index: i32) {
        for i in 0..self.vnode_count {
            let h = Self::hash_vnode(node_index, i);
            self.ring.insert(h, node_index);
        }
        self.nodes.insert(node_index);
    }

    pub fn remove_node(&mut self, node_index: i32) {
        for i in 0..self.vnode_count {
            let h = Self::hash_vnode(node_index, i);
            if self.ring.get(&h) == Some(&node_index) {
                self.ring.remove(&h);
            }
        }
        self.nodes.remove(&node_index);
    }

    /// Returns the owner node index (`1..=N`) for `head_id`, or `-1` if the ring is empty.
    #[inline]
    pub fn get_owner(&self, head_id: SizeType) -> i32 {
        if self.ring.is_empty() {
            return -1;
        }
        let h = Self::hash_key(head_id);
        if let Some((&_, &node)) = self.ring.range(h..).next() {
            node
        } else {
            *self.ring.values().next().expect("non-empty ring")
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

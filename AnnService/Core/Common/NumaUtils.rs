//! Zero-dependency Linux NUMA topology discovery, `mbind` memory policy placement,
//! and socket-local worker affinity for multi-socket servers (`213M`–`2B` scale).
//!
//! Uses Linux `/sys/devices/system/node` and `libc` syscalls (`SYS_mbind`, `sched_getcpu`,
//! `sched_setaffinity`) directly so binaries require no external `libnuma.so` at runtime,
//! while degrading cleanly to a single-node no-op on Windows, macOS, and single-socket hosts.

use std::sync::OnceLock;

/// Detected NUMA node descriptor (`node_id` in `/sys/devices/system/node/node<id>` and its logical CPUs).
#[derive(Debug, Clone)]
pub struct NumaNodeInfo {
    pub node_id: usize,
    pub cpus: Vec<usize>,
}

/// Cached host NUMA topology with `O(1)` vDSO `sched_getcpu()` -> `node_index` lookup.
#[derive(Debug, Clone)]
pub struct NumaTopology {
    nodes: Vec<NumaNodeInfo>,
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    cpu_to_node_idx: Vec<u16>,
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    interleave_mask_lo: u64,
}

static TOPOLOGY: OnceLock<NumaTopology> = OnceLock::new();

impl NumaTopology {
    /// Returns the cached host NUMA topology.
    #[inline]
    pub fn get() -> &'static Self {
        TOPOLOGY.get_or_init(Self::detect)
    }

    /// Number of online memory-bearing NUMA nodes (`>= 1`).
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `true` when the host has 2 or more online NUMA nodes.
    #[inline]
    pub fn is_multi_node(&self) -> bool {
        self.nodes.len() >= 2
    }

    #[inline]
    pub fn nodes(&self) -> &[NumaNodeInfo] {
        &self.nodes
    }

    /// Maps `0..num_nodes()` index to OS NUMA `node_id`.
    #[inline]
    pub fn node_id_at(&self, node_idx: usize) -> usize {
        self.nodes
            .get(node_idx)
            .map(|n| n.node_id)
            .unwrap_or(0)
    }

    /// Fast (`~3 ns` vDSO on Linux) lookup of the current thread's `0..num_nodes()` index.
    #[inline]
    pub fn current_node_idx(&self) -> usize {
        #[cfg(target_os = "linux")]
        {
            if self.nodes.len() <= 1 {
                return 0;
            }
            let cpu = unsafe { libc::sched_getcpu() };
            if cpu >= 0 {
                if let Some(&idx) = self.cpu_to_node_idx.get(cpu as usize) {
                    return (idx as usize).min(self.nodes.len() - 1);
                }
            }
            0
        }
        #[cfg(not(target_os = "linux"))]
        {
            0
        }
    }

    /// Pins the calling thread to all logical CPUs belonging to `node_idx` (allowing the OS scheduler
    /// to migrate freely across cores within that socket while preventing cross-socket migration).
    pub fn pin_current_thread_to_node(&self, node_idx: usize) -> bool {
        #[cfg(target_os = "linux")]
        {
            let Some(info) = self.nodes.get(node_idx) else {
                return false;
            };
            if info.cpus.is_empty() {
                return false;
            }
            unsafe {
                let mut set: libc::cpu_set_t = std::mem::zeroed();
                let max_cpus = std::mem::size_of::<libc::cpu_set_t>() * 8;
                let mut any = false;
                for &cpu in &info.cpus {
                    if cpu < max_cpus {
                        libc::CPU_SET(cpu, &mut set);
                        any = true;
                    }
                }
                if !any {
                    return false;
                }
                libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = node_idx;
            false
        }
    }

    fn detect() -> Self {
        #[cfg(target_os = "linux")]
        {
            if let Some(topo) = Self::detect_linux_sysfs() {
                return topo;
            }
        }
        Self {
            nodes: vec![NumaNodeInfo {
                node_id: 0,
                cpus: Vec::new(),
            }],
            cpu_to_node_idx: Vec::new(),
            interleave_mask_lo: 1,
        }
    }

    #[cfg(target_os = "linux")]
    fn detect_linux_sysfs() -> Option<Self> {
        let online_str = std::fs::read_to_string("/sys/devices/system/node/has_memory")
            .or_else(|_| std::fs::read_to_string("/sys/devices/system/node/online"))
            .ok()?;
        let node_ids = parse_range_list(&online_str);
        if node_ids.is_empty() {
            return None;
        }
        let mut nodes = Vec::with_capacity(node_ids.len());
        let mut max_cpu = 0usize;
        let mut mask = 0u64;
        for &nid in &node_ids {
            if nid >= 64 {
                continue;
            }
            let cpulist_path = format!("/sys/devices/system/node/node{nid}/cpulist");
            let cpus = std::fs::read_to_string(&cpulist_path)
                .map(|s| parse_range_list(&s))
                .unwrap_or_default();
            if cpus.is_empty() {
                continue;
            }
            if let Some(&m) = cpus.iter().max() {
                max_cpu = max_cpu.max(m);
            }
            mask |= 1u64 << nid;
            nodes.push(NumaNodeInfo { node_id: nid, cpus });
        }
        if nodes.is_empty() {
            return None;
        }
        let mut cpu_to_node_idx = vec![0u16; max_cpu + 1];
        for (idx, n) in nodes.iter().enumerate() {
            for &c in &n.cpus {
                if c < cpu_to_node_idx.len() {
                    cpu_to_node_idx[c] = idx as u16;
                }
            }
        }
        Some(Self {
            nodes,
            cpu_to_node_idx,
            interleave_mask_lo: if mask != 0 { mask } else { 1 },
        })
    }
}

#[cfg(any(target_os = "linux", test))]
fn parse_range_list(spec: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in spec.trim().split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((a, b)) = part.split_once('-') {
            if let (Ok(start), Ok(end)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
                if start <= end {
                    out.extend(start..=end);
                }
            }
        } else if let Ok(single) = part.parse::<usize>() {
            out.push(single);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Advises Linux `MPOL_INTERLEAVE` across all online NUMA memory controllers for unfaulted buffers `>= 16 MiB`,
/// preventing single-threaded index loads from concentrating 100% of `HeadIndex` DRAM traffic on Socket 0.
#[inline]
pub fn mbind_bytes_interleave(bytes: &[u8]) {
    #[cfg(target_os = "linux")]
    {
        const MIN_INTERLEAVE_BYTES: usize = 16 * 1024 * 1024;
        const PAGE_SZ: usize = 4096;
        const MPOL_INTERLEAVE: libc::c_int = 3;
        if bytes.len() < MIN_INTERLEAVE_BYTES {
            return;
        }
        let topo = NumaTopology::get();
        if !topo.is_multi_node() {
            return;
        }
        let start = (bytes.as_ptr() as usize + PAGE_SZ - 1) & !(PAGE_SZ - 1);
        let end = (bytes.as_ptr() as usize + bytes.len()) & !(PAGE_SZ - 1);
        if end <= start {
            return;
        }
        let mask: [libc::c_ulong; 2] = [topo.interleave_mask_lo as libc::c_ulong, 0];
        unsafe {
            let _ = libc::syscall(
                libc::SYS_mbind,
                start as *mut libc::c_void,
                (end - start) as libc::c_ulong,
                MPOL_INTERLEAVE,
                mask.as_ptr(),
                65 as libc::c_ulong,
                0 as libc::c_uint,
            );
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = bytes;
    }
}

/// Advises Linux `MPOL_PREFERRED` onto physical NUMA `node_id` before first-touch page faults
/// (places 100% of pages on `node_id`'s local DDR5 channels when free memory exists, with safe fallback).
#[inline]
pub fn mbind_bytes_to_node(bytes: &[u8], node_id: usize) {
    #[cfg(target_os = "linux")]
    {
        const PAGE_SZ: usize = 4096;
        const MPOL_PREFERRED: libc::c_int = 1;
        if node_id >= 64 || bytes.len() < PAGE_SZ {
            return;
        }
        let start = (bytes.as_ptr() as usize + PAGE_SZ - 1) & !(PAGE_SZ - 1);
        let end = (bytes.as_ptr() as usize + bytes.len()) & !(PAGE_SZ - 1);
        if end <= start {
            return;
        }
        let mask: [libc::c_ulong; 2] = [(1u64 << node_id) as libc::c_ulong, 0];
        unsafe {
            let _ = libc::syscall(
                libc::SYS_mbind,
                start as *mut libc::c_void,
                (end - start) as libc::c_ulong,
                MPOL_PREFERRED,
                mask.as_ptr(),
                65 as libc::c_ulong,
                0 as libc::c_uint,
            );
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (bytes, node_id);
    }
}

/// Checks whether creating `extra_replicas` socket-local copies of a `per_replica_bytes` `HeadIndex`
/// fits comfortably within available system RAM (leaving at least `reserve_bytes` free).
pub fn should_replicate_head_across_numa(
    per_replica_bytes: usize,
    extra_replicas: usize,
    reserve_bytes: usize,
) -> bool {
    if extra_replicas == 0 || per_replica_bytes == 0 {
        return false;
    }
    if let Ok(val) = std::env::var("SPTAG_NUMA_HEAD_REPLICAS") {
        let v = val.trim();
        if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") {
            return false;
        }
        if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on") {
            return true;
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
            for line in meminfo.lines() {
                if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    if let Some(kb_str) = rest.split_whitespace().next() {
                        if let Ok(kb) = kb_str.parse::<u64>() {
                            let avail = (kb as usize).saturating_mul(1024);
                            let needed = per_replica_bytes
                                .saturating_mul(extra_replicas)
                                .saturating_add(reserve_bytes);
                            return avail >= needed;
                        }
                    }
                }
            }
        }
        false
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = reserve_bytes;
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_range_list() {
        assert_eq!(
            parse_range_list("0-3,8,10-12\n"),
            vec![0, 1, 2, 3, 8, 10, 11, 12]
        );
        assert_eq!(parse_range_list("0\n"), vec![0]);
        assert!(parse_range_list("").is_empty());
    }

    #[test]
    fn test_topology_basic_invariants() {
        let topo = NumaTopology::get();
        assert!(topo.num_nodes() >= 1);
        assert!(topo.current_node_idx() < topo.num_nodes());
    }
}

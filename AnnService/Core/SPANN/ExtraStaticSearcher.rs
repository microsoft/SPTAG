//! Static SSD posting searcher (`ExtraStaticSearcher<T>`), delta encoding, rearrange, and zstd decompression.
//! Owned by Wave 2 `w2-spann-static`.

use crate::Core::SPANN::options::Options;
use crate::Core::SPANN::stats::SearchStats;
use crate::Core::SPANN::iextra_searcher::{IExtraSearcher, SpannParentOps};
use crate::Core::SPANN::extra_workspace::ExtraWorkSpace;
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use dashmap::DashMap;
use parking_lot::RwLock;
use crate::Core::{
    add_point_to_query_result, BasicResult, BasicVectorSet, DistCalcMethod, ErrorCode, IQuantizer,
    QueryResult, SizeType, SptagResult, VectorElement, VectorIndex, VectorSetReader,
    VectorValueType, MAX_SIZE, PAGE_SIZE, PAGE_SIZE_EX,
};
use crate::Core::Graph::{approximate_rng, prepare_query_quantized_target, sort_selections, Edge};
use crate::Core::SPANN::Compressor;
use crate::Core::Common::compute_sum;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::marker::PhantomData;
use std::ops::{Index, IndexMut};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

const EDGE_DISK_BYTES: usize = std::mem::size_of::<SizeType>() * 2 + std::mem::size_of::<f32>();

fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut buf = buf;
        let mut offset = offset;
        while !buf.is_empty() {
            let n = file.seek_read(buf, offset)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "unexpected EOF in ExtraStaticSearcher positioned read",
                ));
            }
            buf = &mut buf[n..];
            offset += n as u64;
        }
        Ok(())
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)
    }
}

fn write_all_at(file: &File, buf: &[u8], offset: u64) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut buf = buf;
        let mut offset = offset;
        while !buf.is_empty() {
            let n = file.seek_write(buf, offset)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::WriteZero,
                    "write zero bytes in Selection positioned write",
                ));
            }
            buf = &buf[n..];
            offset += n as u64;
        }
        Ok(())
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.write_all_at(buf, offset)
    }
}

#[inline]
fn write_size_type(writer: &mut dyn Write, val: SizeType) -> SptagResult<()> {
    writer.write_all(&val.to_le_bytes())?;
    Ok(())
}

#[inline]
fn read_size_type(reader: &mut dyn Read) -> SptagResult<SizeType> {
    let mut buf = [0u8; std::mem::size_of::<SizeType>()];
    reader.read_exact(&mut buf)?;
    Ok(SizeType::from_le_bytes(buf))
}

#[inline]
fn write_usize_le(writer: &mut dyn Write, val: usize) -> SptagResult<()> {
    writer.write_all(&val.to_le_bytes())?;
    Ok(())
}

#[inline]
fn read_usize_le(reader: &mut dyn Read) -> SptagResult<usize> {
    let mut buf = [0u8; std::mem::size_of::<usize>()];
    reader.read_exact(&mut buf)?;
    Ok(usize::from_le_bytes(buf))
}

#[inline]
fn read_vid_at(data: &[u8], offset: usize) -> SizeType {
    let end = offset + std::mem::size_of::<SizeType>();
    let mut buf = [0u8; std::mem::size_of::<SizeType>()];
    buf.copy_from_slice(&data[offset..end]);
    SizeType::from_le_bytes(buf)
}

/// Multi-batch disk/memory RNG replica assignment buffer matching `SPTAG::SPANN::Selection`.
pub struct Selection {
    pub tmpfile: PathBuf,
    pub totalsize: usize,
    pub start: usize,
    pub end: usize,
    pub selections: Vec<Edge>,
}

impl Selection {
    pub fn new(totalsize: usize, tmpdir: &Path) -> Self {
        let tmpfile = tmpdir.join("selection_tmp");
        let _ = fs::remove_file(&tmpfile);
        Self {
            tmpfile,
            totalsize,
            start: 0,
            end: totalsize,
            selections: vec![Edge::default(); totalsize],
        }
    }

    pub fn save_batch(&mut self) -> SptagResult<()> {
        if let Some(parent) = self.tmpfile.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|_| ErrorCode::FailedOpenFile)?;
            }
        }
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(&self.tmpfile)
            .map_err(|_| ErrorCode::FailedOpenFile)?;

        let count = self.end.saturating_sub(self.start);
        let mut raw = Vec::with_capacity(count * EDGE_DISK_BYTES);
        for edge in &self.selections[..count] {
            raw.extend_from_slice(&edge.node.to_le_bytes());
            raw.extend_from_slice(&edge.distance.to_le_bytes());
            raw.extend_from_slice(&edge.tonode.to_le_bytes());
        }
        let byte_offset = (self.start as u64) * (EDGE_DISK_BYTES as u64);
        write_all_at(&file, &raw, byte_offset).map_err(|_| ErrorCode::DiskIOFail)?;
        self.selections = Vec::new();
        self.start = 0;
        self.end = 0;
        Ok(())
    }

    pub fn load_batch(&mut self, start: usize, end: usize) -> SptagResult<()> {
        let file = File::open(&self.tmpfile).map_err(|_| ErrorCode::FailedOpenFile)?;
        let read_size = end.saturating_sub(start);
        let mut raw = vec![0u8; read_size * EDGE_DISK_BYTES];
        let byte_offset = (start as u64) * (EDGE_DISK_BYTES as u64);
        read_exact_at(&file, &mut raw, byte_offset).map_err(|_| ErrorCode::DiskIOFail)?;

        self.selections.clear();
        self.selections.reserve(read_size);
        let sz_bytes = std::mem::size_of::<SizeType>();
        for chunk in raw.chunks_exact(EDGE_DISK_BYTES) {
            let mut node_b = [0u8; std::mem::size_of::<SizeType>()];
            node_b.copy_from_slice(&chunk[..sz_bytes]);
            let mut dist_b = [0u8; 4];
            dist_b.copy_from_slice(&chunk[sz_bytes..sz_bytes + 4]);
            let mut to_b = [0u8; std::mem::size_of::<SizeType>()];
            to_b.copy_from_slice(&chunk[sz_bytes + 4..EDGE_DISK_BYTES]);
            self.selections.push(Edge {
                node: SizeType::from_le_bytes(node_b),
                distance: f32::from_le_bytes(dist_b),
                tonode: SizeType::from_le_bytes(to_b),
            });
        }
        self.start = start;
        self.end = end;
        Ok(())
    }

    #[inline]
    pub fn lower_bound(&self, node: SizeType) -> usize {
        self.start + self.selections.partition_point(|e| e.node < node)
    }
}

impl Index<usize> for Selection {
    type Output = Edge;
    #[inline]
    fn index(&self, offset: usize) -> &Self::Output {
        &self.selections[offset - self.start]
    }
}

impl IndexMut<usize> for Selection {
    #[inline]
    fn index_mut(&mut self, offset: usize) -> &mut Self::Output {
        &mut self.selections[offset - self.start]
    }
}

impl Drop for Selection {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.tmpfile);
    }
}

/// Per-posting metadata entry matching `ExtraStaticSearcher::ListInfo`.
#[derive(Debug, Clone, Copy, Default)]
pub struct ListInfo {
    pub list_total_bytes: usize,
    pub list_ele_count: i32,
    pub list_page_count: u16,
    pub list_offset: u64,
    pub page_offset: u16,
    pub global_vid: SizeType,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct PageModWithId {
    id: i32,
    rest: u16,
}

impl Ord for PageModWithId {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other
            .rest
            .cmp(&self.rest)
            .then_with(|| self.id.cmp(&other.id))
    }
}

impl PartialOrd for PageModWithId {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

fn select_posting_offset(
    posting_list_bytes: &[usize],
) -> SptagResult<(Vec<i32>, Vec<u16>, Vec<usize>)> {
    let n = posting_list_bytes.len();
    let mut post_page_num = vec![0i32; n];
    let mut post_page_offset = vec![0u16; n];
    let mut posting_order_in_index = Vec::with_capacity(n);

    let mut list_rest_size: BTreeSet<PageModWithId> = BTreeSet::new();
    for (i, &bytes) in posting_list_bytes.iter().enumerate() {
        if bytes == 0 {
            continue;
        }
        list_rest_size.insert(PageModWithId {
            id: i as i32,
            rest: (bytes % PAGE_SIZE) as u16,
        });
    }

    let mut curr_page_num: i32 = 0;
    let mut curr_offset: u16 = 0;
    let page_size_u16 = PAGE_SIZE as u16;

    while !list_rest_size.is_empty() {
        let probe = PageModWithId {
            id: -1,
            rest: page_size_u16 - curr_offset,
        };
        let candidate = list_rest_size.range(probe..).next().copied();
        match candidate {
            None => {
                curr_page_num += 1;
                curr_offset = 0;
            }
            Some(found) if probe.rest != page_size_u16 && found.rest == 0 => {
                curr_page_num += 1;
                curr_offset = 0;
            }
            Some(found) => {
                let idx = found.id as usize;
                post_page_num[idx] = curr_page_num;
                post_page_offset[idx] = curr_offset;
                posting_order_in_index.push(idx);

                curr_offset = curr_offset
                    .checked_add(found.rest)
                    .ok_or(ErrorCode::PostingOverFlow)?;
                if (curr_offset as usize) > PAGE_SIZE {
                    return Err(ErrorCode::PostingOverFlow);
                }
                if curr_offset == page_size_u16 {
                    curr_page_num += 1;
                    curr_offset = 0;
                }
                curr_page_num += (posting_list_bytes[idx] / PAGE_SIZE) as i32;
                list_rest_size.remove(&found);
            }
        }
    }

    Ok((post_page_num, post_page_offset, posting_order_in_index))
}

#[inline]
fn parse_posting_offsets(
    rearrange: bool,
    vector_info_size: usize,
    i: usize,
    ele_count: usize,
) -> (usize, usize) {
    let sz_id = std::mem::size_of::<SizeType>();
    let stored_vec_bytes = vector_info_size - sz_id;
    if rearrange {
        let offset_vid = stored_vec_bytes * ele_count + sz_id * i;
        let offset_vec = stored_vec_bytes * i;
        (offset_vid, offset_vec)
    } else {
        let offset_vid = vector_info_size * i;
        let offset_vec = offset_vid + sz_id;
        (offset_vid, offset_vec)
    }
}

#[inline]
fn encode_delta_bytes<T: VectorElement>(vec_bytes: &[u8], head_bytes: &[u8], out: &mut Vec<u8>) {
    let elem_sz = std::mem::size_of::<T>();
    out.clear();
    out.reserve(vec_bytes.len());

    if elem_sz == 1 || vec_bytes.len() % elem_sz != 0 || head_bytes.len() < vec_bytes.len() {
        let n = vec_bytes.len().min(head_bytes.len());
        for i in 0..n {
            out.push(vec_bytes[i].wrapping_sub(head_bytes[i]));
        }
        if vec_bytes.len() > n {
            out.extend_from_slice(&vec_bytes[n..]);
        }
        return;
    }

    match T::VALUE_TYPE {
        VectorValueType::Int8 => {
            for (&v, &h) in vec_bytes.iter().zip(head_bytes.iter()) {
                out.push(((v as i8).wrapping_sub(h as i8)) as u8);
            }
        }
        VectorValueType::UInt8 => {
            for (&v, &h) in vec_bytes.iter().zip(head_bytes.iter()) {
                out.push(v.wrapping_sub(h));
            }
        }
        VectorValueType::Int16 => {
            for (vc, hc) in vec_bytes.chunks_exact(2).zip(head_bytes.chunks_exact(2)) {
                let v = i16::from_le_bytes([vc[0], vc[1]]);
                let h = i16::from_le_bytes([hc[0], hc[1]]);
                out.extend_from_slice(&v.wrapping_sub(h).to_le_bytes());
            }
        }
        VectorValueType::Float => {
            for (vc, hc) in vec_bytes.chunks_exact(4).zip(head_bytes.chunks_exact(4)) {
                let v = f32::from_le_bytes([vc[0], vc[1], vc[2], vc[3]]);
                let h = f32::from_le_bytes([hc[0], hc[1], hc[2], hc[3]]);
                out.extend_from_slice(&(v - h).to_le_bytes());
            }
        }
        VectorValueType::Undefined => {
            out.extend_from_slice(vec_bytes);
        }
    }
}

#[inline]
fn decode_delta_into<T: VectorElement>(
    delta_bytes: &[u8],
    head_typed: &[T],
    head_raw: &[u8],
    scratch_typed: &mut [T],
    scratch_raw: &mut [u8],
) -> bool {
    let elem_sz = std::mem::size_of::<T>();
    if elem_sz > 0
        && delta_bytes.len() == scratch_typed.len() * elem_sz
        && head_typed.len() == scratch_typed.len()
    {
        bytemuck::cast_slice_mut::<T, u8>(scratch_typed).copy_from_slice(delta_bytes);
        compute_sum(scratch_typed, head_typed);
        true
    } else {
        let n = delta_bytes.len().min(head_raw.len()).min(scratch_raw.len());
        scratch_raw[..n].copy_from_slice(&delta_bytes[..n]);
        compute_sum(&mut scratch_raw[..n], &head_raw[..n]);
        false
    }
}

struct StaticSearcherState {
    list_infos: Vec<ListInfo>,
    one_context: bool,
    index_files: Vec<File>,
    compressor: Option<Compressor>,
    enable_delta_encoding: bool,
    enable_posting_list_rearrange: bool,
    enable_data_compression: bool,
    enable_dict_training: bool,
    stored_vector_bytes: usize,
    vector_info_size: usize,
    data_dimension: i32,
    total_list_count: SizeType,
    list_per_file: usize,
    vector_size: SizeType,
    global_vid_to_head_map: HashMap<SizeType, SizeType>,
}

impl Default for StaticSearcherState {
    fn default() -> Self {
        Self {
            list_infos: Vec::new(),
            one_context: true,
            index_files: Vec::new(),
            compressor: None,
            enable_delta_encoding: false,
            enable_posting_list_rearrange: false,
            enable_data_compression: false,
            enable_dict_training: true,
            stored_vector_bytes: 0,
            vector_info_size: 0,
            data_dimension: 0,
            total_list_count: 0,
            list_per_file: 0,
            vector_size: 0,
            global_vid_to_head_map: HashMap::new(),
        }
    }
}

pub struct ExtraStaticSearcher<T: VectorElement> {
    layer: usize,
    parent: Arc<dyn SpannParentOps>,
    available: AtomicBool,
    state: RwLock<StaticSearcherState>,
    _marker: PhantomData<T>,
}

impl<T: VectorElement> ExtraStaticSearcher<T> {
    pub fn new(layer: usize, parent: Arc<dyn SpannParentOps>) -> Self {
        Self {
            layer,
            parent,
            available: AtomicBool::new(false),
            state: RwLock::new(StaticSearcherState::default()),
            _marker: PhantomData,
        }
    }

    pub fn layer(&self) -> usize {
        self.layer
    }

    pub fn parent(&self) -> &Arc<dyn SpannParentOps> {
        &self.parent
    }

    #[inline]
    pub fn stored_vector_bytes(&self, fallback_dim: i32) -> usize {
        let parent_bytes = self.parent.stored_vector_bytes();
        if parent_bytes > 0 {
            return parent_bytes;
        }
        if let Some(q) = self.parent.quantizer() {
            q.num_subvectors().max(0) as usize
        } else {
            (fallback_dim.max(0) as usize) * std::mem::size_of::<T>()
        }
    }

    fn fetch_head_sample_bytes(&self, local_pid: SizeType, global_vid: SizeType) -> Option<Vec<u8>> {
        self.parent
            .get_top_sample_bytes(local_pid, false)
            .or_else(|| self.parent.get_top_sample_bytes(global_vid, true))
            .or_else(|| {
                self.parent
                    .top_index()
                    .and_then(|idx| idx.get_sample_bytes(local_pid))
            })
    }

    fn load_stored_vectors_range(
        &self,
        reader: &dyn VectorSetReader,
        start: SizeType,
        end: SizeType,
        opts: &Options,
        quantizer: Option<&Arc<dyn IQuantizer>>,
    ) -> SptagResult<BasicVectorSet> {
        let mut vs = reader.get_vector_set(start, end)?;
        let threads = opts.ssd_number_of_threads.max(1) as usize;

        if let Some(q) = quantizer {
            let sub_dim = q.num_subvectors();
            let sub_bytes = sub_dim.max(1) as usize;
            if vs.value_type() == VectorValueType::UInt8 && vs.per_vector_data_size() == sub_bytes {
                return Ok(vs);
            }
            if vs.per_vector_data_size() != q.reconstruct_size() {
                return Err(ErrorCode::DimensionSizeMismatch);
            }
            if opts.dist_calc_method == DistCalcMethod::Cosine && !reader.is_normalized() {
                vs.normalize(threads);
            }
            let n = vs.count().max(0) as usize;
            let mut codes = vec![0u8; n * sub_bytes];
            for i in 0..n {
                let raw = vs.get_vector(i as SizeType).ok_or(ErrorCode::LackOfInputs)?;
                q.quantize_vector(raw, &mut codes[i * sub_bytes..(i + 1) * sub_bytes], false);
            }
            BasicVectorSet::from_bytes(codes, VectorValueType::UInt8, sub_dim, vs.count())
        } else {
            if opts.dist_calc_method == DistCalcMethod::Cosine && !reader.is_normalized() {
                vs.normalize(threads);
            }
            Ok(vs)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn get_posting_list_full_data(
        posting_list_id: SizeType,
        posting_list_size: usize,
        selections: &Selection,
        full_vectors: &BasicVectorSet,
        local_to_global: &[SizeType],
        enable_delta_encoding: bool,
        enable_posting_list_rearrange: bool,
        head_vector: Option<&[u8]>,
    ) -> SptagResult<Vec<u8>> {
        let per_vec = full_vectors.per_vector_data_size();
        let sz_id = std::mem::size_of::<SizeType>();
        let total_bytes = posting_list_size * (per_vec + sz_id);

        let mut select_idx = selections.lower_bound(posting_list_id);
        let mut delta_buf = Vec::new();

        if enable_posting_list_rearrange {
            let mut vectors = Vec::with_capacity(posting_list_size * per_vec);
            let mut vector_ids = Vec::with_capacity(posting_list_size * sz_id);
            for _ in 0..posting_list_size {
                let edge = selections[select_idx];
                select_idx += 1;
                if edge.node != posting_list_id {
                    return Err(ErrorCode::PostingSizeError);
                }
                let local_vid = edge.tonode;
                let global_vid = if !local_to_global.is_empty() {
                    *local_to_global
                        .get(local_vid as usize)
                        .ok_or(ErrorCode::KeyOverFlow)?
                } else {
                    local_vid
                };
                vector_ids.extend_from_slice(&global_vid.to_le_bytes());

                let vec_bytes = full_vectors
                    .get_vector(local_vid)
                    .ok_or(ErrorCode::VectorNotFound)?;
                if enable_delta_encoding {
                    let hv = head_vector.ok_or(ErrorCode::Fail)?;
                    encode_delta_bytes::<T>(vec_bytes, hv, &mut delta_buf);
                    vectors.extend_from_slice(&delta_buf);
                } else {
                    vectors.extend_from_slice(vec_bytes);
                }
            }
            vectors.extend_from_slice(&vector_ids);
            Ok(vectors)
        } else {
            let mut out = Vec::with_capacity(total_bytes);
            for _ in 0..posting_list_size {
                let edge = selections[select_idx];
                select_idx += 1;
                if edge.node != posting_list_id {
                    return Err(ErrorCode::PostingSizeError);
                }
                let local_vid = edge.tonode;
                let global_vid = if !local_to_global.is_empty() {
                    *local_to_global
                        .get(local_vid as usize)
                        .ok_or(ErrorCode::KeyOverFlow)?
                } else {
                    local_vid
                };
                out.extend_from_slice(&global_vid.to_le_bytes());

                let vec_bytes = full_vectors
                    .get_vector(local_vid)
                    .ok_or(ErrorCode::VectorNotFound)?;
                if enable_delta_encoding {
                    let hv = head_vector.ok_or(ErrorCode::Fail)?;
                    encode_delta_bytes::<T>(vec_bytes, hv, &mut delta_buf);
                    out.extend_from_slice(&delta_buf);
                } else {
                    out.extend_from_slice(vec_bytes);
                }
            }
            Ok(out)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn output_ssd_index_file(
        &self,
        output_file: &Path,
        enable_delta_encoding: bool,
        enable_posting_list_rearrange: bool,
        enable_data_compression: bool,
        enable_dict_training: bool,
        space_per_vector: usize,
        posting_list_sizes: &[i32],
        posting_list_bytes: &[usize],
        head_index: &dyn VectorIndex,
        posting_selections: &Selection,
        post_page_num: &[i32],
        post_page_offset: &[u16],
        posting_order_in_index: &[usize],
        full_vectors: &BasicVectorSet,
        head_to_local: &[SizeType],
        local_to_global: &[SizeType],
        posting_list_offset: usize,
        compressor: Option<&Compressor>,
    ) -> SptagResult<()> {
        if let Some(parent) = output_file.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|_| ErrorCode::FailedCreateFile)?;
            }
        }
        let file = File::create(output_file).map_err(|_| ErrorCode::FailedCreateFile)?;
        let mut writer = BufWriter::new(file);

        let sz_size_type = std::mem::size_of::<SizeType>();
        let sz_usize = std::mem::size_of::<usize>();

        let mut list_offset: u64 = (sz_size_type * 3 + std::mem::size_of::<i32>()) as u64;
        let per_list_meta =
            std::mem::size_of::<i32>() + std::mem::size_of::<u16>() + std::mem::size_of::<i32>()
                + std::mem::size_of::<u16>()
                + sz_size_type;
        list_offset += (per_list_meta * posting_list_sizes.len()) as u64;

        if enable_data_compression {
            list_offset += (sz_usize * posting_list_sizes.len()) as u64;
        }

        let dict_buffer = if enable_data_compression && enable_dict_training {
            let comp = compressor.ok_or(ErrorCode::Fail)?;
            let dbuf = comp.get_dict_buffer();
            list_offset += (sz_usize + dbuf.len()) as u64;
            dbuf
        } else {
            Vec::new()
        };

        let zero_page = [0u8; PAGE_SIZE];
        let mut padding_size = (PAGE_SIZE as u64) - (list_offset % (PAGE_SIZE as u64));
        if padding_size == PAGE_SIZE as u64 {
            padding_size = 0;
        } else {
            list_offset += padding_size;
        }

        // Global header: [list_count][total_doc_count][i_data_dimension][list_page_offset]
        write_size_type(&mut writer, posting_list_sizes.len() as SizeType)?;
        write_size_type(&mut writer, full_vectors.count())?;

        let stored_vec_bytes = space_per_vector - sz_size_type;
        let elem_sz = std::mem::size_of::<T>();
        let i32_dim = if stored_vec_bytes % elem_sz == 0 {
            (stored_vec_bytes / elem_sz) as i32
        } else if self.parent.quantizer().is_some() || head_index.get_quantizer().is_some() {
            stored_vec_bytes as i32
        } else {
            return Err(ErrorCode::DimensionSizeMismatch);
        };
        writer.write_i32::<LittleEndian>(i32_dim)?;
        write_size_type(&mut writer, (list_offset / (PAGE_SIZE as u64)) as SizeType)?;

        // Per-posting-list header entries
        for i in 0..posting_list_sizes.len() {
            let mut posting_byte: usize = 0;
            let mut page_num: i32 = 0;
            let mut page_offset: u16 = 0;
            let mut list_ele_count: i32 = 0;
            let mut list_page_count: u16 = 0;

            if posting_list_sizes[i] > 0 {
                page_num = post_page_num[i];
                page_offset = post_page_offset[i];
                list_ele_count = posting_list_sizes[i];
                posting_byte = posting_list_bytes[i];
                list_page_count = (posting_byte / PAGE_SIZE) as u16;
                if posting_byte % PAGE_SIZE != 0 {
                    list_page_count += 1;
                }
            }

            if enable_data_compression {
                write_usize_le(&mut writer, posting_byte)?;
            }
            writer.write_i32::<LittleEndian>(page_num)?;
            writer.write_u16::<LittleEndian>(page_offset)?;
            writer.write_i32::<LittleEndian>(list_ele_count)?;
            writer.write_u16::<LittleEndian>(list_page_count)?;

            let mut global_vid = head_to_local[posting_list_offset + i];
            if !local_to_global.is_empty() {
                global_vid = *local_to_global
                    .get(global_vid as usize)
                    .ok_or(ErrorCode::KeyOverFlow)?;
            }
            write_size_type(&mut writer, global_vid)?;
        }

        if enable_data_compression && enable_dict_training {
            write_usize_le(&mut writer, dict_buffer.len())?;
            writer.write_all(&dict_buffer)?;
        }

        if padding_size > 0 {
            writer.write_all(&zero_page[..padding_size as usize])?;
        }

        let mut body_offset: u64 = 0;
        for &id in posting_order_in_index {
            let target_offset =
                (post_page_num[id] as u64) * (PAGE_SIZE as u64) + (post_page_offset[id] as u64);
            if target_offset < body_offset {
                return Err(ErrorCode::PostingSizeError);
            }
            if target_offset > body_offset {
                let gap = (target_offset - body_offset) as usize;
                if gap > PAGE_SIZE {
                    return Err(ErrorCode::PostingSizeError);
                }
                writer.write_all(&zero_page[..gap])?;
                body_offset = target_offset;
            }

            if posting_list_sizes[id] <= 0 {
                continue;
            }

            let posting_list_id = (posting_list_offset + id) as SizeType;
            let head_vec = if enable_delta_encoding {
                Some(
                    head_index
                        .get_sample_bytes(posting_list_id)
                        .or_else(|| self.fetch_head_sample_bytes(posting_list_id, posting_list_id))
                        .ok_or(ErrorCode::VectorNotFound)?,
                )
            } else {
                None
            };

            let full_data = Self::get_posting_list_full_data(
                posting_list_id,
                posting_list_sizes[id] as usize,
                posting_selections,
                full_vectors,
                local_to_global,
                enable_delta_encoding,
                enable_posting_list_rearrange,
                head_vec.as_deref(),
            )?;

            if full_data.len() != (posting_list_sizes[id] as usize) * space_per_vector {
                return Err(ErrorCode::PostingSizeError);
            }

            if enable_data_compression {
                let comp = compressor.ok_or(ErrorCode::Fail)?;
                let compressed = comp.compress(&full_data, enable_dict_training)?;
                if compressed.len() != posting_list_bytes[id] {
                    return Err(ErrorCode::PostingSizeError);
                }
                writer.write_all(&compressed)?;
                body_offset += compressed.len() as u64;
            } else {
                writer.write_all(&full_data)?;
                body_offset += full_data.len() as u64;
            }
        }

        let mut tail_padding = (PAGE_SIZE as u64) - (body_offset % (PAGE_SIZE as u64));
        if tail_padding == PAGE_SIZE as u64 {
            tail_padding = 0;
        }
        if tail_padding > 0 {
            writer.write_all(&zero_page[..tail_padding as usize])?;
        }

        writer.flush()?;
        Ok(())
    }

    fn loading_head_info(
        &self,
        file_path: &Path,
        posting_page_limit: i32,
        state: &mut StaticSearcherState,
    ) -> SptagResult<SizeType> {
        let file = File::open(file_path).map_err(|_| ErrorCode::FailedOpenFile)?;
        let mut reader = BufReader::new(file);

        let list_count = read_size_type(&mut reader)?;
        let total_doc_count = read_size_type(&mut reader)?;
        let data_dim = reader.read_i32::<LittleEndian>()?;
        let list_page_offset = read_size_type(&mut reader)?;

        if list_count < 0 || total_doc_count < 0 || data_dim <= 0 || list_page_offset < 0 {
            return Err(ErrorCode::FailedParseValue);
        }

        let elem_sz = std::mem::size_of::<T>();
        let sz_id = std::mem::size_of::<SizeType>();
        let stored_vec_bytes = if let Some(q) = self.parent.quantizer() {
            let expected = q.num_subvectors().max(0) as usize;
            let by_t = (data_dim as usize) * elem_sz;
            if by_t == expected || (data_dim as usize) == expected {
                expected
            } else {
                return Err(ErrorCode::DimensionSizeMismatch);
            }
        } else {
            (data_dim as usize) * elem_sz
        };

        let vec_info_size = stored_vec_bytes + sz_id;
        if state.vector_info_size == 0 {
            state.stored_vector_bytes = stored_vec_bytes;
            state.vector_info_size = vec_info_size;
            state.data_dimension = data_dim;
        } else if state.vector_info_size != vec_info_size {
            return Err(ErrorCode::DimensionSizeMismatch);
        }

        if state.vector_size <= 0 {
            state.vector_size = total_doc_count;
        }

        let base_list_idx = state.list_infos.len();
        state
            .list_infos
            .resize(base_list_idx + (list_count as usize), ListInfo::default());

        for i in 0..(list_count as usize) {
            let mut list_total_bytes = if state.enable_data_compression {
                read_usize_le(&mut reader)?
            } else {
                0
            };
            let page_num = reader.read_i32::<LittleEndian>()?;
            let page_offset = reader.read_u16::<LittleEndian>()?;
            let mut list_ele_count = reader.read_i32::<LittleEndian>()?;
            let mut list_page_count = reader.read_u16::<LittleEndian>()?;
            let global_vid = read_size_type(&mut reader)?;

            let local_head_id = (base_list_idx + i) as SizeType;
            state.global_vid_to_head_map.insert(global_vid, local_head_id);

            let list_offset = ((list_page_offset as u64) + (page_num as u64)) << PAGE_SIZE_EX;
            if !state.enable_data_compression {
                if posting_page_limit > 0 && vec_info_size > 0 {
                    let capped_pages =
                        (list_page_count as i32).min(posting_page_limit).max(0) as usize;
                    let max_eles = ((capped_pages << PAGE_SIZE_EX) / vec_info_size) as i32;
                    list_ele_count = list_ele_count.min(max_eles);
                }
                let needed = vec_info_size * (list_ele_count.max(0) as usize) + (page_offset as usize);
                list_page_count = needed.div_ceil(PAGE_SIZE) as u16;
                list_total_bytes = (list_ele_count.max(0) as usize) * vec_info_size;
            }

            state.list_infos[base_list_idx + i] = ListInfo {
                list_total_bytes,
                list_ele_count,
                list_page_count,
                list_offset,
                page_offset,
                global_vid,
            };
        }

        if state.enable_data_compression {
            if state.compressor.is_none() {
                state.compressor = Some(Compressor::default());
            }
            if state.enable_dict_training {
                let dict_size = read_usize_le(&mut reader)?;
                let mut dict_buf = vec![0u8; dict_size];
                if dict_size > 0 {
                    reader.read_exact(&mut dict_buf)?;
                    if let Some(ref comp) = state.compressor {
                        comp.set_dict_buffer(&dict_buf)?;
                    }
                }
            }
        }

        Ok(list_count)
    }

    fn resolve_query_target<'a>(
        &self,
        query: &'a QueryResult,
        local_qt: &'a mut Vec<u8>,
    ) -> &'a [u8] {
        if let Some(q) = self.parent.quantizer() {
            let qsize = q.quantize_size();
            if let Some(ref qt) = query.quantized_target {
                if qt.len() == qsize {
                    return qt.as_slice();
                }
            }
            if query.target.len() >= q.reconstruct_size() {
                local_qt.resize(qsize, 0);
                q.quantize_vector(&query.target, local_qt, q.get_enable_adc());
                return local_qt.as_slice();
            }
        }
        query.target.as_slice()
    }

    fn decompress_posting_into<'a>(
        state: &StaticSearcherState,
        raw_page_buf: &'a [u8],
        list_info: &ListInfo,
        decompress_buf: &'a mut Vec<u8>,
    ) -> SptagResult<&'a [u8]> {
        let expected_bytes = (list_info.list_ele_count.max(0) as usize) * state.vector_info_size;
        let page_off = list_info.page_offset as usize;
        if state.enable_data_compression {
            if list_info.list_ele_count <= 0 {
                return Ok(&[]);
            }
            if page_off + list_info.list_total_bytes > raw_page_buf.len() {
                return Err(ErrorCode::DiskIOFail);
            }
            if decompress_buf.len() < expected_bytes {
                decompress_buf.resize(expected_bytes, 0);
            }
            let comp = state.compressor.as_ref().ok_or(ErrorCode::Fail)?;
            let written = comp.decompress_to_buffer(
                &raw_page_buf[page_off..page_off + list_info.list_total_bytes],
                &mut decompress_buf[..expected_bytes],
                state.enable_dict_training,
            )?;
            if written != expected_bytes {
                return Err(ErrorCode::PostingSizeError);
            }
            Ok(&decompress_buf[..expected_bytes])
        } else {
            if page_off + expected_bytes > raw_page_buf.len() {
                return Err(ErrorCode::DiskIOFail);
            }
            Ok(&raw_page_buf[page_off..page_off + expected_bytes])
        }
    }
}

impl<T: VectorElement> IExtraSearcher for ExtraStaticSearcher<T> {
    fn available(&self) -> bool {
        self.available.load(Ordering::Acquire)
    }

    fn get_num_samples(&self) -> SizeType {
        self.state.read().vector_size
    }

    fn load_index(&self, opts: &mut Options) -> bool {
        self.available.store(false, Ordering::Release);

        let stored_bytes = self.stored_vector_bytes(opts.dim);
        let min_pages = ((opts.posting_vector_limit.max(0) as usize)
            * (stored_bytes + std::mem::size_of::<SizeType>())
            + PAGE_SIZE
            - 1)
            / PAGE_SIZE;
        opts.search_posting_page_limit = opts.search_posting_page_limit.max(min_pages as i32);

        let base_prefix = Path::new(&opts.index_directory).join(&opts.ssd_index);
        let layer_base_str = format!("{}_{}", base_prefix.to_string_lossy(), self.layer);

        let mut new_state = StaticSearcherState {
            enable_delta_encoding: opts.enable_delta_encoding,
            enable_posting_list_rearrange: opts.enable_posting_list_rearrange,
            enable_data_compression: opts.enable_data_compression,
            enable_dict_training: opts.enable_dict_training,
            compressor: if opts.enable_data_compression {
                Some(Compressor::default())
            } else {
                None
            },
            vector_size: opts.vector_size,
            ..StaticSearcherState::default()
        };

        let mut cur_path = PathBuf::from(&layer_base_str);
        loop {
            let file = match File::open(&cur_path) {
                Ok(f) => f,
                Err(_) => return false,
            };
            new_state.index_files.push(file);

            match self.loading_head_info(&cur_path, opts.search_posting_page_limit, &mut new_state) {
                Ok(cnt) => new_state.total_list_count += cnt,
                Err(_) => return false,
            }

            let next_idx = new_state.index_files.len();
            let sharded_layer_path = PathBuf::from(format!("{}_{}", layer_base_str, next_idx));
            if sharded_layer_path.exists() {
                cur_path = sharded_layer_path;
                continue;
            }
            if opts.layers <= 1 && self.layer == 0 && opts.ssd_index_file_num > 1 {
                let legacy_path =
                    PathBuf::from(format!("{}_{}", base_prefix.to_string_lossy(), next_idx));
                if legacy_path.exists() {
                    cur_path = legacy_path;
                    continue;
                }
            }
            break;
        }

        let file_count = new_state.index_files.len().max(1);
        new_state.one_context = file_count == 1;
        new_state.list_per_file = (new_state.total_list_count.max(0) as usize).div_ceil(file_count);
        if opts.vector_size <= 0 && new_state.vector_size > 0 {
            opts.vector_size = new_state.vector_size;
        }

        *self.state.write() = new_state;
        self.available.store(true, Ordering::Release);
        true
    }

    fn search_index(
        &self,
        ws: &mut ExtraWorkSpace,
        query_results: &mut QueryResult,
        mut stats: Option<&mut SearchStats>,
        truth: Option<&BTreeSet<SizeType>>,
        mut found: Option<&mut BTreeMap<SizeType, BTreeSet<SizeType>>>,
        _check_version_map: bool,
    ) -> SptagResult<()> {
        let layer_start = Instant::now();
        let state = self.state.read();
        if !self.available() || state.index_files.is_empty() {
            return Err(ErrorCode::EmptyIndex);
        }

        if let Some(q) = self.parent.quantizer() {
            if query_results.target.len() >= q.reconstruct_size() {
                prepare_query_quantized_target(query_results, &q);
            }
        }
        let mut local_qt = Vec::new();

        let posting_list_count = ws.posting_ids.len();
        if ws.page_buffers.len() < posting_list_count {
            ws.page_buffers.resize_with(posting_list_count, Vec::new);
        }

        let elem_sz = std::mem::size_of::<T>();
        let typed_len = if elem_sz > 0 {
            state.stored_vector_bytes / elem_sz
        } else {
            0
        };
        let mut delta_typed_buf: Vec<T> = if state.enable_delta_encoding {
            vec![T::zeroed(); typed_len]
        } else {
            Vec::new()
        };
        let mut head_typed_buf: Vec<T> = if state.enable_delta_encoding {
            vec![T::zeroed(); typed_len]
        } else {
            Vec::new()
        };
        let mut delta_raw_buf: Vec<u8> = if state.enable_delta_encoding {
            vec![0u8; state.stored_vector_bytes]
        } else {
            Vec::new()
        };

        let q_opt = self.parent.quantizer();
        let dist_method = self.parent.dist_calc_method();
        let feat_dim = self.parent.feature_dim().max(0) as usize;
        let eval_dist = |px: &[u8], py: &[u8]| -> f32 {
            if let Some(ref q) = q_opt {
                match dist_method {
                    DistCalcMethod::L2 => q.l2_distance(px, py),
                    _ => q.cosine_distance(px, py),
                }
            } else {
                crate::Core::Common::compute_distance_bytes(
                    T::VALUE_TYPE,
                    dist_method,
                    px,
                    py,
                    feat_dim,
                )
            }
        };

        let mut disk_read_pages: i32 = 0;
        let mut disk_io: i32 = 0;
        let mut list_elements: i32 = 0;
        let mut read_latency_ms: f64 = 0.0;
        let mut comp_latency_ms: f64 = 0.0;

        for pi in 0..posting_list_count {
            let raw_posting_id = ws.posting_ids[pi];
            let Some(&local_pid) = state.global_vid_to_head_map.get(&raw_posting_id) else {
                continue;
            };
            let list_idx = local_pid as usize;
            let list_info = &state.list_infos[list_idx];
            let file_id = if state.one_context || state.list_per_file == 0 {
                0
            } else {
                list_idx / state.list_per_file
            };

            disk_read_pages += list_info.list_page_count as i32;
            disk_io += 1;
            list_elements += list_info.list_ele_count;

            let total_bytes = (list_info.list_page_count as usize) << PAGE_SIZE_EX;
            if total_bytes == 0 || list_info.list_ele_count <= 0 {
                continue;
            }
            if ws.page_buffers[pi].len() < total_bytes {
                ws.page_buffers[pi].resize(total_bytes, 0);
            }

            let io_start = Instant::now();
            read_exact_at(
                &state.index_files[file_id],
                &mut ws.page_buffers[pi][..total_bytes],
                list_info.list_offset,
            )
            .map_err(|_| ErrorCode::DiskIOFail)?;
            read_latency_ms += io_start.elapsed().as_secs_f64() * 1000.0;

            let comp_start = Instant::now();
            let head_raw = if state.enable_delta_encoding {
                let hb = self
                    .fetch_head_sample_bytes(local_pid, list_info.global_vid)
                    .ok_or(ErrorCode::VectorNotFound)?;
                if elem_sz > 0 && hb.len() == typed_len * elem_sz {
                    bytemuck::cast_slice_mut::<T, u8>(&mut head_typed_buf).copy_from_slice(&hb);
                }
                hb
            } else {
                Vec::new()
            };

            let ele_count = list_info.list_ele_count as usize;
            let stored_vec_bytes = state.stored_vector_bytes;

            // Split borrows on `ws` cleanly so `deduper`, `page_buffers`, `decompress_buffer`, and `filter_func` coexist.
            let ExtraWorkSpace {
                ref page_buffers,
                ref mut decompress_buffer,
                ref mut deduper,
                ref mut iterator_layer_states,
                active_iterator_layer,
                ref filter_func,
                ..
            } = *ws;

            let posting_data = Self::decompress_posting_into(
                &state,
                &page_buffers[pi][..total_bytes],
                list_info,
                decompress_buffer,
            )?;

            for i in 0..ele_count {
                let (offset_vid, offset_vec) = parse_posting_offsets(
                    state.enable_posting_list_rearrange,
                    state.vector_info_size,
                    i,
                    ele_count,
                );
                let vid = read_vid_at(posting_data, offset_vid);

                if let Some(truth_set) = truth {
                    if truth_set.contains(&vid) {
                        if let Some(found_map) = found.as_deref_mut() {
                            found_map.entry(raw_posting_id).or_default().insert(vid);
                        }
                    }
                }

                let already_seen = if let Some(layer_idx) = active_iterator_layer {
                    if let Some(it_state) = iterator_layer_states.get_mut(layer_idx) {
                        it_state.deduper.check_and_set(vid)
                    } else {
                        deduper.check_and_set(vid)
                    }
                } else {
                    deduper.check_and_set(vid)
                };
                if already_seen {
                    list_elements -= 1;
                    continue;
                }

                if let Some(ref filter) = filter_func {
                    let meta = self.parent.get_metadata_bytes(vid);
                    if !filter(meta.as_deref().unwrap_or(&[])) {
                        continue;
                    }
                }

                let raw_vec_slice = &posting_data[offset_vec..offset_vec + stored_vec_bytes];
                let vec_for_dist: &[u8] = if state.enable_delta_encoding {
                    if decode_delta_into::<T>(
                        raw_vec_slice,
                        &head_typed_buf,
                        &head_raw,
                        &mut delta_typed_buf,
                        &mut delta_raw_buf,
                    ) {
                        bytemuck::cast_slice(&delta_typed_buf)
                    } else {
                        &delta_raw_buf[..stored_vec_bytes]
                    }
                } else {
                    raw_vec_slice
                };

                let q_target = self.resolve_query_target(query_results, &mut local_qt);
                let dist = eval_dist(q_target, vec_for_dist);
                add_point_to_query_result(query_results, vid, dist);
            }

            comp_latency_ms += comp_start.elapsed().as_secs_f64() * 1000.0;
        }

        let layer_total_ms = layer_start.elapsed().as_secs_f64() * 1000.0;
        if let Some(ref mut st) = stats {
            st.ex_check += list_elements;
            st.total_list_elements_count += list_elements;
            st.disk_io_count += disk_io;
            st.disk_access_count += disk_read_pages;
            st.disk_read_latency += read_latency_ms;
            st.comp_latency += comp_latency_ms;
            if SearchStats::is_valid_breakdown_layer(self.layer) {
                st.layer_posting_read_latency[self.layer] += read_latency_ms;
                st.layer_comp_latency[self.layer] += comp_latency_ms;
                st.layer_total_latency[self.layer] += layer_total_ms;
                st.layer_posting_count[self.layer] += posting_list_count as i32;
                st.layer_list_elements_count[self.layer] += list_elements;
                st.layer_disk_access_count[self.layer] += disk_read_pages;
            }
        }

        Ok(())
    }

    fn search_index_iterative_scan(
        &self,
        ws: &mut ExtraWorkSpace,
        query_results: &QueryResult,
        out_results: &mut Vec<BasicResult>,
        _check_version_map: bool,
    ) -> SptagResult<()> {
        let state = self.state.read();
        if !self.available() || state.index_files.is_empty() {
            return Err(ErrorCode::EmptyIndex);
        }

        let mut local_qt = Vec::new();
        let q_target = self.resolve_query_target(query_results, &mut local_qt);

        let posting_list_count = ws.posting_ids.len();
        if ws.page_buffers.len() < posting_list_count {
            ws.page_buffers.resize_with(posting_list_count, Vec::new);
        }

        let elem_sz = std::mem::size_of::<T>();
        let typed_len = if elem_sz > 0 {
            state.stored_vector_bytes / elem_sz
        } else {
            0
        };
        let mut delta_typed_buf: Vec<T> = if state.enable_delta_encoding {
            vec![T::zeroed(); typed_len]
        } else {
            Vec::new()
        };
        let mut head_typed_buf: Vec<T> = if state.enable_delta_encoding {
            vec![T::zeroed(); typed_len]
        } else {
            Vec::new()
        };
        let mut delta_raw_buf: Vec<u8> = if state.enable_delta_encoding {
            vec![0u8; state.stored_vector_bytes]
        } else {
            Vec::new()
        };

        let q_opt = self.parent.quantizer();
        let dist_method = self.parent.dist_calc_method();
        let feat_dim = self.parent.feature_dim().max(0) as usize;
        let eval_dist = |px: &[u8], py: &[u8]| -> f32 {
            if let Some(ref q) = q_opt {
                match dist_method {
                    DistCalcMethod::L2 => q.l2_distance(px, py),
                    _ => q.cosine_distance(px, py),
                }
            } else {
                crate::Core::Common::compute_distance_bytes(
                    T::VALUE_TYPE,
                    dist_method,
                    px,
                    py,
                    feat_dim,
                )
            }
        };

        for pi in 0..posting_list_count {
            let raw_posting_id = ws.posting_ids[pi];
            let Some(&local_pid) = state.global_vid_to_head_map.get(&raw_posting_id) else {
                continue;
            };
            let list_idx = local_pid as usize;
            let list_info = &state.list_infos[list_idx];
            let file_id = if state.one_context || state.list_per_file == 0 {
                0
            } else {
                list_idx / state.list_per_file
            };

            let total_bytes = (list_info.list_page_count as usize) << PAGE_SIZE_EX;
            if total_bytes == 0 || list_info.list_ele_count <= 0 {
                continue;
            }
            if ws.page_buffers[pi].len() < total_bytes {
                ws.page_buffers[pi].resize(total_bytes, 0);
            }

            read_exact_at(
                &state.index_files[file_id],
                &mut ws.page_buffers[pi][..total_bytes],
                list_info.list_offset,
            )
            .map_err(|_| ErrorCode::DiskIOFail)?;

            let head_raw = if state.enable_delta_encoding {
                let hb = self
                    .fetch_head_sample_bytes(local_pid, list_info.global_vid)
                    .ok_or(ErrorCode::VectorNotFound)?;
                if elem_sz > 0 && hb.len() == typed_len * elem_sz {
                    bytemuck::cast_slice_mut::<T, u8>(&mut head_typed_buf).copy_from_slice(&hb);
                }
                hb
            } else {
                Vec::new()
            };

            let ele_count = list_info.list_ele_count as usize;
            let stored_vec_bytes = state.stored_vector_bytes;

            let ExtraWorkSpace {
                ref page_buffers,
                ref mut decompress_buffer,
                ref mut deduper,
                ref mut iterator_layer_states,
                active_iterator_layer,
                ref filter_func,
                ..
            } = *ws;

            let posting_data = Self::decompress_posting_into(
                &state,
                &page_buffers[pi][..total_bytes],
                list_info,
                decompress_buffer,
            )?;

            for i in 0..ele_count {
                let (offset_vid, offset_vec) = parse_posting_offsets(
                    state.enable_posting_list_rearrange,
                    state.vector_info_size,
                    i,
                    ele_count,
                );
                let vid = read_vid_at(posting_data, offset_vid);

                let already_seen = if let Some(layer_idx) = active_iterator_layer {
                    if let Some(it_state) = iterator_layer_states.get_mut(layer_idx) {
                        it_state.deduper.check_and_set(vid)
                    } else {
                        deduper.check_and_set(vid)
                    }
                } else {
                    deduper.check_and_set(vid)
                };
                if already_seen {
                    continue;
                }

                if let Some(ref filter) = filter_func {
                    let meta = self.parent.get_metadata_bytes(vid);
                    if !filter(meta.as_deref().unwrap_or(&[])) {
                        continue;
                    }
                }

                let raw_vec_slice = &posting_data[offset_vec..offset_vec + stored_vec_bytes];
                let vec_for_dist: &[u8] = if state.enable_delta_encoding {
                    if decode_delta_into::<T>(
                        raw_vec_slice,
                        &head_typed_buf,
                        &head_raw,
                        &mut delta_typed_buf,
                        &mut delta_raw_buf,
                    ) {
                        bytemuck::cast_slice(&delta_typed_buf)
                    } else {
                        &delta_raw_buf[..stored_vec_bytes]
                    }
                } else {
                    raw_vec_slice
                };

                let dist = eval_dist(q_target, vec_for_dist);
                let mut res = BasicResult::new(vid, dist);
                if query_results.with_meta {
                    if let Some(m) = self.parent.get_metadata_bytes(vid) {
                        res.meta = m;
                    }
                }
                out_results.push(res);
            }
        }

        Ok(())
    }

    fn search_index_without_parsing(&self, ws: &mut ExtraWorkSpace) -> SptagResult<()> {
        let state = self.state.read();
        if !self.available() || state.index_files.is_empty() {
            return Err(ErrorCode::EmptyIndex);
        }

        let posting_list_count = ws.posting_ids.len();
        if ws.page_buffers.len() < posting_list_count {
            ws.page_buffers.resize_with(posting_list_count, Vec::new);
        }

        let use_global = ws
            .posting_ids
            .iter()
            .all(|id| state.global_vid_to_head_map.contains_key(id));

        for pi in 0..posting_list_count {
            let raw_pid = ws.posting_ids[pi];
            let local_pid = if use_global {
                let Some(&mapped) = state.global_vid_to_head_map.get(&raw_pid) else {
                    continue;
                };
                mapped
            } else if raw_pid >= 0 && (raw_pid as usize) < state.list_infos.len() {
                raw_pid
            } else if let Some(&mapped) = state.global_vid_to_head_map.get(&raw_pid) {
                mapped
            } else {
                continue;
            };

            let list_idx = local_pid as usize;
            let list_info = &state.list_infos[list_idx];
            let file_id = if state.one_context || state.list_per_file == 0 {
                0
            } else {
                list_idx / state.list_per_file
            };

            let total_bytes = (list_info.list_page_count as usize) << PAGE_SIZE_EX;
            if total_bytes == 0 {
                continue;
            }
            if ws.page_buffers[pi].len() < total_bytes {
                ws.page_buffers[pi].resize(total_bytes, 0);
            }

            read_exact_at(
                &state.index_files[file_id],
                &mut ws.page_buffers[pi][..total_bytes],
                list_info.list_offset,
            )
            .map_err(|_| ErrorCode::DiskIOFail)?;
        }

        Ok(())
    }

    fn search_next_in_posting(
        &self,
        ws: &mut ExtraWorkSpace,
        head_results: &QueryResult,
        query_results: &mut QueryResult,
    ) -> SptagResult<()> {
        let state = self.state.read();
        if !self.available() || state.index_files.is_empty() {
            return Err(ErrorCode::EmptyIndex);
        }

        if let Some(q) = self.parent.quantizer() {
            if query_results.target.len() >= q.reconstruct_size() {
                prepare_query_quantized_target(query_results, &q);
            }
        }
        let mut local_qt = Vec::new();

        let use_global = ws
            .posting_ids
            .iter()
            .all(|id| state.global_vid_to_head_map.contains_key(id));

        let elem_sz = std::mem::size_of::<T>();
        let typed_len = if elem_sz > 0 {
            state.stored_vector_bytes / elem_sz
        } else {
            0
        };

        let mut found_result = false;

        while !found_result && ws.pi < ws.posting_ids.len() {
            if let Some(head) = head_results.results.get(ws.ri) {
                if head.vid != -1 && ws.ri <= ws.pi {
                    ws.ri += 1;
                    if !ws.check_and_set(head.vid) {
                        let pass_filter = match ws.filter_func {
                            Some(ref filter) => {
                                let meta = self.parent.get_metadata_bytes(head.vid);
                                filter(meta.as_deref().unwrap_or(&[]))
                            }
                            None => true,
                        };
                        if pass_filter {
                            add_point_to_query_result(query_results, head.vid, head.dist);
                            found_result = true;
                        }
                    }
                    continue;
                }
            }

            let raw_pid = ws.posting_ids[ws.pi];
            let local_pid_opt = if use_global {
                state.global_vid_to_head_map.get(&raw_pid).copied()
            } else if raw_pid >= 0 && (raw_pid as usize) < state.list_infos.len() {
                Some(raw_pid)
            } else {
                state.global_vid_to_head_map.get(&raw_pid).copied()
            };

            let Some(local_pid) = local_pid_opt else {
                ws.pi += 1;
                ws.offset = 0;
                continue;
            };

            let list_info = &state.list_infos[local_pid as usize];
            let ele_count = list_info.list_ele_count.max(0) as usize;
            if ele_count == 0 {
                ws.pi += 1;
                ws.offset = 0;
                continue;
            }

            let total_bytes = (list_info.list_page_count as usize) << PAGE_SIZE_EX;
            let expected_bytes = ele_count * state.vector_info_size;

            if state.enable_data_compression && ws.offset == 0 {
                let _ = Self::decompress_posting_into(
                    &state,
                    &ws.page_buffers[ws.pi][..total_bytes],
                    list_info,
                    &mut ws.decompress_buffer,
                )?;
            }

            let mut head_typed_buf = if state.enable_delta_encoding {
                vec![T::zeroed(); typed_len]
            } else {
                Vec::new()
            };
            let mut delta_typed_buf = if state.enable_delta_encoding {
                vec![T::zeroed(); typed_len]
            } else {
                Vec::new()
            };
            let mut delta_raw_buf = if state.enable_delta_encoding {
                vec![0u8; state.stored_vector_bytes]
            } else {
                Vec::new()
            };
            let head_raw = if state.enable_delta_encoding {
                let hb = self
                    .fetch_head_sample_bytes(local_pid, list_info.global_vid)
                    .ok_or(ErrorCode::VectorNotFound)?;
                if elem_sz > 0 && hb.len() == typed_len * elem_sz {
                    bytemuck::cast_slice_mut::<T, u8>(&mut head_typed_buf).copy_from_slice(&hb);
                }
                hb
            } else {
                Vec::new()
            };

            while ws.offset < ele_count {
                let cur_idx = ws.offset;
                ws.offset += 1;

                let (offset_vid, offset_vec) = parse_posting_offsets(
                    state.enable_posting_list_rearrange,
                    state.vector_info_size,
                    cur_idx,
                    ele_count,
                );

                let vid = if state.enable_data_compression {
                    read_vid_at(&ws.decompress_buffer[..expected_bytes], offset_vid)
                } else {
                    let page_off = list_info.page_offset as usize;
                    read_vid_at(
                        &ws.page_buffers[ws.pi][page_off..page_off + expected_bytes],
                        offset_vid,
                    )
                };

                if ws.check_and_set(vid) {
                    continue;
                }
                if let Some(ref filter) = ws.filter_func {
                    let meta = self.parent.get_metadata_bytes(vid);
                    if !filter(meta.as_deref().unwrap_or(&[])) {
                        continue;
                    }
                }

                let stored_vec_bytes = state.stored_vector_bytes;
                let raw_vec_slice = if state.enable_data_compression {
                    &ws.decompress_buffer[offset_vec..offset_vec + stored_vec_bytes]
                } else {
                    let page_off = list_info.page_offset as usize;
                    &ws.page_buffers[ws.pi][page_off + offset_vec..page_off + offset_vec + stored_vec_bytes]
                };

                let vec_for_dist: &[u8] = if state.enable_delta_encoding {
                    if decode_delta_into::<T>(
                        raw_vec_slice,
                        &head_typed_buf,
                        &head_raw,
                        &mut delta_typed_buf,
                        &mut delta_raw_buf,
                    ) {
                        bytemuck::cast_slice(&delta_typed_buf)
                    } else {
                        &delta_raw_buf[..stored_vec_bytes]
                    }
                } else {
                    raw_vec_slice
                };

                let q_target = self.resolve_query_target(query_results, &mut local_qt);
                let dist = self.parent.compute_distance(q_target, vec_for_dist);
                add_point_to_query_result(query_results, vid, dist);
                found_result = true;
                break;
            }

            if ws.offset >= ele_count {
                ws.pi += 1;
                ws.offset = 0;
            }
        }

        while !found_result && ws.ri < head_results.results.len() {
            let head = &head_results.results[ws.ri];
            if head.vid == -1 {
                break;
            }
            ws.ri += 1;
            if ws.check_and_set(head.vid) {
                continue;
            }
            if let Some(ref filter) = ws.filter_func {
                let meta = self.parent.get_metadata_bytes(head.vid);
                if !filter(meta.as_deref().unwrap_or(&[])) {
                    continue;
                }
            }
            add_point_to_query_result(query_results, head.vid, head.dist);
            found_result = true;
        }

        if found_result {
            Ok(())
        } else {
            Err(ErrorCode::VectorNotFound)
        }
    }

    fn search_iterative_next(
        &self,
        ws: &mut ExtraWorkSpace,
        head_results: &QueryResult,
        query_results: &mut QueryResult,
    ) -> SptagResult<()> {
        if !ws.iterator_head_initialized {
            if ws.posting_ids.is_empty() {
                for r in &head_results.results {
                    if r.vid < 0 {
                        break;
                    }
                    ws.posting_ids.push(r.vid);
                }
            }
            self.search_index_without_parsing(ws)?;
            ws.ri = 0;
            ws.pi = 0;
            ws.offset = 0;
            ws.loaded_posting_num += ws.posting_ids.len();
            ws.iterator_head_initialized = true;
        }

        self.search_next_in_posting(ws, head_results, query_results)
    }

    fn build_index(
        &self,
        reader: &dyn VectorSetReader,
        head_index: Arc<dyn VectorIndex>,
        opts: &mut Options,
        head_local_to_global: &[SizeType],
        head_global_to_local: &DashMap<SizeType, SizeType>,
        local_to_global: &[SizeType],
        upper_bound: SizeType,
    ) -> bool {
        if opts.ssd_index.is_empty() || opts.head_id_file.is_empty() {
            return false;
        }
        if self.layer > 0 && local_to_global.is_empty() {
            return false;
        }
        if !opts.index_directory.is_empty() && fs::create_dir_all(&opts.index_directory).is_err() {
            return false;
        }

        let quantizer = head_index.get_quantizer().or_else(|| self.parent.quantizer());
        if head_index.get_quantizer().is_none() && quantizer.is_some() {
            head_index.set_quantizer(quantizer.clone());
        }

        let num_heads = head_index.get_num_samples().max(0) as usize;
        let head_to_local_owned: Vec<SizeType>;
        let head_to_local: &[SizeType] = if !head_local_to_global.is_empty() {
            if head_local_to_global.len() < num_heads {
                return false;
            }
            head_local_to_global
        } else if !head_global_to_local.is_empty() {
            let mut tmp = vec![-1 as SizeType; num_heads];
            for entry in head_global_to_local.iter() {
                let l = *entry.value();
                if l >= 0 && (l as usize) < num_heads {
                    tmp[l as usize] = *entry.key();
                }
            }
            head_to_local_owned = tmp;
            &head_to_local_owned
        } else {
            return false;
        };

        let mut head_vector_ids: HashMap<SizeType, SizeType> = HashMap::with_capacity(num_heads);
        for (i, &hid) in head_to_local.iter().take(num_heads).enumerate() {
            head_vector_ids.insert(hid, i as SizeType);
        }

        let (mut full_count, vector_info_size) =
            match self.load_stored_vectors_range(reader, 0, -1, opts, quantizer.as_ref()) {
                Ok(vs) => {
                    let per_vec = vs.per_vector_data_size();
                    (vs.count(), per_vec + std::mem::size_of::<SizeType>())
                }
                Err(_) => return false,
            };
        if upper_bound > 0 && upper_bound < full_count {
            full_count = upper_bound;
        }
        if full_count <= 0 || opts.replica_count <= 0 {
            return false;
        }
        if opts.vector_size <= 0 {
            opts.vector_size = full_count;
        }

        let num_threads = opts.ssd_number_of_threads.max(1) as usize;
        let candidate_num = opts.internal_result_num.max(opts.replica_count).max(1) as usize;
        let replica_count_u = opts.replica_count as usize;
        let batches = opts.batches.max(1);

        let selection_tmp_dir = if opts.tmpdir.is_empty()
            || (opts.tmpdir == "." && !opts.index_directory.is_empty())
        {
            Path::new(&opts.index_directory)
        } else {
            Path::new(&opts.tmpdir)
        };

        let total_edges = (full_count as usize) * replica_count_u;
        let mut selections = Selection::new(total_edges, selection_tmp_dir);
        let mut replica_counts = vec![0i32; full_count as usize];
        let posting_list_size: Vec<AtomicI32> = (0..num_heads).map(|_| AtomicI32::new(0)).collect();

        if batches > 1 && selections.save_batch().is_err() {
            return false;
        }

        let batch_size = (full_count + (batches as SizeType) - 1) / (batches as SizeType);
        let mut empty_set: HashSet<SizeType> = HashSet::new();

        for b in 0..batches {
            let start = (b as SizeType) * batch_size;
            let end = (start + batch_size).min(full_count);
            if start >= end {
                break;
            }

            let batch_vectors = match self.load_stored_vectors_range(
                reader,
                start,
                end,
                opts,
                quantizer.as_ref(),
            ) {
                Ok(vs) => vs,
                Err(_) => return false,
            };

            if batches > 1 {
                if selections
                    .load_batch(
                        (start as usize) * replica_count_u,
                        (end as usize) * replica_count_u,
                    )
                    .is_err()
                {
                    return false;
                }
                empty_set.clear();
                for &hid in head_vector_ids.keys() {
                    if hid >= start && hid < end {
                        empty_set.insert(hid - start);
                    }
                }
            } else {
                empty_set.clear();
                for &hid in head_vector_ids.keys() {
                    empty_set.insert(hid);
                }
            }

            approximate_rng(
                head_index.as_ref(),
                batch_vectors.data(),
                batch_vectors.count(),
                batch_vectors.per_vector_data_size(),
                &empty_set,
                candidate_num,
                &mut selections.selections,
                replica_count_u,
                num_threads,
                opts.rng_factor,
            );

            for j in start..end {
                let ju = j as usize;
                replica_counts[ju] = 0;
                let vec_offset = ju * replica_count_u;
                if let Some(&local_head) = head_vector_ids.get(&j) {
                    if !opts.exclude_head {
                        selections[vec_offset].node = local_head;
                        selections[vec_offset].tonode = j;
                        posting_list_size[local_head as usize].fetch_add(1, Ordering::Relaxed);
                        replica_counts[ju] += 1;
                    }
                } else {
                    for res_num in 0..replica_count_u {
                        let node = selections[vec_offset + res_num].node;
                        if node == MAX_SIZE || node < 0 || (node as usize) >= num_heads {
                            break;
                        }
                        posting_list_size[node as usize].fetch_add(1, Ordering::Relaxed);
                        selections[vec_offset + res_num].tonode = j;
                        replica_counts[ju] += 1;
                    }
                }
            }

            if batches > 1 && selections.save_batch().is_err() {
                return false;
            }
        }

        if batches > 1 && selections.load_batch(0, total_edges).is_err() {
            return false;
        }

        sort_selections(&mut selections.selections);

        let mut posting_size_limit = i32::MAX;
        if opts.posting_page_limit > 0 {
            let min_pages = ((opts.posting_vector_limit.max(0) as usize) * vector_info_size
                + PAGE_SIZE
                - 1)
                / PAGE_SIZE;
            opts.posting_page_limit = opts.posting_page_limit.max(min_pages as i32);
            opts.search_posting_page_limit = opts.posting_page_limit;
            posting_size_limit =
                ((opts.posting_page_limit as usize) * PAGE_SIZE / vector_info_size) as i32;
        }

        // Apply posting size cut matching C++ BuildIndex
        for (i, pls_atomic) in posting_list_size.iter().enumerate() {
            let cur_sz = pls_atomic.load(Ordering::Relaxed);
            if cur_sz <= posting_size_limit {
                continue;
            }
            let select_idx = selections
                .selections
                .partition_point(|e| e.node < (i as SizeType));
            for drop_id in (posting_size_limit.max(0) as usize)..(cur_sz as usize) {
                let tonode = selections.selections[select_idx + drop_id].tonode;
                if tonode >= 0 && (tonode as usize) < replica_counts.len() {
                    replica_counts[tonode as usize] -= 1;
                }
            }
            pls_atomic.store(posting_size_limit.max(0), Ordering::Relaxed);
        }

        if opts.output_empty_replica_id {
            let empty_file_path = if opts.index_directory.is_empty() {
                PathBuf::from("EmptyReplicaID.bin")
            } else {
                Path::new(&opts.index_directory).join("EmptyReplicaID.bin")
            };
            if File::create(&empty_file_path).is_err() {
                return false;
            }
        }

        let file_num = opts.ssd_index_file_num.max(1) as usize;
        let posting_file_size = num_heads.div_ceil(file_num).max(1);
        let mut selections_batch_offset = vec![0usize; file_num + 1];
        for i in 0..file_num {
            let cur_end = num_heads.min((i + 1) * posting_file_size) as SizeType;
            selections_batch_offset[i + 1] = selections
                .selections
                .partition_point(|e| e.node < cur_end);
        }

        if file_num > 1 && selections.save_batch().is_err() {
            return false;
        }

        let full_vectors =
            match self.load_stored_vectors_range(reader, 0, full_count, opts, quantizer.as_ref()) {
                Ok(vs) => vs,
                Err(_) => return false,
            };

        let output_base =
            Path::new(&opts.index_directory).join(format!("{}_{}", opts.ssd_index, self.layer));
        let mut compressor: Option<Compressor> = None;

        for file_idx in 0..file_num {
            let cur_posting_offset = file_idx * posting_file_size;
            let cur_posting_end = num_heads.min((file_idx + 1) * posting_file_size);
            let cur_posting_sizes: Vec<i32> = posting_list_size[cur_posting_offset..cur_posting_end]
                .iter()
                .map(|a| a.load(Ordering::Relaxed))
                .collect();

            if file_num > 1
                && selections
                    .load_batch(
                        selections_batch_offset[file_idx],
                        selections_batch_offset[file_idx + 1],
                    )
                    .is_err()
            {
                return false;
            }

            if opts.enable_data_compression && file_idx == 0 {
                let comp = Compressor::new(
                    opts.zstd_compress_level,
                    opts.dict_buffer_capacity.max(1024) as usize,
                );
                if opts.enable_dict_training {
                    let mut samples_buffer = Vec::new();
                    let mut sample_sizes = Vec::new();
                    let min_train_bytes = opts.min_dict_training_buffer_size.max(0) as usize;

                    for (j, &psz) in cur_posting_sizes.iter().enumerate() {
                        if psz <= 0 {
                            continue;
                        }
                        let posting_id = (cur_posting_offset + j) as SizeType;
                        let head_vec = if opts.enable_delta_encoding {
                            match head_index
                                .get_sample_bytes(posting_id)
                                .or_else(|| self.fetch_head_sample_bytes(posting_id, posting_id))
                            {
                                Some(v) => Some(v),
                                None => return false,
                            }
                        } else {
                            None
                        };
                        let pdata = match Self::get_posting_list_full_data(
                            posting_id,
                            psz as usize,
                            &selections,
                            &full_vectors,
                            local_to_global,
                            opts.enable_delta_encoding,
                            opts.enable_posting_list_rearrange,
                            head_vec.as_deref(),
                        ) {
                            Ok(d) => d,
                            Err(_) => return false,
                        };
                        sample_sizes.push(pdata.len());
                        samples_buffer.extend_from_slice(&pdata);
                        if samples_buffer.len() > min_train_bytes {
                            break;
                        }
                    }

                    if !sample_sizes.is_empty() && comp.train_dict(&samples_buffer, &sample_sizes).is_err() {
                        // Pad repeated samples if dataset was tiny (<8 postings / <1KB) so ZDICT succeeds.
                        let orig_buf = samples_buffer.clone();
                        let orig_sizes = sample_sizes.clone();
                        while sample_sizes.len() < 8 || samples_buffer.len() < 2048 {
                            samples_buffer.extend_from_slice(&orig_buf);
                            sample_sizes.extend_from_slice(&orig_sizes);
                        }
                        if comp.train_dict(&samples_buffer, &sample_sizes).is_err() {
                            return false;
                        }
                    }
                }
                compressor = Some(comp);
            }

            let mut cur_posting_bytes = vec![0usize; cur_posting_sizes.len()];
            if opts.enable_data_compression {
                let Some(ref comp) = compressor else {
                    return false;
                };
                let calc_failed = AtomicBool::new(false);
                let sent = AtomicUsize::new(0);
                let total_lists = cur_posting_sizes.len();
                let workers = num_threads.min(total_lists.max(1));
                let byte_slots: Vec<AtomicUsize> =
                    (0..total_lists).map(|_| AtomicUsize::new(0)).collect();

                std::thread::scope(|s| {
                    for _ in 0..workers {
                        let sent_ref = &sent;
                        let slots_ref = &byte_slots;
                        let failed_ref = &calc_failed;
                        let sizes_ref = &cur_posting_sizes;
                        let sel_ref = &selections;
                        let fv_ref = &full_vectors;
                        let hi_ref = head_index.as_ref();
                        let enable_delta = opts.enable_delta_encoding;
                        let enable_rearrange = opts.enable_posting_list_rearrange;
                        let enable_dict = opts.enable_dict_training;

                        s.spawn(move || loop {
                            let j = sent_ref.fetch_add(1, Ordering::Relaxed);
                            if j >= total_lists {
                                break;
                            }
                            if failed_ref.load(Ordering::Relaxed) {
                                break;
                            }
                            let psz = sizes_ref[j];
                            if psz <= 0 {
                                slots_ref[j].store(0, Ordering::Relaxed);
                                continue;
                            }
                            let posting_id = (cur_posting_offset + j) as SizeType;
                            let head_vec = if enable_delta {
                                match hi_ref
                                    .get_sample_bytes(posting_id)
                                    .or_else(|| self.fetch_head_sample_bytes(posting_id, posting_id))
                                {
                                    Some(v) => Some(v),
                                    None => {
                                        failed_ref.store(true, Ordering::Relaxed);
                                        break;
                                    }
                                }
                            } else {
                                None
                            };
                            let Ok(pdata) = Self::get_posting_list_full_data(
                                posting_id,
                                psz as usize,
                                sel_ref,
                                fv_ref,
                                local_to_global,
                                enable_delta,
                                enable_rearrange,
                                head_vec.as_deref(),
                            ) else {
                                failed_ref.store(true, Ordering::Relaxed);
                                break;
                            };
                            match comp.get_compressed_size(&pdata, enable_dict) {
                                Ok(csz) => slots_ref[j].store(csz, Ordering::Relaxed),
                                Err(_) => {
                                    failed_ref.store(true, Ordering::Relaxed);
                                    break;
                                }
                            }
                        });
                    }
                });

                if calc_failed.load(Ordering::Relaxed) {
                    return false;
                }
                for (j, slot) in byte_slots.into_iter().enumerate() {
                    cur_posting_bytes[j] = slot.into_inner();
                }
            } else {
                for (j, &psz) in cur_posting_sizes.iter().enumerate() {
                    cur_posting_bytes[j] = (psz.max(0) as usize) * vector_info_size;
                }
            }

            let Ok((post_page_num, post_page_offset, posting_order)) =
                select_posting_offset(&cur_posting_bytes)
            else {
                return false;
            };

            let cur_out_path = if file_idx == 0 {
                output_base.clone()
            } else {
                PathBuf::from(format!("{}_{}", output_base.to_string_lossy(), file_idx))
            };

            if self
                .output_ssd_index_file(
                    &cur_out_path,
                    opts.enable_delta_encoding,
                    opts.enable_posting_list_rearrange,
                    opts.enable_data_compression,
                    opts.enable_dict_training,
                    vector_info_size,
                    &cur_posting_sizes,
                    &cur_posting_bytes,
                    head_index.as_ref(),
                    &selections,
                    &post_page_num,
                    &post_page_offset,
                    &posting_order,
                    &full_vectors,
                    head_to_local,
                    local_to_global,
                    cur_posting_offset,
                    compressor.as_ref(),
                )
                .is_err()
            {
                return false;
            }
        }

        true
    }

    fn check_posting(
        &self,
        posting_id: SizeType,
        mut visited: Option<&mut Vec<u8>>,
        ws: Option<&mut ExtraWorkSpace>,
    ) -> SptagResult<()> {
        let state = self.state.read();
        if !self.available() {
            return Err(ErrorCode::EmptyIndex);
        }
        if posting_id < 0 {
            return Err(ErrorCode::KeyOverFlow);
        }

        let local_idx = if let Some(&mapped) = state.global_vid_to_head_map.get(&posting_id) {
            mapped as usize
        } else if (posting_id as usize) < state.list_infos.len() {
            posting_id as usize
        } else {
            return Err(ErrorCode::KeyOverFlow);
        };

        let list_info = &state.list_infos[local_idx];
        if list_info.list_ele_count < 0 {
            return Err(ErrorCode::PostingSizeError);
        }
        if list_info.list_ele_count == 0 {
            return Ok(());
        }

        let total_bytes = (list_info.list_page_count as usize) << PAGE_SIZE_EX;
        if (list_info.page_offset as usize) + list_info.list_total_bytes > total_bytes {
            return Err(ErrorCode::PostingSizeError);
        }

        let file_id = if state.one_context || state.list_per_file == 0 {
            0
        } else {
            local_idx / state.list_per_file
        };

        let mut local_page_buf = Vec::new();
        let mut local_decomp_buf = Vec::new();
        let (page_slice, decomp_buf): (&mut [u8], &mut Vec<u8>) = match ws {
            Some(w) => {
                if w.page_buffers.is_empty() {
                    w.page_buffers.push(Vec::new());
                }
                if w.page_buffers[0].len() < total_bytes {
                    w.page_buffers[0].resize(total_bytes, 0);
                }
                (&mut w.page_buffers[0][..total_bytes], &mut w.decompress_buffer)
            }
            None => {
                local_page_buf.resize(total_bytes, 0);
                (&mut local_page_buf[..], &mut local_decomp_buf)
            }
        };

        read_exact_at(&state.index_files[file_id], page_slice, list_info.list_offset)
            .map_err(|_| ErrorCode::DiskIOFail)?;

        let posting_data =
            Self::decompress_posting_into(&state, page_slice, list_info, decomp_buf)?;

        let ele_count = list_info.list_ele_count as usize;
        for i in 0..ele_count {
            let (offset_vid, _) = parse_posting_offsets(
                state.enable_posting_list_rearrange,
                state.vector_info_size,
                i,
                ele_count,
            );
            let vid = read_vid_at(posting_data, offset_vid);
            if vid < 0 {
                return Err(ErrorCode::KeyOverFlow);
            }
            if let Some(ref mut vis) = visited {
                if (vid as usize) < vis.len() {
                    vis[vid as usize] = 1;
                }
            }
        }

        Ok(())
    }

    fn get_write_posting(
        &self,
        _ws: Option<&mut ExtraWorkSpace>,
        pid: SizeType,
        posting: &mut Vec<u8>,
        write: bool,
    ) -> SptagResult<()> {
        if write {
            return Err(ErrorCode::Undefined);
        }
        let state = self.state.read();
        if !self.available() || state.index_files.is_empty() {
            return Err(ErrorCode::EmptyIndex);
        }

        let &local_pid = state
            .global_vid_to_head_map
            .get(&pid)
            .ok_or(ErrorCode::KeyNotFound)?;
        let list_idx = local_pid as usize;
        let list_info = &state.list_infos[list_idx];
        let total_bytes = (list_info.list_page_count as usize) << PAGE_SIZE_EX;
        let real_bytes = (list_info.list_ele_count.max(0) as usize) * state.vector_info_size;

        if real_bytes == 0 {
            posting.clear();
            return Ok(());
        }

        let file_id = if state.one_context || state.list_per_file == 0 {
            0
        } else {
            list_idx / state.list_per_file
        };

        let mut page_buf = vec![0u8; total_bytes];
        read_exact_at(&state.index_files[file_id], &mut page_buf, list_info.list_offset)
            .map_err(|_| ErrorCode::DiskIOFail)?;

        if state.enable_data_compression {
            let _ = Self::decompress_posting_into(&state, &page_buf, list_info, posting)?;
            posting.truncate(real_bytes);
        } else {
            let page_off = list_info.page_offset as usize;
            if page_off + real_bytes > page_buf.len() {
                return Err(ErrorCode::DiskIOFail);
            }
            posting.clear();
            posting.extend_from_slice(&page_buf[page_off..page_off + real_bytes]);
        }

        Ok(())
    }
}

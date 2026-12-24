use bytemuck::{Pod, Zeroable};
use std::str::FromStr;

#[cfg(not(feature = "large-vid"))]
pub type SizeType = i32;
#[cfg(not(feature = "large-vid"))]
pub const MAX_SIZE: SizeType = i32::MAX;

#[cfg(feature = "large-vid")]
pub type SizeType = i64;
#[cfg(feature = "large-vid")]
pub const MAX_SIZE: SizeType = 1i64 << 40;

pub type DimensionType = i32;

pub const MIN_DIST: f32 = f32::MIN_POSITIVE;
pub const MAX_DIST: f32 = f32::MAX / 10.0;
pub const EPSILON: f32 = 1e-9_f32;
pub const PAGE_SIZE: usize = 4096;
pub const PAGE_SIZE_EX: usize = 12;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DistCalcMethod {
    L2 = 0,
    Cosine = 1,
    InnerProduct = 2,
    Undefined = 3,
}

impl FromStr for DistCalcMethod {
    type Err = ();
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "l2" => Ok(Self::L2),
            "cosine" => Ok(Self::Cosine),
            "innerproduct" | "ip" => Ok(Self::InnerProduct),
            _ => Err(()),
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VectorValueType {
    Int8 = 0,
    UInt8 = 1,
    Int16 = 2,
    Float = 3,
    Undefined = 4,
}

impl VectorValueType {
    #[inline]
    pub const fn element_size(self) -> usize {
        match self {
            Self::Int8 => 1,
            Self::UInt8 => 1,
            Self::Int16 => 2,
            Self::Float => 4,
            Self::Undefined => 0,
        }
    }
}

impl FromStr for VectorValueType {
    type Err = ();
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "int8" => Ok(Self::Int8),
            "uint8" => Ok(Self::UInt8),
            "int16" => Ok(Self::Int16),
            "float" => Ok(Self::Float),
            _ => Err(()),
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IndexAlgoType {
    BKT = 0,
    KDT = 1,
    SPANN = 2,
    Undefined = 3,
    Vamana = 4,
}

impl FromStr for IndexAlgoType {
    type Err = ();
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bkt" => Ok(Self::BKT),
            "kdt" => Ok(Self::KDT),
            "spann" => Ok(Self::SPANN),
            "vamana" => Ok(Self::Vamana),
            _ => Err(()),
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantizerType {
    None = 0,
    PQQuantizer = 1,
    OPQQuantizer = 2,
    RaBitQQuantizer = 3,
    Undefined = 4,
}

impl FromStr for QuantizerType {
    type Err = ();
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(Self::None),
            "pqquantizer" | "pq" => Ok(Self::PQQuantizer),
            "opqquantizer" | "opq" => Ok(Self::OPQQuantizer),
            "rabitqquantizer" | "rabitq" => Ok(Self::RaBitQQuantizer),
            _ => Err(()),
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VectorFileType {
    DEFAULT = 0,
    XVEC = 1,
    TXT = 2,
    Undefined = 3,
}

impl FromStr for VectorFileType {
    type Err = ();
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "default" => Ok(Self::DEFAULT),
            "xvec" => Ok(Self::XVEC),
            "txt" => Ok(Self::TXT),
            _ => Err(()),
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TruthFileType {
    TXT = 0,
    XVEC = 1,
    DEFAULT = 2,
    Undefined = 3,
}

impl FromStr for TruthFileType {
    type Err = ();
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "txt" => Ok(Self::TXT),
            "xvec" => Ok(Self::XVEC),
            "default" => Ok(Self::DEFAULT),
            _ => Err(()),
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Storage {
    STATIC = 0,
    FILEIO = 1,
    SPDKIO = 2,
    ROCKSDBIO = 3,
    TIKVIO = 4,
    Undefined = 5,
}

impl FromStr for Storage {
    type Err = ();
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "static" => Ok(Self::STATIC),
            "fileio" => Ok(Self::FILEIO),
            "spdkio" => Ok(Self::SPDKIO),
            "rocksdbio" => Ok(Self::ROCKSDBIO),
            "tikvio" => Ok(Self::TIKVIO),
            _ => Err(()),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VersionReadPolicy {
    UseCache,
    BypassCacheNoFill,
}

pub const VERSION_DELETED: u8 = 0xfe;
pub const VERSION_UNINIT: u8 = 0xff;
pub const VERSION_MASK: u8 = 0x7f;

pub trait VectorElement: Pod + Zeroable + Default + Copy + Send + Sync + 'static {
    const VALUE_TYPE: VectorValueType;
    fn base_value() -> i32;
    fn to_f32(self) -> f32;
    fn from_f32(v: f32) -> Self;
}

impl VectorElement for i8 {
    const VALUE_TYPE: VectorValueType = VectorValueType::Int8;
    #[inline]
    fn base_value() -> i32 { 127 }
    #[inline]
    fn to_f32(self) -> f32 { self as f32 }
    #[inline]
    fn from_f32(v: f32) -> Self { v.round().clamp(-127.0, 127.0) as i8 }
}

impl VectorElement for u8 {
    const VALUE_TYPE: VectorValueType = VectorValueType::UInt8;
    #[inline]
    fn base_value() -> i32 { 255 }
    #[inline]
    fn to_f32(self) -> f32 { self as f32 }
    #[inline]
    fn from_f32(v: f32) -> Self { v.round().clamp(0.0, 255.0) as u8 }
}

impl VectorElement for i16 {
    const VALUE_TYPE: VectorValueType = VectorValueType::Int16;
    #[inline]
    fn base_value() -> i32 { 32767 }
    #[inline]
    fn to_f32(self) -> f32 { self as f32 }
    #[inline]
    fn from_f32(v: f32) -> Self { v.round().clamp(-32767.0, 32767.0) as i16 }
}

impl VectorElement for f32 {
    const VALUE_TYPE: VectorValueType = VectorValueType::Float;
    #[inline]
    fn base_value() -> i32 { 1 }
    #[inline]
    fn to_f32(self) -> f32 { self }
    #[inline]
    fn from_f32(v: f32) -> Self { v }
}

#[derive(Debug, Clone)]
pub struct BasicResult {
    pub vid: SizeType,
    pub dist: f32,
    pub meta: Vec<u8>,
    pub relax_mono: bool,
}

impl Default for BasicResult {
    fn default() -> Self {
        Self {
            vid: -1,
            dist: MAX_DIST,
            meta: Vec::new(),
            relax_mono: false,
        }
    }
}

impl BasicResult {
    pub fn new(vid: SizeType, dist: f32) -> Self {
        Self {
            vid,
            dist,
            meta: Vec::new(),
            relax_mono: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct QueryResult {
    pub target: Vec<u8>,
    pub quantized_target: Option<Vec<u8>>,
    pub result_num: usize,
    pub with_meta: bool,
    pub results: Vec<BasicResult>,
    pub visited_nodes: i32,
}

impl QueryResult {
    pub fn new(target_bytes: &[u8], result_num: usize, with_meta: bool) -> Self {
        Self {
            target: target_bytes.to_vec(),
            quantized_target: None,
            result_num,
            with_meta,
            results: vec![BasicResult::default(); result_num],
            visited_nodes: 0,
        }
    }

    pub fn reset(&mut self) {
        self.visited_nodes = 0;
        for r in &mut self.results {
            r.vid = -1;
            r.dist = MAX_DIST;
            r.meta.clear();
            r.relax_mono = false;
        }
    }
}

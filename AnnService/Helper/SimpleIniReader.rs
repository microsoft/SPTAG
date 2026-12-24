use crate::Core::definition_list::{ErrorCode, SptagResult};
use crate::Core::common_data_structure::{
    DistCalcMethod, IndexAlgoType, QuantizerType, Storage, TruthFileType, VectorFileType,
    VectorValueType,
};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Cursor, Read, Write};
use std::path::Path;

/// String manipulation helpers matching `SPTAG::Helper::StrUtils` (`CommonHelper.h/.cpp`).
pub mod str_utils {
    /// Converts ASCII uppercase characters to lowercase in-place.
    pub fn to_lower_in_place(s: &mut String) {
        s.make_ascii_lowercase();
    }

    /// Returns a new ASCII-lowercased string.
    pub fn to_lower(s: &str) -> String {
        s.to_ascii_lowercase()
    }

    /// Splits `s` on any character contained in `separator`, skipping consecutive and
    /// leading/trailing separator characters (exact match to `StrUtils::SplitString`).
    pub fn split_string(s: &str, separator: &str) -> Vec<String> {
        if separator.is_empty() {
            return if s.is_empty() {
                Vec::new()
            } else {
                vec![s.to_string()]
            };
        }
        s.split(|ch: char| separator.contains(ch))
            .filter(|part| !part.is_empty())
            .map(String::from)
            .collect()
    }

    /// Finds byte `[start, end)` bounds in `s` after trimming leading and trailing
    /// characters for which `is_skipped_char` returns `true`.
    pub fn find_trimmed_bounds(s: &str, is_skipped_char: impl Fn(char) -> bool) -> (usize, usize) {
        let mut start = 0usize;
        for (idx, ch) in s.char_indices() {
            if !is_skipped_char(ch) {
                start = idx;
                break;
            }
            start = idx + ch.len_utf8();
        }

        let mut end = s.len();
        for (idx, ch) in s[start..].char_indices().rev() {
            if !is_skipped_char(ch) {
                end = start + idx + ch.len_utf8();
                break;
            }
            end = start + idx;
        }

        (start, end)
    }

    /// Returns the trimmed subslice of `s` after skipping leading/trailing characters
    /// matching `is_skipped_char` (exact match to `StrUtils::FindTrimmedSegment`).
    pub fn find_trimmed_segment(s: &str, is_skipped_char: impl Fn(char) -> bool) -> &str {
        let (start, end) = find_trimmed_bounds(s, is_skipped_char);
        &s[start..end]
    }

    /// Checks whether `s` begins with `prefix` (`StrUtils::StartsWith`).
    #[inline]
    pub fn starts_with(s: &str, prefix: &str) -> bool {
        s.starts_with(prefix)
    }

    /// Case-insensitive ASCII string comparison (`StrUtils::StrEqualIgnoreCase`).
    #[inline]
    pub fn str_equal_ignore_case(left: &str, right: &str) -> bool {
        left.eq_ignore_ascii_case(right)
    }

    /// Replaces all non-overlapping occurrences of `from` with `to` (`StrUtils::ReplaceAll`).
    pub fn replace_all(orig: &str, from: &str, to: &str) -> String {
        if from.is_empty() {
            return orig.to_string();
        }
        orig.replace(from, to)
    }
}

/// Bidirectional string conversion trait matching `SPTAG::Helper::Convert` (`StringConvert.h`).
pub trait StringConvert: Sized {
    fn parse_sptag(s: &str) -> Option<Self>;
    fn to_sptag_string(&self) -> String;
}

/// Functional helpers mirroring `SPTAG::Helper::Convert`.
pub mod convert {
    use super::StringConvert;

    #[inline]
    pub fn convert_string_to<T: StringConvert>(s: &str) -> Option<T> {
        T::parse_sptag(s)
    }

    #[inline]
    pub fn convert_to_string<T: StringConvert>(value: &T) -> String {
        value.to_sptag_string()
    }
}

impl StringConvert for String {
    #[inline]
    fn parse_sptag(s: &str) -> Option<Self> {
        Some(s.to_string())
    }

    #[inline]
    fn to_sptag_string(&self) -> String {
        self.clone()
    }
}

impl StringConvert for bool {
    fn parse_sptag(s: &str) -> Option<Self> {
        let trimmed = s.trim();
        if trimmed.eq_ignore_ascii_case("true") {
            Some(true)
        } else if trimmed.eq_ignore_ascii_case("false") {
            Some(false)
        } else {
            None
        }
    }

    #[inline]
    fn to_sptag_string(&self) -> String {
        if *self {
            "true".to_string()
        } else {
            "false".to_string()
        }
    }
}

macro_rules! impl_numeric_string_convert {
    ($($t:ty),* $(,)?) => {
        $(
            impl StringConvert for $t {
                fn parse_sptag(s: &str) -> Option<Self> {
                    if s.is_empty() {
                        return None;
                    }
                    // C++ strtoll / strtoull / strtof / strtod skip leading whitespace
                    // and reject trailing characters (`*end == '\0'`).
                    if s.as_bytes().last().is_some_and(|b| b.is_ascii_whitespace()) {
                        return None;
                    }
                    let trimmed = s.trim_start_matches(|c: char| c.is_ascii_whitespace());
                    if trimmed.is_empty() {
                        return None;
                    }
                    trimmed.parse::<$t>().ok()
                }

                #[inline]
                fn to_sptag_string(&self) -> String {
                    self.to_string()
                }
            }
        )*
    };
}

impl_numeric_string_convert!(i8, i16, i32, i64, isize, u8, u16, u32, u64, usize, f32, f64);

impl StringConvert for IndexAlgoType {
    fn parse_sptag(s: &str) -> Option<Self> {
        s.parse::<Self>().ok()
    }

    fn to_sptag_string(&self) -> String {
        match self {
            Self::BKT => "BKT",
            Self::KDT => "KDT",
            Self::SPANN => "SPANN",
            Self::Vamana => "Vamana",
            Self::Undefined => "Undefined",
        }
        .to_string()
    }
}

impl StringConvert for VectorValueType {
    fn parse_sptag(s: &str) -> Option<Self> {
        s.parse::<Self>().ok()
    }

    fn to_sptag_string(&self) -> String {
        match self {
            Self::Int8 => "Int8",
            Self::UInt8 => "UInt8",
            Self::Int16 => "Int16",
            Self::Float => "Float",
            Self::Undefined => "Undefined",
        }
        .to_string()
    }
}

impl StringConvert for DistCalcMethod {
    fn parse_sptag(s: &str) -> Option<Self> {
        s.parse::<Self>().ok()
    }

    fn to_sptag_string(&self) -> String {
        match self {
            Self::L2 => "L2",
            Self::Cosine => "Cosine",
            Self::InnerProduct => "InnerProduct",
            Self::Undefined => "Undefined",
        }
        .to_string()
    }
}

impl StringConvert for QuantizerType {
    fn parse_sptag(s: &str) -> Option<Self> {
        s.parse::<Self>().ok()
    }

    fn to_sptag_string(&self) -> String {
        match self {
            Self::None => "None",
            Self::PQQuantizer => "PQQuantizer",
            Self::OPQQuantizer => "OPQQuantizer",
            Self::RaBitQQuantizer => "RaBitQQuantizer",
            Self::Undefined => "Undefined",
        }
        .to_string()
    }
}

impl StringConvert for VectorFileType {
    fn parse_sptag(s: &str) -> Option<Self> {
        s.parse::<Self>().ok()
    }

    fn to_sptag_string(&self) -> String {
        match self {
            Self::DEFAULT => "DEFAULT",
            Self::XVEC => "XVEC",
            Self::TXT => "TXT",
            Self::Undefined => "Undefined",
        }
        .to_string()
    }
}

impl StringConvert for TruthFileType {
    fn parse_sptag(s: &str) -> Option<Self> {
        s.parse::<Self>().ok()
    }

    fn to_sptag_string(&self) -> String {
        match self {
            Self::TXT => "TXT",
            Self::XVEC => "XVEC",
            Self::DEFAULT => "DEFAULT",
            Self::Undefined => "Undefined",
        }
        .to_string()
    }
}

impl StringConvert for Storage {
    fn parse_sptag(s: &str) -> Option<Self> {
        s.parse::<Self>().ok()
    }

    fn to_sptag_string(&self) -> String {
        match self {
            Self::STATIC => "STATIC",
            Self::FILEIO => "FILEIO",
            Self::SPDKIO => "SPDKIO",
            Self::ROCKSDBIO => "ROCKSDBIO",
            Self::TIKVIO => "TIKVIO",
            Self::Undefined => "Undefined",
        }
        .to_string()
    }
}

impl StringConvert for ErrorCode {
    fn parse_sptag(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "success" => Some(Self::Success),
            "fail" => Some(Self::Fail),
            "failedopenfile" => Some(Self::FailedOpenFile),
            "failedcreatefile" => Some(Self::FailedCreateFile),
            "paramnotfound" => Some(Self::ParamNotFound),
            "failedparsevalue" => Some(Self::FailedParseValue),
            "memoryoverflow" => Some(Self::MemoryOverFlow),
            "lackofinputs" => Some(Self::LackOfInputs),
            "vectornotfound" => Some(Self::VectorNotFound),
            "emptyindex" => Some(Self::EmptyIndex),
            "emptydata" => Some(Self::EmptyData),
            "dimensionsizemismatch" => Some(Self::DimensionSizeMismatch),
            "externalabort" => Some(Self::ExternalAbort),
            "emptydiskio" => Some(Self::EmptyDiskIO),
            "diskiofail" => Some(Self::DiskIOFail),
            "readini_failedparsesection" => Some(Self::ReadIniFailedParseSection),
            "readini_failedparseparam" => Some(Self::ReadIniFailedParseParam),
            "readini_duplicatedsection" => Some(Self::ReadIniDuplicatedSection),
            "readini_duplicatedparam" => Some(Self::ReadIniDuplicatedParam),
            "socket_failedresolveendpoint" => Some(Self::SocketFailedResolveEndPoint),
            "socket_failedconnecttoendpoint" => Some(Self::SocketFailedConnectToEndPoint),
            "key_overflow" => Some(Self::KeyOverFlow),
            "key_notfound" => Some(Self::KeyNotFound),
            "posting_overflow" => Some(Self::PostingOverFlow),
            "posting_sizeerror" => Some(Self::PostingSizeError),
            "block_iderror" => Some(Self::BlockIDError),
            "posting_checksumerror" => Some(Self::PostingChecksumError),
            "key_conflict" => Some(Self::KeyConflict),
            "undefined" => Some(Self::Undefined),
            _ => None,
        }
    }

    fn to_sptag_string(&self) -> String {
        self.to_string()
    }
}

pub type ParameterValueMap = BTreeMap<String, String>;

/// Case-insensitive INI configuration reader/writer matching `SPTAG::Helper::IniReader`.
#[derive(Debug, Clone, Default)]
pub struct IniReader {
    parameters: BTreeMap<String, ParameterValueMap>,
    empty_parameters: ParameterValueMap,
}

impl IniReader {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn load_ini_file(&mut self, path: impl AsRef<Path>) -> SptagResult<()> {
        let file = File::open(path.as_ref()).map_err(|_| ErrorCode::FailedOpenFile)?;
        let reader = BufReader::new(file);
        self.load_ini_bufread(reader)
    }

    pub fn load_ini(&mut self, reader: &mut dyn Read) -> SptagResult<()> {
        let buf_reader = BufReader::new(reader);
        self.load_ini_bufread(buf_reader)
    }

    pub fn load_ini_str(&mut self, content: &str) -> SptagResult<()> {
        self.load_ini_bufread(Cursor::new(content.as_bytes()))
    }

    pub fn load_ini_bufread(&mut self, mut reader: impl BufRead) -> SptagResult<()> {
        let mut curr_section = String::new();
        self.parameters.entry(curr_section.clone()).or_default();

        let is_space = |ch: char| ch.is_ascii_whitespace();
        let mut raw_line = String::new();

        loop {
            raw_line.clear();
            let bytes_read = reader.read_line(&mut raw_line)?;
            if bytes_read == 0 {
                break;
            }

            let line_no_nul = match raw_line.find('\0') {
                Some(idx) => &raw_line[..idx],
                None => raw_line.as_str(),
            };
            let non_space = str_utils::find_trimmed_segment(line_no_nul, is_space);
            if non_space.is_empty() {
                continue;
            }

            let first_char = non_space.as_bytes()[0] as char;
            if first_char == ';' || first_char == '#' {
                continue;
            } else if first_char == '[' {
                if !non_space.ends_with(']') {
                    return Err(ErrorCode::ReadIniFailedParseSection);
                }
                let inner = &non_space[1..non_space.len() - 1];
                let section_seg = str_utils::find_trimmed_segment(inner, is_space);
                if section_seg.is_empty() {
                    return Err(ErrorCode::ReadIniFailedParseSection);
                }
                let section_lower = section_seg.to_ascii_lowercase();
                if self.parameters.contains_key(&section_lower) {
                    return Err(ErrorCode::ReadIniDuplicatedSection);
                }
                curr_section = section_lower.clone();
                self.parameters.insert(section_lower, ParameterValueMap::new());
            } else {
                let Some(eq_idx) = non_space.find('=') else {
                    return Err(ErrorCode::ReadIniFailedParseParam);
                };
                let key_part = &non_space[..eq_idx];
                let val_part = &non_space[eq_idx + 1..];

                let param_seg = str_utils::find_trimmed_segment(key_part, is_space);
                if param_seg.is_empty() {
                    return Err(ErrorCode::ReadIniFailedParseParam);
                }

                let param_name = param_seg.to_ascii_lowercase();
                let val_trimmed = str_utils::find_trimmed_segment(val_part, is_space);

                let map = self.parameters.entry(curr_section.clone()).or_default();
                if map.contains_key(&param_name) {
                    return Err(ErrorCode::ReadIniDuplicatedParam);
                }
                map.insert(param_name, val_trimmed.to_string());
            }
        }

        Ok(())
    }

    pub fn save_ini_writer(&self, writer: &mut dyn Write) -> SptagResult<()> {
        if let Some(global) = self.parameters.get("") {
            for (k, v) in global {
                writeln!(writer, "{}={}", k, v)?;
            }
            if !global.is_empty() {
                writeln!(writer)?;
            }
        }
        for (section, params) in &self.parameters {
            if section.is_empty() {
                continue;
            }
            writeln!(writer, "[{}]", section)?;
            for (k, v) in params {
                writeln!(writer, "{}={}", k, v)?;
            }
            writeln!(writer)?;
        }
        Ok(())
    }

    pub fn save_ini_file(&self, path: impl AsRef<Path>) -> SptagResult<()> {
        let file = File::create(path.as_ref()).map_err(|_| ErrorCode::FailedCreateFile)?;
        let mut writer = BufWriter::new(file);
        self.save_ini_writer(&mut writer)?;
        writer.flush()?;
        Ok(())
    }

    pub fn does_section_exist(&self, section: &str) -> bool {
        let key = section.to_ascii_lowercase();
        self.parameters.contains_key(&key)
    }

    pub fn does_parameter_exist(&self, section: &str, param: &str) -> bool {
        let sec = section.to_ascii_lowercase();
        let Some(map) = self.parameters.get(&sec) else {
            return false;
        };
        let par = param.to_ascii_lowercase();
        map.contains_key(&par)
    }

    pub fn get_raw_value(&self, section: &str, param: &str) -> Option<&str> {
        let sec = section.to_ascii_lowercase();
        let map = self.parameters.get(&sec)?;
        let par = param.to_ascii_lowercase();
        map.get(&par).map(String::as_str)
    }

    pub fn get_parameters(&self, section: &str) -> &ParameterValueMap {
        let sec = section.to_ascii_lowercase();
        self.parameters.get(&sec).unwrap_or(&self.empty_parameters)
    }

    pub fn get_parameter<T: StringConvert>(&self, section: &str, param: &str, default_val: T) -> T {
        let Some(raw) = self.get_raw_value(section, param) else {
            return default_val;
        };
        T::parse_sptag(raw).unwrap_or(default_val)
    }

    pub fn set_parameter(&mut self, section: &str, param: &str, val: impl AsRef<str>) {
        let sec = section.to_ascii_lowercase();
        let par = param.to_ascii_lowercase();
        self.parameters
            .entry(sec)
            .or_default()
            .insert(par, val.as_ref().to_string());
    }
}

use sptag_common::{ErrorCode, SptagResult};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

/// Case-insensitive INI configuration reader matching `SPTAG::Helper::IniReader`.
#[derive(Debug, Clone, Default)]
pub struct IniReader {
    sections: HashMap<String, Vec<(String, String)>>,
}

impl IniReader {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn load_from_file(path: &Path) -> SptagResult<Self> {
        let file = File::open(path).map_err(|_| ErrorCode::FailedOpenFile)?;
        Self::load_from_reader(BufReader::new(file))
    }

    pub fn load_from_str(content: &str) -> SptagResult<Self> {
        Self::load_from_reader(BufReader::new(content.as_bytes()))
    }

    pub fn load_from_reader<R: Read>(reader: BufReader<R>) -> SptagResult<Self> {
        let mut ini = Self::new();
        let mut current_section = String::new();

        for line_res in reader.lines() {
            let line = line_res.map_err(|_| ErrorCode::DiskIOFail)?;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with(';') || trimmed.starts_with('#') {
                continue;
            }
            if trimmed.starts_with('[') {
                let end = trimmed
                    .find(']')
                    .ok_or(ErrorCode::ReadIniFailedParseSection)?;
                let sec_name = trimmed[1..end].trim().to_ascii_lowercase();
                current_section = sec_name.clone();
                ini.sections.entry(sec_name).or_default();
                continue;
            }
            if let Some(eq_idx) = trimmed.find('=') {
                let key = trimmed[..eq_idx].trim().to_string();
                let val = trimmed[eq_idx + 1..].trim().to_string();
                let entries = ini.sections.entry(current_section.clone()).or_default();
                if let Some(existing) = entries
                    .iter_mut()
                    .find(|(k, _)| k.eq_ignore_ascii_case(&key))
                {
                    existing.1 = val;
                } else {
                    entries.push((key, val));
                }
            }
        }
        Ok(ini)
    }

    pub fn does_section_exist(&self, section: &str) -> bool {
        self.sections.contains_key(&section.to_ascii_lowercase())
    }

    pub fn get_parameter(&self, section: &str, param: &str) -> Option<&str> {
        let entries = self.sections.get(&section.to_ascii_lowercase())?;
        entries
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(param))
            .map(|(_, v)| v.as_str())
    }

    pub fn section_parameters(&self, section: &str) -> &[(String, String)] {
        self.sections
            .get(&section.to_ascii_lowercase())
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }
}

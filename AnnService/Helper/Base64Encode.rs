use crate::Core::definition_list::{ErrorCode, SptagResult};
use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use std::io::Write;

/// Returns the exact encoded Base64 byte capacity for an input of `in_len` bytes,
/// matching `SPTAG::Helper::Base64::CapacityForEncode`.
#[inline]
pub const fn capacity_for_encode(in_len: usize) -> usize {
    ((in_len + 2) / 3) * 4
}

/// Returns an upper bound on decoded byte length for a Base64 string of `in_len` chars,
/// matching `SPTAG::Helper::Base64::CapacityForDecode`.
#[inline]
pub const fn capacity_for_decode(in_len: usize) -> usize {
    (in_len / 4) * 3 + ((in_len % 4) * 2) / 3
}

/// Encodes `input` into a standard padded Base64 string (`A-Z`, `a-z`, `0-9`, `+`, `/`, `=`).
#[inline]
pub fn base64_encode(input: &[u8]) -> String {
    STANDARD.encode(input)
}

/// Encodes `input` directly into `out` buffer, returning the number of encoded bytes written.
pub fn base64_encode_into(input: &[u8], out: &mut [u8]) -> SptagResult<usize> {
    let needed = capacity_for_encode(input.len());
    if out.len() < needed {
        return Err(ErrorCode::MemoryOverFlow);
    }
    STANDARD
        .encode_slice(input, out)
        .map_err(|_| ErrorCode::MemoryOverFlow)
}

/// Encodes `input` as Base64 and writes it to `writer`, returning bytes written.
pub fn base64_encode_to_writer(input: &[u8], writer: &mut dyn Write) -> SptagResult<usize> {
    let encoded = base64_encode(input);
    writer.write_all(encoded.as_bytes())?;
    Ok(encoded.len())
}

/// Decodes a standard padded Base64 string into raw bytes, matching `SPTAG::Helper::Base64::Decode`.
pub fn base64_decode(input: &str) -> SptagResult<Vec<u8>> {
    base64_decode_bytes(input.as_bytes())
}

/// Decodes standard padded Base64 ASCII bytes into raw bytes.
pub fn base64_decode_bytes(input: &[u8]) -> SptagResult<Vec<u8>> {
    if input.is_empty() {
        return Ok(Vec::new());
    }
    if (input.len() & 0x03) != 0 {
        return Err(ErrorCode::FailedParseValue);
    }
    STANDARD
        .decode(input)
        .map_err(|_| ErrorCode::FailedParseValue)
}

/// Decodes Base64 ASCII bytes into `out`, returning the number of decoded bytes written.
pub fn base64_decode_into(input: &[u8], out: &mut [u8]) -> SptagResult<usize> {
    if input.is_empty() {
        return Ok(0);
    }
    if (input.len() & 0x03) != 0 {
        return Err(ErrorCode::FailedParseValue);
    }
    STANDARD
        .decode_slice(input, out)
        .map_err(|_| ErrorCode::FailedParseValue)
}

//! Polymorphic quantizer loader matching `SPTAG::COMMON::IQuantizer`.

use byteorder::ReadBytesExt;
use crate::Core::Common::{OPQQuantizer, PQQuantizer, RaBitQQuantizer};
use crate::Core::{ErrorCode, QuantizerType, SptagResult, VectorValueType};
pub use crate::Core::vector_index::IQuantizer;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use std::sync::Arc;

#[inline]
fn decode_quantizer_type(raw: u8) -> SptagResult<QuantizerType> {
    match raw {
        0 => Ok(QuantizerType::None),
        1 => Ok(QuantizerType::PQQuantizer),
        2 => Ok(QuantizerType::OPQQuantizer),
        3 => Ok(QuantizerType::RaBitQQuantizer),
        4 => Ok(QuantizerType::Undefined),
        _ => Err(ErrorCode::FailedParseValue),
    }
}

#[inline]
fn decode_value_type(raw: u8) -> SptagResult<VectorValueType> {
    match raw {
        0 => Ok(VectorValueType::Int8),
        1 => Ok(VectorValueType::UInt8),
        2 => Ok(VectorValueType::Int16),
        3 => Ok(VectorValueType::Float),
        4 => Ok(VectorValueType::Undefined),
        _ => Err(ErrorCode::FailedParseValue),
    }
}

/// Polymorphic quantizer loader matching `SPTAG::COMMON::IQuantizer::LoadIQuantizer(DiskIO)`.
pub fn load_quantizer(reader: &mut dyn Read) -> SptagResult<Option<Arc<dyn IQuantizer>>> {
    let q_byte = reader.read_u8()?;
    let r_byte = reader.read_u8()?;
    let q_type = decode_quantizer_type(q_byte)?;
    let r_type = decode_value_type(r_byte)?;

    match q_type {
        QuantizerType::None => Ok(None),
        QuantizerType::Undefined => Err(ErrorCode::FailedParseValue),
        QuantizerType::PQQuantizer => match r_type {
            VectorValueType::Int8 => Ok(Some(Arc::new(PQQuantizer::<i8>::load_body_from_reader(
                reader,
            )?))),
            VectorValueType::UInt8 => Ok(Some(Arc::new(PQQuantizer::<u8>::load_body_from_reader(
                reader,
            )?))),
            VectorValueType::Int16 => Ok(Some(Arc::new(
                PQQuantizer::<i16>::load_body_from_reader(reader)?,
            ))),
            VectorValueType::Float => Ok(Some(Arc::new(
                PQQuantizer::<f32>::load_body_from_reader(reader)?,
            ))),
            VectorValueType::Undefined => Err(ErrorCode::FailedParseValue),
        },
        QuantizerType::OPQQuantizer => match r_type {
            VectorValueType::Int8 => Ok(Some(Arc::new(
                OPQQuantizer::<i8>::load_body_from_reader(reader)?,
            ))),
            VectorValueType::UInt8 => Ok(Some(Arc::new(
                OPQQuantizer::<u8>::load_body_from_reader(reader)?,
            ))),
            VectorValueType::Int16 => Ok(Some(Arc::new(
                OPQQuantizer::<i16>::load_body_from_reader(reader)?,
            ))),
            VectorValueType::Float => Ok(Some(Arc::new(
                OPQQuantizer::<f32>::load_body_from_reader(reader)?,
            ))),
            VectorValueType::Undefined => Err(ErrorCode::FailedParseValue),
        },
        QuantizerType::RaBitQQuantizer => {
            if r_type != VectorValueType::Float {
                return Err(ErrorCode::FailedParseValue);
            }
            Ok(Some(Arc::new(RaBitQQuantizer::load_body_from_reader(
                reader,
            )?)))
        }
    }
}

/// Polymorphic quantizer loader from a filesystem path.
pub fn load_quantizer_from_file(path: &Path) -> SptagResult<Option<Arc<dyn IQuantizer>>> {
    let file = File::open(path).map_err(|_| ErrorCode::FailedOpenFile)?;
    let mut reader = BufReader::new(file);
    load_quantizer(&mut reader)
}

/// Polymorphic quantizer loader from an in-memory byte slice, matching `IQuantizer::LoadIQuantizer(ByteArray)`.
pub fn load_quantizer_from_bytes(bytes: &[u8]) -> SptagResult<Option<Arc<dyn IQuantizer>>> {
    if bytes.len() < 2 {
        return Err(ErrorCode::FailedParseValue);
    }
    let q_type = decode_quantizer_type(bytes[0])?;
    let r_type = decode_value_type(bytes[1])?;
    let body = &bytes[2..];

    let loaded: Arc<dyn IQuantizer> = match q_type {
        QuantizerType::None => return Ok(None),
        QuantizerType::Undefined => return Err(ErrorCode::FailedParseValue),
        QuantizerType::PQQuantizer => match r_type {
            VectorValueType::Int8 => {
                let (q, _) = PQQuantizer::<i8>::load_body_from_bytes(body)?;
                Arc::new(q)
            }
            VectorValueType::UInt8 => {
                let (q, _) = PQQuantizer::<u8>::load_body_from_bytes(body)?;
                Arc::new(q)
            }
            VectorValueType::Int16 => {
                let (q, _) = PQQuantizer::<i16>::load_body_from_bytes(body)?;
                Arc::new(q)
            }
            VectorValueType::Float => {
                let (q, _) = PQQuantizer::<f32>::load_body_from_bytes(body)?;
                Arc::new(q)
            }
            VectorValueType::Undefined => return Err(ErrorCode::FailedParseValue),
        },
        QuantizerType::OPQQuantizer => match r_type {
            VectorValueType::Int8 => {
                let (q, _) = OPQQuantizer::<i8>::load_body_from_bytes(body)?;
                Arc::new(q)
            }
            VectorValueType::UInt8 => {
                let (q, _) = OPQQuantizer::<u8>::load_body_from_bytes(body)?;
                Arc::new(q)
            }
            VectorValueType::Int16 => {
                let (q, _) = OPQQuantizer::<i16>::load_body_from_bytes(body)?;
                Arc::new(q)
            }
            VectorValueType::Float => {
                let (q, _) = OPQQuantizer::<f32>::load_body_from_bytes(body)?;
                Arc::new(q)
            }
            VectorValueType::Undefined => return Err(ErrorCode::FailedParseValue),
        },
        QuantizerType::RaBitQQuantizer => {
            if r_type != VectorValueType::Float {
                return Err(ErrorCode::FailedParseValue);
            }
            let (q, _) = RaBitQQuantizer::load_body_from_bytes(body)?;
            Arc::new(q)
        }
    };
    if (bytes.len() as u64) < loaded.buffer_size() {
        return Err(ErrorCode::FailedParseValue);
    }
    Ok(Some(loaded))
}

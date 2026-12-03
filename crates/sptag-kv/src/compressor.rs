use parking_lot::RwLock;
use sptag_common::{ErrorCode, SptagResult};
use zstd::dict::{DecoderDictionary, EncoderDictionary};

struct DictState {
    dict_buffer: Vec<u8>,
    cdict: Option<EncoderDictionary<'static>>,
    ddict: Option<DecoderDictionary<'static>>,
}

/// Zstd compressor with optional dictionary training and dictionary-assisted
/// compression/decompression, matching `SPTAG::SPANN::Compressor`.
pub struct Compressor {
    compress_level: i32,
    dict_buffer_capacity: usize,
    dict_state: RwLock<DictState>,
}

impl Default for Compressor {
    fn default() -> Self {
        Self::new(0, 102_400)
    }
}

impl Compressor {
    pub fn new(compress_level: i32, dict_buffer_capacity: usize) -> Self {
        Self {
            compress_level,
            dict_buffer_capacity,
            dict_state: RwLock::new(DictState {
                dict_buffer: Vec::new(),
                cdict: None,
                ddict: None,
            }),
        }
    }

    pub fn compress_level(&self) -> i32 {
        self.compress_level
    }

    pub fn dict_buffer_capacity(&self) -> usize {
        self.dict_buffer_capacity
    }

    pub fn has_dict(&self) -> bool {
        let g = self.dict_state.read();
        g.cdict.is_some() && g.ddict.is_some()
    }

    /// Trains a zstd dictionary from concatenated continuous samples and their byte lengths,
    /// matching `Compressor::TrainDict(samplesBuffer, samplesSizes, nbSamples)`.
    pub fn train_dict(&self, samples_buffer: &[u8], sample_sizes: &[usize]) -> SptagResult<usize> {
        let total_len: usize = sample_sizes
            .iter()
            .try_fold(0usize, |acc, &sz| acc.checked_add(sz))
            .ok_or(ErrorCode::Fail)?;
        if total_len > samples_buffer.len() || sample_sizes.is_empty() {
            return Err(ErrorCode::Fail);
        }

        let dict = zstd::dict::from_continuous(
            &samples_buffer[..total_len],
            sample_sizes,
            self.dict_buffer_capacity,
        )
        .map_err(|_| ErrorCode::Fail)?;

        let len = dict.len();
        self.install_dict(dict)?;
        Ok(len)
    }

    /// Convenience wrapper to train a dictionary from discrete sample slices.
    pub fn train_dict_from_samples<S: AsRef<[u8]>>(&self, samples: &[S]) -> SptagResult<usize> {
        if samples.is_empty() {
            return Err(ErrorCode::Fail);
        }
        let dict = zstd::dict::from_samples(samples, self.dict_buffer_capacity)
            .map_err(|_| ErrorCode::Fail)?;
        let len = dict.len();
        self.install_dict(dict)?;
        Ok(len)
    }

    fn install_dict(&self, dict: Vec<u8>) -> SptagResult<()> {
        if dict.is_empty() {
            let mut g = self.dict_state.write();
            g.dict_buffer.clear();
            g.cdict = None;
            g.ddict = None;
            return Ok(());
        }
        let cdict = EncoderDictionary::copy(&dict, self.compress_level);
        let ddict = DecoderDictionary::copy(&dict);
        let mut g = self.dict_state.write();
        g.dict_buffer = dict;
        g.cdict = Some(cdict);
        g.ddict = Some(ddict);
        Ok(())
    }

    /// Returns a copy of the serialized zstd dictionary bytes (`GetDictBuffer`).
    pub fn get_dict_buffer(&self) -> Vec<u8> {
        self.dict_state.read().dict_buffer.clone()
    }

    /// Loads a serialized zstd dictionary for both compression and decompression (`SetDictBuffer`).
    pub fn set_dict_buffer(&self, buffer: &[u8]) -> SptagResult<()> {
        self.install_dict(buffer.to_vec())
    }

    /// Compresses `src` with or without the prepared zstd dictionary (`Compress`).
    pub fn compress(&self, src: &[u8], use_dict: bool) -> SptagResult<Vec<u8>> {
        if use_dict {
            let g = self.dict_state.read();
            let cdict = g.cdict.as_ref().ok_or(ErrorCode::Fail)?;
            let mut encoder =
                zstd::bulk::Compressor::with_prepared_dictionary(cdict).map_err(|_| ErrorCode::Fail)?;
            encoder.compress(src).map_err(|_| ErrorCode::Fail)
        } else {
            zstd::bulk::compress(src, self.compress_level).map_err(|_| ErrorCode::Fail)
        }
    }

    /// Decompresses `src` into a new `Vec<u8>` up to `dst_cap` bytes (`Decompress`).
    pub fn decompress(&self, src: &[u8], dst_cap: usize, use_dict: bool) -> SptagResult<Vec<u8>> {
        if use_dict {
            let g = self.dict_state.read();
            let ddict = g.ddict.as_ref().ok_or(ErrorCode::Fail)?;
            let mut decoder = zstd::bulk::Decompressor::with_prepared_dictionary(ddict)
                .map_err(|_| ErrorCode::Fail)?;
            decoder.decompress(src, dst_cap).map_err(|_| ErrorCode::Fail)
        } else {
            zstd::bulk::decompress(src, dst_cap).map_err(|_| ErrorCode::Fail)
        }
    }

    /// Decompresses `src` directly into caller-provided `dst` slice, returning written byte count.
    pub fn decompress_to_buffer(
        &self,
        src: &[u8],
        dst: &mut [u8],
        use_dict: bool,
    ) -> SptagResult<usize> {
        if use_dict {
            let g = self.dict_state.read();
            let ddict = g.ddict.as_ref().ok_or(ErrorCode::Fail)?;
            let mut decoder = zstd::bulk::Decompressor::with_prepared_dictionary(ddict)
                .map_err(|_| ErrorCode::Fail)?;
            decoder
                .decompress_to_buffer(src, dst)
                .map_err(|_| ErrorCode::Fail)
        } else {
            zstd::bulk::decompress_to_buffer(src, dst).map_err(|_| ErrorCode::Fail)
        }
    }

    /// Returns the compressed byte length (`GetCompressedSize`).
    pub fn get_compressed_size(&self, src: &[u8], use_dict: bool) -> SptagResult<usize> {
        Ok(self.compress(src, use_dict)?.len())
    }
}

use thiserror::Error;

/// Preserves `SPTAG::ErrorCode` values; distributed extensions follow `Undefined`.
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Error)]
pub enum ErrorCode {
    #[error("Success")]
    Success = 0x0000,
    #[error("Fail")]
    Fail = 0x0001,
    #[error("FailedOpenFile")]
    FailedOpenFile = 0x0002,
    #[error("FailedCreateFile")]
    FailedCreateFile = 0x0003,
    #[error("ParamNotFound")]
    ParamNotFound = 0x0010,
    #[error("FailedParseValue")]
    FailedParseValue = 0x0011,
    #[error("MemoryOverFlow")]
    MemoryOverFlow = 0x0012,
    #[error("LackOfInputs")]
    LackOfInputs = 0x0013,
    #[error("VectorNotFound")]
    VectorNotFound = 0x0014,
    #[error("EmptyIndex")]
    EmptyIndex = 0x0015,
    #[error("EmptyData")]
    EmptyData = 0x0016,
    #[error("DimensionSizeMismatch")]
    DimensionSizeMismatch = 0x0017,
    #[error("ExternalAbort")]
    ExternalAbort = 0x0018,
    #[error("EmptyDiskIO")]
    EmptyDiskIO = 0x0019,
    #[error("DiskIOFail")]
    DiskIOFail = 0x0020,

    #[error("ReadIni_FailedParseSection")]
    ReadIniFailedParseSection = 0x3000,
    #[error("ReadIni_FailedParseParam")]
    ReadIniFailedParseParam = 0x3001,
    #[error("ReadIni_DuplicatedSection")]
    ReadIniDuplicatedSection = 0x3002,
    #[error("ReadIni_DuplicatedParam")]
    ReadIniDuplicatedParam = 0x3003,

    #[error("Socket_FailedResolveEndPoint")]
    SocketFailedResolveEndPoint = 0x4000,
    #[error("Socket_FailedConnectToEndPoint")]
    SocketFailedConnectToEndPoint = 0x4001,

    #[error("Key_OverFlow")]
    KeyOverFlow = 0x5000,
    #[error("Key_NotFound")]
    KeyNotFound = 0x5001,
    #[error("Posting_OverFlow")]
    PostingOverFlow = 0x5002,
    #[error("Posting_SizeError")]
    PostingSizeError = 0x5003,
    #[error("Block_IDError")]
    BlockIDError = 0x5004,
    #[error("Posting_ChecksumError")]
    PostingChecksumError = 0x5005,
    #[error("Key_Conflict")]
    KeyConflict = 0x5006,

    #[error("Undefined")]
    Undefined = 0x5007,

    #[error("Idempotency_Conflict")]
    IdempotencyConflict = 0x5008,
}

impl ErrorCode {
    #[inline]
    pub fn is_ok(self) -> bool {
        self == ErrorCode::Success
    }

    #[inline]
    pub fn into_result(self) -> SptagResult<()> {
        if self == ErrorCode::Success {
            Ok(())
        } else {
            Err(self)
        }
    }
}

pub type SptagResult<T> = Result<T, ErrorCode>;

impl From<std::io::Error> for ErrorCode {
    fn from(_: std::io::Error) -> Self {
        ErrorCode::DiskIOFail
    }
}

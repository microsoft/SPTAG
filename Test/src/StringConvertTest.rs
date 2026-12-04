use approx::assert_relative_eq;
use sptag::Core::{
    convert, DistCalcMethod, ErrorCode, IndexAlgoType, QuantizerType, Storage, StringConvert,
    TruthFileType, VectorFileType, VectorValueType,
};

fn check_convert_roundtrip<T: StringConvert + PartialEq + std::fmt::Debug>(
    val: T,
    expected_str: Option<&str>,
) {
    let s = convert::convert_to_string(&val);
    if let Some(exp) = expected_str {
        assert_eq!(s, exp);
    }
    let parsed = convert::convert_string_to::<T>(&s).expect("should parse");
    assert_eq!(parsed, val);
}

#[test]
fn test_string_convert_primitives_and_enums() {
    for v in [-1i8, 0, 3, 100] {
        check_convert_roundtrip(v, Some(&v.to_string()));
    }
    for v in [-1i16, 0, 3, 100] {
        check_convert_roundtrip(v, Some(&v.to_string()));
    }
    for v in [-1i32, 0, 3, 100] {
        check_convert_roundtrip(v, Some(&v.to_string()));
    }
    for v in [-1i64, 0, 3, 100] {
        check_convert_roundtrip(v, Some(&v.to_string()));
    }
    for v in [0u8, 3, 100] {
        check_convert_roundtrip(v, Some(&v.to_string()));
    }
    for v in [0u16, 3, 100] {
        check_convert_roundtrip(v, Some(&v.to_string()));
    }
    for v in [0u32, 3, 100] {
        check_convert_roundtrip(v, Some(&v.to_string()));
    }
    for v in [0u64, 3, 100] {
        check_convert_roundtrip(v, Some(&v.to_string()));
    }

    for v in [-1.0f32, 0.0, 3.0, 100.25] {
        let s = convert::convert_to_string(&v);
        let p = convert::convert_string_to::<f32>(&s).unwrap();
        assert_relative_eq!(p, v);
    }
    for v in [-1.0f64, 0.0, 3.0, 100.25] {
        let s = convert::convert_to_string(&v);
        let p = convert::convert_string_to::<f64>(&s).unwrap();
        assert_relative_eq!(p, v);
    }

    check_convert_roundtrip(true, Some("true"));
    check_convert_roundtrip(false, Some("false"));
    assert_eq!(convert::convert_string_to::<bool>("TRUE"), Some(true));
    assert_eq!(convert::convert_string_to::<bool>("False"), Some(false));
    assert_eq!(convert::convert_string_to::<bool>("notabool"), None);

    assert_eq!(convert::convert_string_to::<i8>("200"), None);
    assert_eq!(convert::convert_string_to::<u8>("-1"), None);
    assert_eq!(convert::convert_string_to::<i32>("12abc"), None);
    assert_eq!(convert::convert_string_to::<i32>("12 "), None);

    check_convert_roundtrip(IndexAlgoType::BKT, Some("BKT"));
    check_convert_roundtrip(IndexAlgoType::KDT, Some("KDT"));
    check_convert_roundtrip(IndexAlgoType::SPANN, Some("SPANN"));

    check_convert_roundtrip(VectorValueType::Float, Some("Float"));
    check_convert_roundtrip(VectorValueType::Int8, Some("Int8"));
    check_convert_roundtrip(VectorValueType::UInt8, Some("UInt8"));
    check_convert_roundtrip(VectorValueType::Int16, Some("Int16"));

    check_convert_roundtrip(DistCalcMethod::Cosine, Some("Cosine"));
    check_convert_roundtrip(DistCalcMethod::L2, Some("L2"));
    check_convert_roundtrip(DistCalcMethod::InnerProduct, Some("InnerProduct"));

    check_convert_roundtrip(QuantizerType::PQQuantizer, Some("PQQuantizer"));
    check_convert_roundtrip(QuantizerType::RaBitQQuantizer, Some("RaBitQQuantizer"));
    check_convert_roundtrip(VectorFileType::XVEC, Some("XVEC"));
    check_convert_roundtrip(TruthFileType::DEFAULT, Some("DEFAULT"));
    check_convert_roundtrip(Storage::TIKVIO, Some("TIKVIO"));
    check_convert_roundtrip(ErrorCode::PostingChecksumError, Some("Posting_ChecksumError"));
}

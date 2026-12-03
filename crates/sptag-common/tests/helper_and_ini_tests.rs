use approx::assert_relative_eq;
use sptag_common::{
    base64_decode, base64_decode_into, base64_encode, base64_encode_into, base64_encode_to_writer,
    capacity_for_decode, capacity_for_encode, convert, crc32_checksum, crc32_checksum_with_seed,
    str_utils, verify_crc32, Checksum, Crc32Checksum, DistCalcMethod, ErrorCode, IndexAlgoType,
    IniReader, QuantizerType, Storage, StringConvert, TruthFileType, VectorFileType,
    VectorValueType,
};

#[test]
fn test_to_lower_in_place() {
    let cases = [
        ("abc", "abc"),
        ("ABC", "abc"),
        ("abC", "abc"),
        ("Upper-Case", "upper-case"),
        ("123!-=aBc", "123!-=abc"),
    ];
    for (input, expected) in cases {
        let mut s = input.to_string();
        str_utils::to_lower_in_place(&mut s);
        assert_eq!(s, expected);
        assert_eq!(str_utils::to_lower(input), expected);
    }
}

#[test]
fn test_split_string() {
    let input = "seg1 seg2 seg3  seg4";
    let segs = str_utils::split_string(input, " ");
    assert_eq!(segs, vec!["seg1", "seg2", "seg3", "seg4"]);

    let multi_delim = str_utils::split_string("a,b;c,,;d", ",;");
    assert_eq!(multi_delim, vec!["a", "b", "c", "d"]);

    assert!(str_utils::split_string("   ", " ").is_empty());
}

#[test]
fn test_find_trimmed_segment() {
    let input = "\t Space   End    \r\n\t";
    let (start, end) = str_utils::find_trimmed_bounds(input, |c| c.is_ascii_whitespace());
    assert_eq!(start, 2);
    assert_eq!(end, 13);
    assert_eq!(
        str_utils::find_trimmed_segment(input, |c| c.is_ascii_whitespace()),
        "Space   End"
    );
    assert_eq!(
        str_utils::find_trimmed_segment("   \t\r\n ", |c| c.is_ascii_whitespace()),
        ""
    );
}

#[test]
fn test_starts_with_and_equal_ignore_case_and_replace_all() {
    assert!(str_utils::starts_with("Abcd", "A"));
    assert!(str_utils::starts_with("Abcd", "Ab"));
    assert!(str_utils::starts_with("Abcd", "Abc"));
    assert!(str_utils::starts_with("Abcd", "Abcd"));

    assert!(!str_utils::starts_with("Abcd", "a"));
    assert!(!str_utils::starts_with("Abcd", "F"));
    assert!(!str_utils::starts_with("Abcd", "AF"));
    assert!(!str_utils::starts_with("Abcd", "AbF"));
    assert!(!str_utils::starts_with("Abcd", "AbcF"));
    assert!(!str_utils::starts_with("Abcd", "Abcde"));

    assert!(str_utils::str_equal_ignore_case("Abcd", "Abcd"));
    assert!(str_utils::str_equal_ignore_case("Abcd", "abcd"));
    assert!(str_utils::str_equal_ignore_case("Abcd", "abCD"));
    assert!(str_utils::str_equal_ignore_case("Abcd-123", "abcd-123"));
    assert!(str_utils::str_equal_ignore_case(" ZZZ", " zzz"));

    assert!(!str_utils::str_equal_ignore_case("abcd", "abcd1"));
    assert!(!str_utils::str_equal_ignore_case("Abcd", " abcd"));
    assert!(!str_utils::str_equal_ignore_case("000", "OOO"));

    assert_eq!(
        str_utils::replace_all("foo_bar_foo", "foo", "baz"),
        "baz_bar_baz"
    );
    assert_eq!(str_utils::replace_all("unchanged", "", "x"), "unchanged");
}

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

    // Overflow & trailing garbage rejected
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

#[test]
fn test_ini_reader_load_and_case_insensitivity() {
    let dir = tempfile::tempdir().unwrap();
    let ini_path = dir.path().join("temp.ini");
    std::fs::write(
        &ini_path,
        "GlobalKey = global_val\n\
         [Common]\n\
         ; Semicolon comment\n\
         # Hash comment\n\
         \n\
         Param1=1\n\
         Param2=Exp=2\n\
         SpacedKey =  42  \n\
         BoolFlag = TrUe\n\
         Algo = spann\n",
    )
    .unwrap();

    let mut reader = IniReader::new();
    assert_eq!(reader.load_ini_file(&ini_path), Ok(()));

    assert!(reader.does_section_exist("Common"));
    assert!(reader.does_section_exist("COMMON"));
    assert!(reader.does_parameter_exist("Common", "Param1"));
    assert!(reader.does_parameter_exist("common", "PARAM2"));
    assert!(reader.does_parameter_exist("", "globalkey"));

    assert!(!reader.does_section_exist("NotExist"));
    assert!(!reader.does_parameter_exist("NotExist", "Param1"));
    assert!(!reader.does_parameter_exist("Common", "ParamNotExist"));

    assert_eq!(reader.get_parameter::<i32>("Common", "Param1", 0), 1);
    assert_eq!(reader.get_parameter::<i32>("Common", "SpacedKey", 0), 42);
    assert_eq!(reader.get_parameter::<i32>("Common", "ParamNotExist", 99), 99);

    assert_eq!(
        reader.get_parameter::<String>("Common", "Param2", String::new()),
        "Exp=2"
    );
    assert_eq!(
        reader.get_parameter::<String>("Common", "Param1", String::new()),
        "1"
    );
    assert_eq!(
        reader.get_parameter::<String>("Common", "ParamNotExist", String::new()),
        ""
    );
    assert!(reader.get_parameter::<bool>("common", "boolflag", false));
    assert_eq!(
        reader.get_parameter::<IndexAlgoType>("common", "algo", IndexAlgoType::Undefined),
        IndexAlgoType::SPANN
    );

    assert_eq!(reader.get_parameters("Common").len(), 5);
    assert!(reader.get_parameters("MissingSection").is_empty());

    reader.set_parameter("NewSec", "Threads", "16");
    assert_eq!(reader.get_parameter::<u32>("newsec", "threads", 1), 16);

    let saved_path = dir.path().join("saved.ini");
    reader.save_ini_file(&saved_path).unwrap();
    let mut reloaded = IniReader::new();
    reloaded.load_ini_file(&saved_path).unwrap();
    assert_eq!(reloaded.get_parameter::<u32>("NewSec", "Threads", 0), 16);
    assert_eq!(
        reloaded.get_parameter::<String>("Common", "Param2", String::new()),
        "Exp=2"
    );
}

#[test]
fn test_ini_reader_error_cases() {
    let mut r1 = IniReader::new();
    assert_eq!(
        r1.load_ini_str("[UnclosedSection\nKey=1\n"),
        Err(ErrorCode::ReadIniFailedParseSection)
    );

    let mut r2 = IniReader::new();
    assert_eq!(
        r2.load_ini_str("[   ]\nKey=1\n"),
        Err(ErrorCode::ReadIniFailedParseSection)
    );

    let mut r3 = IniReader::new();
    assert_eq!(
        r3.load_ini_str("[Sec]\nA=1\n[sec]\nB=2\n"),
        Err(ErrorCode::ReadIniDuplicatedSection)
    );

    let mut r4 = IniReader::new();
    assert_eq!(
        r4.load_ini_str("[Sec]\nNoEqualsHere\n"),
        Err(ErrorCode::ReadIniFailedParseParam)
    );

    let mut r5 = IniReader::new();
    assert_eq!(
        r5.load_ini_str("[Sec]\nKey=1\nKEY=2\n"),
        Err(ErrorCode::ReadIniDuplicatedParam)
    );
}

#[test]
fn test_base64_encode_decode() {
    let mut enc_buf = vec![0u8; 1024];
    let mut dec_buf = vec![0u8; 1024];

    for input_size in 0..128usize {
        let raw: Vec<u8> = (0..input_size).map(|i| (i * 7 + 3) as u8).collect();

        let enc_cap = capacity_for_encode(input_size);
        let enc_len = base64_encode_into(&raw, &mut enc_buf).unwrap();
        assert_eq!(enc_len, enc_cap);

        let encoded_str = base64_encode(&raw);
        assert_eq!(encoded_str.as_bytes(), &enc_buf[..enc_len]);

        let mut stream_out = Vec::new();
        let written = base64_encode_to_writer(&raw, &mut stream_out).unwrap();
        assert_eq!(written, enc_len);
        assert_eq!(stream_out, encoded_str.as_bytes());

        let dec_cap = capacity_for_decode(enc_len);
        let dec_len = base64_decode_into(&enc_buf[..enc_len], &mut dec_buf).unwrap();
        assert!(dec_cap >= dec_len);
        assert_eq!(&dec_buf[..dec_len], raw.as_slice());

        let decoded_vec = base64_decode(&encoded_str).unwrap();
        assert_eq!(decoded_vec, raw);
    }

    assert_eq!(base64_decode("abc"), Err(ErrorCode::FailedParseValue));
    assert_eq!(base64_decode("@@@@"), Err(ErrorCode::FailedParseValue));
}

#[test]
fn test_checksum_and_crc32() {
    let data1 = b"SPTAG posting header ";
    let data2 = b"and appended vector payload";
    let mut combined = data1.to_vec();
    combined.extend_from_slice(data2);

    // C++ SPTAG::COMMON::Checksum (XOR mode)
    let mut cs = Checksum::new();
    cs.initialize(false, 0, 0x5a);
    let c1 = cs.calc_checksum(data1);
    let c_appended = cs.append_checksum(c1, data2);
    let c_full = cs.calc_checksum(&combined);
    assert_eq!(c_appended, c_full);
    assert!(cs.validate_checksum(&combined, c_full));
    assert!(!cs.validate_checksum(&combined, c_full ^ 1));

    // Skip mode always validates true
    cs.initialize(true, 0, 0);
    assert!(cs.validate_checksum(&combined, c_full ^ 0xff));

    // IEEE CRC32 helpers
    let crc1 = crc32_checksum(data1);
    let crc_chained = crc32_checksum_with_seed(crc1, data2);
    let crc_full = crc32_checksum(&combined);
    assert_eq!(crc_chained, crc_full);
    assert!(verify_crc32(&combined, crc_full));
    assert!(!verify_crc32(&combined, crc_full.wrapping_add(1)));

    let mut crc_helper = Crc32Checksum::new();
    let expected = crc_helper.calc_checksum(&combined);
    assert!(crc_helper.validate_checksum(&combined, expected));
    crc_helper.initialize(true, 0);
    assert!(crc_helper.validate_checksum(&combined, 0));
}

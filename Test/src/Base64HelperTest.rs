use sptag::Core::{
    base64_decode, base64_decode_into, base64_encode, base64_encode_into, base64_encode_to_writer,
    capacity_for_decode, capacity_for_encode, ErrorCode,
};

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

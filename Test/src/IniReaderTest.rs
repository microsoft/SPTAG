use sptag::Core::{ErrorCode, IndexAlgoType, IniReader};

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

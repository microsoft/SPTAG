fn main() -> Result<(), Box<dyn std::error::Error>> {
    let proto_files = [
        "proto/errorpb.proto",
        "proto/metapb.proto",
        "proto/pdpb.proto",
        "proto/kvrpcpb.proto",
        "proto/tikvpb.proto",
    ];
    println!("cargo:rerun-if-changed=proto");
    for file in &proto_files {
        println!("cargo:rerun-if-changed={file}");
    }

    let fds = protox::compile(proto_files, ["proto"])?;
    tonic_build::configure()
        .build_server(true)
        .build_client(true)
        .compile_fds(fds)?;

    Ok(())
}

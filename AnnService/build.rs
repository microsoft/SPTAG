fn main() -> Result<(), Box<dyn std::error::Error>> {
    let proto_dir = "ThirdParty/kvproto/proto";
    let proto_files = [
        "ThirdParty/kvproto/proto/errorpb.proto",
        "ThirdParty/kvproto/proto/metapb.proto",
        "ThirdParty/kvproto/proto/pdpb.proto",
        "ThirdParty/kvproto/proto/kvrpcpb.proto",
        "ThirdParty/kvproto/proto/tikvpb.proto",
    ];
    println!("cargo:rerun-if-changed={proto_dir}");
    for file in &proto_files {
        println!("cargo:rerun-if-changed={file}");
    }

    let fds = protox::compile(proto_files, [proto_dir])?;
    tonic_build::configure()
        .build_server(true)
        .build_client(true)
        .compile_fds(fds)?;

    Ok(())
}

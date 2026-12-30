#[cfg(any(windows, target_os = "linux"))]
#[test]
#[ignore = "requires opaque handle import/export across two Vulkan processes"]
fn child_to_parent() {
    let status = std::process::Command::new(env!("CARGO_BIN_EXE_demo"))
        .arg("--ipc")
        .status()
        .unwrap();
    assert!(status.success());
}

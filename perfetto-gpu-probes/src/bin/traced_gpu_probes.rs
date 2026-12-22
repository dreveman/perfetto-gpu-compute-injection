fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().collect();
    std::process::ExitCode::from(perfetto_gpu_probes::run(&args) as u8)
}

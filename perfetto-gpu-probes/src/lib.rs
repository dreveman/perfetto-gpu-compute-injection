// Copyright (C) 2026 David Reveman.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Perfetto GPU Probes — global GPU counter polling service.
//!
//! This crate provides a standalone Perfetto producer that polls GPU metrics
//! (frequency, memory) and emits them as trace packets. It supports
//! NVIDIA GPUs via NVML and AMD GPUs via sysfs. Both backends register
//! independently, gated on hardware availability.

pub mod amd_poller;
pub mod amd_sysfs;
mod cupti_pmsampling;
mod cupti_pmsampling_sys;
mod file_output;
pub mod nvml;
pub mod nvml_poller;
pub mod poller;
pub mod protos;

use crate::poller::{GpuMetadata, InstanceStop, PollableGpu};
use clap::Parser;
use perfetto_sdk::data_source::{DataSource, DataSourceArgsBuilder};
use perfetto_sdk::pb_decoder::{PbDecoder, PbDecoderField};
use perfetto_sdk::producer::{Backends, Producer, ProducerInitArgsBuilder};
use perfetto_sdk_protos_gpu::protos::config::data_source_config::DataSourceConfigExtFieldNumber;
use perfetto_sdk_protos_gpu::protos::config::gpu::gpu_counter_config::GpuCounterConfigFieldNumber;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub static VERBOSE: AtomicBool = AtomicBool::new(false);

/// Whether to use PM sampling for the counters that support it.
pub(crate) static PM_SAMPLING: AtomicBool = AtomicBool::new(false);

/// Formats the `[SSS.mmm] file:line` prefix matching upstream Perfetto's
/// `LogMessage()` output format. Wall time modulo 1000 seconds.
#[doc(hidden)]
pub fn log_prefix(file: &str, line: u32) -> String {
    let ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u32;
    let t_sec = (ms / 1000) % 1000;
    let t_ms = ms % 1000;

    // Extract basename from file path.
    let basename = file.rsplit('/').next().unwrap_or(file);

    let line_str = format!("{}", line);
    // 24-char wide file:line column, right-aligned filename.
    let fname_max = 24usize.saturating_sub(line_str.len() + 1);
    let basename_display = if basename.len() <= fname_max {
        format!("{:>width$}", basename, width = fname_max)
    } else {
        basename[basename.len() - fname_max..].to_string()
    };

    format!("[{:03}.{:03}] {}:{}", t_sec, t_ms, basename_display, line)
}

/// Always-on informational log (like `PERFETTO_LOG`).
#[macro_export]
macro_rules! perfetto_log {
    ($($arg:tt)*) => {
        eprintln!("{} {}", $crate::log_prefix(file!(), line!()), format!($($arg)*));
    };
}

/// Always-on error log (like `PERFETTO_ELOG`).
#[macro_export]
macro_rules! perfetto_elog {
    ($($arg:tt)*) => {
        eprintln!("{} {}", $crate::log_prefix(file!(), line!()), format!($($arg)*));
    };
}

/// Debug log, only emitted when `--verbose` is passed (like `PERFETTO_DLOG`).
#[macro_export]
macro_rules! perfetto_dlog {
    ($($arg:tt)*) => {
        if $crate::VERBOSE.load(std::sync::atomic::Ordering::Relaxed) {
            eprintln!("{} {}", $crate::log_prefix(file!(), line!()), format!($($arg)*));
        }
    };
}

/// Perfetto GPU Probes — global GPU counter polling service.
#[derive(Parser)]
#[command(name = "traced_gpu_probes")]
struct Args {
    /// Poll interval in microseconds.
    #[arg(long, default_value_t = 100)]
    poll_interval_us: u64,

    /// Record directly to a new file instead of connecting to traced.
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// Stop a direct-to-file capture after this many milliseconds (otherwise wait for a signal).
    #[arg(long, requires = "output", value_parser = clap::value_parser!(u64).range(1..))]
    duration_ms: Option<u64>,

    /// Only probe the GPUs with these indices, as listed by nvidia-smi (repeat or comma-separate; default: all).
    #[arg(long, value_name = "INDEX", value_delimiter = ',')]
    gpu: Vec<u32>,

    /// Update GPU utilization at the poll interval on NVIDIA GPUs, using CUPTI PM sampling if available.
    #[arg(long)]
    pm_sampling: bool,

    /// Enable verbose logging.
    #[arg(long)]
    verbose: bool,
}

/// GPU indices to probe. Unset or empty means all GPUs.
static SELECTED_GPUS: OnceLock<Vec<u32>> = OnceLock::new();

/// Returns whether the GPU with the given index should be probed.
pub(crate) fn is_gpu_selected(index: u32) -> bool {
    SELECTED_GPUS
        .get()
        .is_none_or(|gpus| gpus.is_empty() || gpus.contains(&index))
}

// ---------------------------------------------------------------------------
// NVML statics
// ---------------------------------------------------------------------------

static NVML_DATA_SOURCE: OnceLock<DataSource> = OnceLock::new();
static NVML_INSTANCE_CONFIGS: LazyLock<Mutex<HashMap<u32, u64>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static NVML_INSTANCES: LazyLock<Mutex<HashMap<u32, Instance>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

// ---------------------------------------------------------------------------
// AMD statics
// ---------------------------------------------------------------------------

static AMD_DATA_SOURCE: OnceLock<DataSource> = OnceLock::new();
static AMD_INSTANCE_CONFIGS: LazyLock<Mutex<HashMap<u32, u64>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static AMD_INSTANCES: LazyLock<Mutex<HashMap<u32, Instance>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

// ---------------------------------------------------------------------------
// GPU info statics
// ---------------------------------------------------------------------------

static GPU_INFO_DATA_SOURCE: OnceLock<DataSource> = OnceLock::new();

/// Set to true after NVML is successfully initialized.
static NVML_AVAILABLE: AtomicBool = AtomicBool::new(false);

/// Parses `CounterPeriodNs` from the raw `DataSourceConfig` protobuf bytes.
fn parse_counter_period_ns(config: &[u8]) -> Option<u64> {
    const GPU_COUNTER_CONFIG_ID: u32 = DataSourceConfigExtFieldNumber::GpuCounterConfig as u32;
    const COUNTER_PERIOD_NS_ID: u32 = GpuCounterConfigFieldNumber::CounterPeriodNs as u32;

    for item in PbDecoder::new(config) {
        if let Ok((GPU_COUNTER_CONFIG_ID, PbDecoderField::Delimited(value))) = &item {
            for inner in PbDecoder::new(value) {
                if let Ok((COUNTER_PERIOD_NS_ID, PbDecoderField::Varint(v))) = &inner {
                    if *v > 0 {
                        return Some(*v);
                    }
                }
            }
        }
    }
    None
}

/// A running data source instance.
struct Instance {
    stop: Arc<InstanceStop>,
    thread: JoinHandle<()>,
}

/// Function pointer for backend-specific poll operation.
type PollFn = fn(&'static DataSource<'static>, u32, &InstanceStop, u64);

/// Registers a polled `gpu.counters.<suffix>` data source with the given
/// backend-specific statics and function pointers.
fn register_polled_data_source(
    ds_cell: &'static OnceLock<DataSource>,
    instance_configs: &'static LazyLock<Mutex<HashMap<u32, u64>>>,
    instances: &'static LazyLock<Mutex<HashMap<u32, Instance>>>,
    poll_fn: PollFn,
    default_poll_us: u64,
    ds_name: &str,
) -> &'static DataSource<'static> {
    ds_cell.get_or_init(|| {
        let data_source_args = DataSourceArgsBuilder::new()
            .will_notify_on_stop(true)
            .on_setup(|inst_id, config, _args| {
                if let Some(period_ns) = parse_counter_period_ns(config) {
                    perfetto_dlog!(
                        "CounterPeriodNs from config: {} (id={})",
                        period_ns,
                        inst_id
                    );
                    let poll_us = period_ns.div_ceil(1_000);
                    instance_configs
                        .lock()
                        .expect("mutex poisoned")
                        .insert(inst_id, poll_us);
                }
            })
            .on_start(move |inst_id, _| {
                perfetto_dlog!("StartDataSource(id={})", inst_id);
                let poll_us = instance_configs
                    .lock()
                    .expect("mutex poisoned")
                    .remove(&inst_id)
                    .unwrap_or(default_poll_us);
                let stop = Arc::new(InstanceStop::new());
                let ds = ds_cell.get().expect("data source not registered");
                let thread = std::thread::spawn({
                    let stop = Arc::clone(&stop);
                    move || poll_fn(ds, inst_id, &stop, poll_us)
                });
                instances
                    .lock()
                    .expect("mutex poisoned")
                    .insert(inst_id, Instance { stop, thread });
            })
            .on_stop(move |inst_id, args| {
                perfetto_log!("Producer stop (id={})", inst_id);
                let instance = instances.lock().expect("mutex poisoned").remove(&inst_id);
                if let Some(instance) = &instance {
                    instance.stop.signal();
                }
                let stop_guard = args.postpone();
                let ds = ds_cell.get().expect("data source not registered");
                std::thread::spawn(move || {
                    // Wait for the last samples.
                    if let Some(instance) = instance {
                        let _ = instance.thread.join();
                    }
                    let mut stop_guard = Some(stop_guard);
                    ds.trace(|ctx| {
                        if ctx.instance_index() != inst_id {
                            return;
                        }
                        let mut sg = stop_guard.take().map(Some);
                        ctx.flush(move || drop(sg.take()));
                    });
                });
            });

        let mut data_source = DataSource::new();
        data_source
            .register(ds_name, data_source_args.build())
            .expect("failed to register gpu probes data source");

        data_source
    })
}

/// Tries to initialize NVML and register the `gpu.counters.nv` data source.
/// Returns true if successful, false if NVML is unavailable.
fn try_register_nvml_data_source(poll_us: u64) -> bool {
    let ret = unsafe { nvml::nvmlInit_v2() };
    if ret != nvml::NVML_SUCCESS {
        perfetto_dlog!(
            "NVML not available (error {}), skipping gpu.counters.nv",
            ret
        );
        return false;
    }

    register_polled_data_source(
        &NVML_DATA_SOURCE,
        &NVML_INSTANCE_CONFIGS,
        &NVML_INSTANCES,
        nvml_poller::run_poll_loop,
        poll_us,
        "gpu.counters.nv",
    );
    NVML_AVAILABLE.store(true, Ordering::Relaxed);
    true
}

/// Tries to discover AMD GPUs and register the `gpu.counters.amd` data source.
/// Returns true if AMD GPUs were found, false otherwise.
fn try_register_amd_data_source(poll_us: u64) -> bool {
    let gpus = amd_sysfs::enumerate_amd_gpus();
    if gpus.is_empty() {
        perfetto_dlog!("No AMD GPUs found, skipping gpu.counters.amd");
        return false;
    }

    register_polled_data_source(
        &AMD_DATA_SOURCE,
        &AMD_INSTANCE_CONFIGS,
        &AMD_INSTANCES,
        amd_poller::run_poll_loop,
        poll_us,
        "gpu.counters.amd",
    );
    true
}

/// Collects GPU metadata from all available backends (NVML + AMD sysfs), along
/// with whether each GPU is selected.
fn collect_all_gpu_metadata() -> Vec<(GpuMetadata, bool)> {
    let mut metadata = Vec::new();

    if NVML_AVAILABLE.load(Ordering::Relaxed) {
        for gpu in nvml_poller::enumerate_gpus() {
            metadata.push((gpu.metadata(), is_gpu_selected(gpu.index())));
        }
    }

    for gpu in amd_sysfs::enumerate_amd_gpus() {
        metadata.push((gpu.metadata(), is_gpu_selected(gpu.index())));
    }

    metadata
}

/// Returns an error if a requested GPU index does not exist on any backend.
fn check_gpu_indices(requested: &[u32]) -> Result<(), String> {
    if requested.is_empty() {
        return Ok(());
    }
    let mut available: Vec<u32> = Vec::new();
    if NVML_AVAILABLE.load(Ordering::Relaxed) {
        available.extend(nvml_poller::enumerate_gpus().iter().map(|g| g.index()));
    }
    available.extend(amd_sysfs::enumerate_amd_gpus().iter().map(|g| g.index()));
    match requested.iter().find(|index| !available.contains(index)) {
        Some(index) => Err(format!("GPU {index} not found (available: {available:?})")),
        None => Ok(()),
    }
}

/// Registers the `linux.gpu_info` data source.
///
/// This is a one-shot data source: on start it enumerates all GPUs from all
/// backends and emits a single `GpuInfo` TracePacket with static metadata.
fn register_gpu_info_data_source() {
    GPU_INFO_DATA_SOURCE.get_or_init(|| {
        let data_source_args = DataSourceArgsBuilder::new()
            .on_start(|inst_id, _| {
                perfetto_dlog!("linux.gpu_info StartDataSource(id={})", inst_id);
                let metadata = collect_all_gpu_metadata();
                if metadata.is_empty() {
                    perfetto_dlog!("linux.gpu_info: no GPUs found");
                    return;
                }
                let ds = GPU_INFO_DATA_SOURCE
                    .get()
                    .expect("data source not registered");
                ds.trace(|ctx| {
                    if ctx.instance_index() != inst_id {
                        return;
                    }
                    poller::emit_gpu_info(ctx, &metadata);
                });
            })
            .build();

        let mut data_source = DataSource::new();
        data_source
            .register("linux.gpu_info", data_source_args)
            .expect("failed to register linux.gpu_info data source");

        data_source
    });
}

static SIGNALED: AtomicBool = AtomicBool::new(false);

fn install_signal_handlers() {
    SIGNALED.store(false, Ordering::SeqCst);
    unsafe {
        libc::signal(
            libc::SIGINT,
            signal_handler as *const () as libc::sighandler_t,
        );
        libc::signal(
            libc::SIGTERM,
            signal_handler as *const () as libc::sighandler_t,
        );
    }

    extern "C" fn signal_handler(_sig: libc::c_int) {
        SIGNALED.store(true, Ordering::SeqCst);
    }
}

fn wait_for_signal(duration: Option<Duration>) {
    let start = Instant::now();
    let interval = Duration::from_millis(50);
    while !SIGNALED.load(Ordering::SeqCst) {
        let wait = match duration {
            Some(duration) => duration.saturating_sub(start.elapsed()).min(interval),
            None => interval,
        };
        if wait.is_zero() {
            break;
        }
        std::thread::park_timeout(wait);
    }
}

/// Runs the GPU probes service. Blocks until interrupted.
///
/// This is the main entry point for the `traced_gpu_probes` binary.
/// It registers available data sources and either connects to the system
/// Perfetto service or records directly to a file using an in-process service.
///
/// # Arguments
///
/// - `args`: Command-line arguments (including the program name).
///
/// # Returns
///
/// Exit code: 0 on clean shutdown, 1 on error.
pub fn run(args: &[String]) -> i32 {
    let parsed = match Args::try_parse_from(args) {
        Ok(a) => a,
        Err(e) => {
            let _ = e.print();
            return if e.use_stderr() { 1 } else { 0 };
        }
    };
    VERBOSE.store(parsed.verbose, Ordering::Relaxed);
    PM_SAMPLING.store(parsed.pm_sampling, Ordering::Relaxed);

    match run_probes(parsed) {
        Ok(()) => 0,
        Err(error) => {
            perfetto_elog!("{error}");
            1
        }
    }
}

fn run_probes(parsed: Args) -> Result<(), Box<dyn std::error::Error>> {
    install_signal_handlers();
    SELECTED_GPUS.get_or_init(|| parsed.gpu.clone());
    let producer = ProducerInitArgsBuilder::new();
    let producer = if parsed.output.is_some() {
        producer
            .backends(Backends::IN_PROCESS)
            .machine_id(file_output::boot_machine_id()?)
    } else {
        producer.backends(Backends::SYSTEM)
    };
    Producer::init(producer.build());

    let mut sources = Vec::new();
    if try_register_nvml_data_source(parsed.poll_interval_us) {
        sources.push("gpu.counters.nv");
    }
    if try_register_amd_data_source(parsed.poll_interval_us) {
        sources.push("gpu.counters.amd");
    }
    check_gpu_indices(&parsed.gpu)?;
    register_gpu_info_data_source();
    let recording = if let Some(path) = parsed.output {
        if sources.is_empty() {
            return Err("No GPU probe backend available".into());
        }
        sources.push("linux.gpu_info");
        let session = file_output::start(&path, &sources)?;
        perfetto_log!("Recording GPU probes to {}", path.display());
        Some(session)
    } else {
        perfetto_log!("Starting traced_gpu_probes service");
        None
    };

    // Notify parent process that all data sources are registered, matching
    // upstream Perfetto's TRACED_PROBES_NOTIFY_FD protocol: write "1" to
    // the fd specified in the env var, then close it.
    if let Ok(fd_str) = std::env::var("TRACED_GPU_PROBES_NOTIFY_FD") {
        if let Ok(fd) = fd_str.parse::<i32>() {
            let ret = unsafe { libc::write(fd, b"1".as_ptr() as *const libc::c_void, 1) };
            if ret != 1 {
                perfetto_elog!("Failed to write to TRACED_GPU_PROBES_NOTIFY_FD");
            }
            unsafe {
                libc::close(fd);
            }
        }
    }

    wait_for_signal(parsed.duration_ms.map(Duration::from_millis));
    if let Some(mut session) = recording {
        session.stop_blocking();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gpu_argument() {
        let parse = |args: &[&str]| {
            Args::try_parse_from([&["traced_gpu_probes"], args].concat()).map(|a| a.gpu)
        };
        assert_eq!(parse(&[]).unwrap(), Vec::<u32>::new());
        assert_eq!(parse(&["--gpu", "0"]).unwrap(), vec![0]);
        assert_eq!(
            parse(&["--gpu", "0,2", "--gpu", "3"]).unwrap(),
            vec![0, 2, 3]
        );
        assert!(parse(&["--gpu", "GPU-0"]).is_err());
    }
}

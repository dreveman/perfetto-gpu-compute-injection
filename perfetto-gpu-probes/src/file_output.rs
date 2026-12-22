//! Standalone trace capture via Perfetto's in-process service.

use perfetto_sdk::{
    heap_buffer::HeapBuffer,
    pb_msg::{PbMsg, PbMsgWriter},
    protos::config::trace_config::{
        BufferConfigFillPolicy, TraceConfig, TraceConfigWriteFlushMode,
    },
    tracing_session::TracingSession,
};
use std::{error::Error, io, path::Path};

pub(crate) fn boot_machine_id() -> io::Result<u32> {
    let boot_id = std::fs::read_to_string("/proc/sys/kernel/random/boot_id")?;
    machine_id(boot_id.trim_end_matches('\n'))
}

fn machine_id(boot_id: &str) -> io::Result<u32> {
    if boot_id.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "empty boot ID"));
    }
    // Match both traced_relay's machine ID hint hashing and Kineto.
    let hash = boot_id.bytes().fold(0xcbf29ce484222325_u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
    }) as u32;
    Ok(if hash == 0 { 1 } else { hash })
}

pub(crate) fn start(path: &Path, sources: &[&str]) -> Result<TracingSession, Box<dyn Error>> {
    let path = std::path::absolute(path)?;
    let output_path = path.to_str().ok_or("Trace output path must be UTF-8")?;
    match path.symlink_metadata() {
        Ok(_) => return Err(format!("Trace output already exists: {}", path.display()).into()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }

    let writer = PbMsgWriter::new();
    let buffer = HeapBuffer::new(writer.stream_writer());
    let mut msg = PbMsg::new(&writer)?;
    {
        let mut cfg = TraceConfig { msg: &mut msg };
        // A nonzero machine ID otherwise won't match the host-only filter.
        cfg.set_trace_all_machines(true);
        // The service creates the file exclusively and drains the buffer while
        // the session is running. Flush producers before each drain, including
        // when a low-rate probe hasn't filled its current shared-memory chunk.
        cfg.set_write_into_file(true);
        cfg.set_output_path(output_path);
        cfg.set_file_write_period_ms(250);
        cfg.set_write_flush_mode(TraceConfigWriteFlushMode::WriteFlushEnabled);
        cfg.set_buffers(|buf| {
            buf.set_size_kb(4096);
            buf.set_fill_policy(BufferConfigFillPolicy::RingBuffer);
        });
        for &name in sources {
            cfg.set_data_sources(|ds| {
                ds.set_config(|cfg| {
                    cfg.set_name(name);
                });
            });
        }
    }
    msg.finalize();
    let mut encoded = vec![0; writer.stream_writer().get_written_size()];
    buffer.copy_into(&mut encoded);
    let mut session = TracingSession::in_process()?;
    session.setup(&encoded);
    session.start_blocking();
    // The Rust SDK has no setup-error callback. The service creates the file
    // before acknowledging startup, so don't announce readiness if it's absent.
    if !path.is_file() {
        return Err(format!("Perfetto did not create the trace file: {}", path.display()).into());
    }
    Ok(session)
}

#[cfg(test)]
mod tests {
    use super::{machine_id, start};
    use perfetto_sdk::{
        data_source::{DataSource, DataSourceArgs, TraceContext},
        producer::{Backends, Producer, ProducerInitArgsBuilder},
    };
    use std::{
        fs,
        sync::OnceLock,
        thread,
        time::{Duration, Instant},
    };

    #[test]
    fn boot_id_is_hashed_with_fnv1a_truncated_to_u32() {
        assert_eq!(machine_id("hello").unwrap(), 0x80aabd0b);
        assert!(machine_id("").is_err());
    }

    #[test]
    fn refuses_to_overwrite_an_existing_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("capture.pftrace");
        fs::write(&path, b"existing trace").unwrap();
        assert!(start(&path, &[]).is_err());
        assert_eq!(fs::read(&path).unwrap(), b"existing trace");
    }

    #[test]
    fn drains_to_disk_while_recording_and_preserves_early_packets() {
        const SOURCE: &str = "dev.perfetto.gpu_probes.file_output_test";
        const MARKER: &str = "gpu-probes-first-packet";
        const KIB: u64 = 1024;
        static SOURCE_INSTANCE: OnceLock<DataSource<'static>> = OnceLock::new();
        Producer::init(
            ProducerInitArgsBuilder::new()
                .backends(Backends::IN_PROCESS)
                .shmem_size_hint_kb(4096)
                .build(),
        );
        let source = SOURCE_INSTANCE.get_or_init(|| {
            let mut source = DataSource::new();
            source.register(SOURCE, DataSourceArgs::default()).unwrap();
            source
        });
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("capture.pftrace");
        let mut session = start(&path, &[SOURCE]).unwrap();
        let payload = "x".repeat(4096);
        for batch in 0..8 {
            let before = fs::metadata(&path).unwrap().len();
            source.trace(|ctx: &mut TraceContext| {
                for i in 0..192 {
                    ctx.add_packet(|packet| {
                        packet.set_track_descriptor(|desc| {
                            desc.set_uuid(batch * 192 + i + 1);
                            desc.set_name(if batch == 0 && i == 0 {
                                MARKER
                            } else {
                                &payload
                            });
                        });
                    });
                }
            });
            let deadline = Instant::now() + Duration::from_secs(5);
            while fs::metadata(&path).unwrap().len() < before + 512 * KIB {
                assert!(
                    Instant::now() < deadline,
                    "trace did not grow while recording batch {batch} (started at {before} bytes)"
                );
                thread::sleep(Duration::from_millis(25));
            }
        }
        assert!(fs::metadata(&path).unwrap().len() > 4 * KIB * KIB);
        session.stop_blocking();
        let trace = fs::read(path).unwrap();
        assert!(trace.windows(MARKER.len()).any(|w| w == MARKER.as_bytes()));
    }
}

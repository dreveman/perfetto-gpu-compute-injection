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

//! Runs `traced_gpu_probes` against the two stub GPUs, without GPU hardware.
#![cfg(all(target_os = "linux", feature = "stubs"))]

use std::path::Path;
use std::process::{Command, Output};

fn record(output: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_traced_gpu_probes"))
        .arg("--output")
        .arg(output)
        .args(["--poll-interval-us", "1000", "--duration-ms", "300"])
        .args(args)
        .output()
        .expect("failed to run traced_gpu_probes")
}

/// Records with the given arguments and returns whether each stub GPU is in the trace.
fn recorded_gpus(args: &[&str]) -> [bool; 2] {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("gpu.pftrace");
    let output = record(&path, args);
    assert!(output.status.success(), "{output:?}");
    let trace = std::fs::read(&path).unwrap();
    ["Stub GPU #0", "Stub GPU #1"].map(|name| {
        trace
            .windows(name.len())
            .any(|bytes| bytes == name.as_bytes())
    })
}

#[test]
fn records_all_gpus_by_default() {
    assert_eq!(recorded_gpus(&[]), [true, true]);
}

#[test]
fn records_only_selected_gpus() {
    assert_eq!(recorded_gpus(&["--gpu", "0"]), [true, false]);
    assert_eq!(recorded_gpus(&["--gpu", "1"]), [false, true]);
}

#[test]
fn pm_sampling_adds_updates() {
    let dir = tempfile::tempdir().unwrap();
    let size = |name: &str, args: &[&str]| {
        let path = dir.path().join(name);
        let output = record(&path, args);
        assert!(output.status.success(), "{output:?}");
        std::fs::metadata(&path).unwrap().len()
    };
    // The stub utilization is constant in NVML and changes in every PM sample.
    let nvml = size("nvml.pftrace", &["--gpu", "0"]);
    let pm_sampling = size("pm.pftrace", &["--gpu", "0", "--pm-sampling"]);
    assert!(pm_sampling > nvml + 1000, "{nvml} -> {pm_sampling} bytes");
}

#[test]
fn rejects_unknown_gpu() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("gpu.pftrace");
    let output = record(&path, &["--gpu", "7"]);
    assert!(!output.status.success());
    assert!(!path.exists());
}

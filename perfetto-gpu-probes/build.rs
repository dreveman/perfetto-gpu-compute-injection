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

fn main() {
    #[cfg(feature = "bindgen")]
    {
        let cuda_path =
            std::env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".to_string());
        let cuda_include = format!("{}/include", cuda_path);
        println!("cargo:rerun-if-changed=wrapper.h");
        println!("cargo:rerun-if-env-changed=CUDA_HOME");
        let bindings = bindgen::Builder::default()
            .header("wrapper.h")
            .clang_arg(format!("-I{}", cuda_include))
            .clang_arg("-x")
            .clang_arg("c++")
            .allowlist_function("cuInit")
            .allowlist_function("cuDeviceGet")
            .allowlist_function("cuDeviceGetCount")
            .allowlist_function("cuDeviceGetUuid_v2")
            .allowlist_function("cuptiGetResultString")
            .allowlist_function("cuptiGetTimestamp")
            .allowlist_function("cuptiProfilerInitialize")
            .allowlist_function("cuptiDeviceGetChipName")
            .allowlist_function("cuptiProfilerHost(Initialize|Deinitialize)")
            .allowlist_function("cuptiProfilerHost(ConfigAddMetrics|EvaluateToGpuValues)")
            .allowlist_function("cuptiProfilerHostGetConfigImage(Size)?")
            .allowlist_function("cuptiPmSampling.*")
            .allowlist_type("CUpti_PmSampling_.*")
            .generate_comments(false)
            .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
            .generate()
            .expect("Unable to generate bindings");
        bindings
            .write_to_file("src/cupti_pmsampling_sys/bindings.rs")
            .expect("Couldn't write bindings!");
    }

    #[cfg(feature = "stubs")]
    {
        cc::Build::new()
            .file("stubs.cpp")
            .cpp(true)
            .compile("nvml_stubs");
    }
}

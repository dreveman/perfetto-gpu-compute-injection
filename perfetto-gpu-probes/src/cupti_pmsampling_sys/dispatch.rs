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

//! Runtime dlsym dispatch for the CUDA driver API and CUPTI functions that PM
//! sampling needs, following `cupti_profiler_sys` in `perfetto-cuda-injection`.
//! Nothing is loaded unless PM sampling is enabled.

use std::os::raw::{c_char, c_int, c_uint, c_void};
use std::sync::OnceLock;

#[allow(unused_imports)]
pub use super::raw_bindings::*;

// ---------------------------------------------------------------------------
// dlopen / dlsym FFI
// ---------------------------------------------------------------------------

const RTLD_LAZY: c_int = 0x1;

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

// ---------------------------------------------------------------------------
// Library handles
// ---------------------------------------------------------------------------

static CUDA_HANDLE: OnceLock<usize> = OnceLock::new();
static CUPTI_HANDLE: OnceLock<usize> = OnceLock::new();

/// Returns a handle to `libcuda.so.1`, loading it on demand. Unlike the
/// injection library, this process has no host application that loaded it.
fn get_cuda_handle() -> *mut c_void {
    *CUDA_HANDLE.get_or_init(|| {
        let handle = unsafe { dlopen(c"libcuda.so.1".as_ptr(), RTLD_LAZY) };
        if handle.is_null() {
            crate::perfetto_elog!("could not load libcuda.so.1");
        }
        handle as usize
    }) as *mut c_void
}

/// Returns a handle to `libcupti.so`, loading it on demand.
///
/// Tries versioned names first (newest to oldest) to avoid picking up
/// a stale unversioned `libcupti.so` symlink that points to an old
/// CUDA toolkit version.
fn get_cupti_handle() -> *mut c_void {
    *CUPTI_HANDLE.get_or_init(|| {
        for name in [
            c"libcupti.so.13".as_ptr(),
            c"libcupti.so.12".as_ptr(),
            c"libcupti.so".as_ptr(),
        ] {
            let handle = unsafe { dlopen(name, RTLD_LAZY) };
            if !handle.is_null() {
                return handle as usize;
            }
        }
        crate::perfetto_elog!(
            "could not load libcupti.so; CUPTI may not be installed or not in the library search path"
        );
        0
    }) as *mut c_void
}

// ---------------------------------------------------------------------------
// Helper macros
// ---------------------------------------------------------------------------

macro_rules! dispatch_fn {
    (
        $lib_handle_fn:ident, $err_val:expr,
        $fn_name:ident ( $($arg_name:ident : $arg_ty:ty),* $(,)? ) -> $ret_ty:ty
    ) => {
        #[allow(non_snake_case)]
        #[allow(clippy::missing_safety_doc)]
        pub unsafe fn $fn_name ( $($arg_name: $arg_ty),* ) -> $ret_ty {
            static CACHE: OnceLock<Option<usize>> = OnceLock::new();
            let fp = *CACHE.get_or_init(|| {
                let handle = $lib_handle_fn();
                if handle.is_null() {
                    return None;
                }
                let sym = dlsym(
                    handle,
                    concat!(stringify!($fn_name), "\0").as_ptr() as *const c_char,
                );
                if sym.is_null() {
                    crate::perfetto_elog!(
                        "could not resolve symbol: {}",
                        stringify!($fn_name)
                    );
                    None
                } else {
                    Some(sym as usize)
                }
            });
            match fp {
                Some(addr) => {
                    let f: unsafe extern "C" fn($($arg_ty),*) -> $ret_ty =
                        std::mem::transmute(addr);
                    f($($arg_name),*)
                }
                None => $err_val,
            }
        }
    };
}

// ---------------------------------------------------------------------------
// Error constants
// ---------------------------------------------------------------------------

const CUDA_ERROR_UNKNOWN: CUresult = 999;
const CUPTI_ERROR_UNKNOWN: CUptiResult = 999;

// ---------------------------------------------------------------------------
// CUDA Driver API (from libcuda.so)
// ---------------------------------------------------------------------------

dispatch_fn!(
    get_cuda_handle,
    CUDA_ERROR_UNKNOWN,
    cuInit(Flags: c_uint) -> CUresult
);

dispatch_fn!(
    get_cuda_handle,
    CUDA_ERROR_UNKNOWN,
    cuDeviceGet(device: *mut CUdevice, ordinal: c_int) -> CUresult
);

dispatch_fn!(
    get_cuda_handle,
    CUDA_ERROR_UNKNOWN,
    cuDeviceGetCount(count: *mut c_int) -> CUresult
);

dispatch_fn!(
    get_cuda_handle,
    CUDA_ERROR_UNKNOWN,
    cuDeviceGetUuid_v2(uuid: *mut CUuuid, dev: CUdevice) -> CUresult
);

// ---------------------------------------------------------------------------
// CUPTI
// ---------------------------------------------------------------------------

dispatch_fn!(
    get_cupti_handle,
    CUPTI_ERROR_UNKNOWN,
    cuptiGetResultString(result: CUptiResult, str_: *mut *const c_char) -> CUptiResult
);

dispatch_fn!(
    get_cupti_handle,
    CUPTI_ERROR_UNKNOWN,
    cuptiGetTimestamp(timestamp: *mut u64) -> CUptiResult
);

dispatch_fn!(
    get_cupti_handle,
    CUPTI_ERROR_UNKNOWN,
    cuptiProfilerHostInitialize(pParams: *mut CUpti_Profiler_Host_Initialize_Params) -> CUptiResult
);

dispatch_fn!(
    get_cupti_handle,
    CUPTI_ERROR_UNKNOWN,
    cuptiProfilerHostDeinitialize(
        pParams: *mut CUpti_Profiler_Host_Deinitialize_Params,
    ) -> CUptiResult
);

dispatch_fn!(
    get_cupti_handle,
    CUPTI_ERROR_UNKNOWN,
    cuptiProfilerHostEvaluateToGpuValues(
        pParams: *mut CUpti_Profiler_Host_EvaluateToGpuValues_Params,
    ) -> CUptiResult
);

dispatch_fn!(
    get_cupti_handle,
    CUPTI_ERROR_UNKNOWN,
    cuptiProfilerHostConfigAddMetrics(
        pParams: *mut CUpti_Profiler_Host_ConfigAddMetrics_Params,
    ) -> CUptiResult
);

dispatch_fn!(
    get_cupti_handle,
    CUPTI_ERROR_UNKNOWN,
    cuptiProfilerHostGetConfigImageSize(
        pParams: *mut CUpti_Profiler_Host_GetConfigImageSize_Params,
    ) -> CUptiResult
);

dispatch_fn!(
    get_cupti_handle,
    CUPTI_ERROR_UNKNOWN,
    cuptiProfilerHostGetConfigImage(
        pParams: *mut CUpti_Profiler_Host_GetConfigImage_Params,
    ) -> CUptiResult
);

dispatch_fn!(
    get_cupti_handle,
    CUPTI_ERROR_UNKNOWN,
    cuptiProfilerInitialize(pParams: *mut CUpti_Profiler_Initialize_Params) -> CUptiResult
);

dispatch_fn!(
    get_cupti_handle,
    CUPTI_ERROR_UNKNOWN,
    cuptiDeviceGetChipName(pParams: *mut CUpti_Device_GetChipName_Params) -> CUptiResult
);

dispatch_fn!(
    get_cupti_handle,
    CUPTI_ERROR_UNKNOWN,
    cuptiPmSamplingSetConfig(pParams: *mut CUpti_PmSampling_SetConfig_Params) -> CUptiResult
);

dispatch_fn!(
    get_cupti_handle,
    CUPTI_ERROR_UNKNOWN,
    cuptiPmSamplingEnable(pParams: *mut CUpti_PmSampling_Enable_Params) -> CUptiResult
);

dispatch_fn!(
    get_cupti_handle,
    CUPTI_ERROR_UNKNOWN,
    cuptiPmSamplingDisable(pParams: *mut CUpti_PmSampling_Disable_Params) -> CUptiResult
);

dispatch_fn!(
    get_cupti_handle,
    CUPTI_ERROR_UNKNOWN,
    cuptiPmSamplingStart(pParams: *mut CUpti_PmSampling_Start_Params) -> CUptiResult
);

dispatch_fn!(
    get_cupti_handle,
    CUPTI_ERROR_UNKNOWN,
    cuptiPmSamplingStop(pParams: *mut CUpti_PmSampling_Stop_Params) -> CUptiResult
);

dispatch_fn!(
    get_cupti_handle,
    CUPTI_ERROR_UNKNOWN,
    cuptiPmSamplingDecodeData(pParams: *mut CUpti_PmSampling_DecodeData_Params) -> CUptiResult
);

dispatch_fn!(
    get_cupti_handle,
    CUPTI_ERROR_UNKNOWN,
    cuptiPmSamplingGetCounterAvailability(
        pParams: *mut CUpti_PmSampling_GetCounterAvailability_Params,
    ) -> CUptiResult
);

dispatch_fn!(
    get_cupti_handle,
    CUPTI_ERROR_UNKNOWN,
    cuptiPmSamplingGetCounterDataSize(
        pParams: *mut CUpti_PmSampling_GetCounterDataSize_Params,
    ) -> CUptiResult
);

dispatch_fn!(
    get_cupti_handle,
    CUPTI_ERROR_UNKNOWN,
    cuptiPmSamplingCounterDataImageInitialize(
        pParams: *mut CUpti_PmSampling_CounterDataImage_Initialize_Params,
    ) -> CUptiResult
);

dispatch_fn!(
    get_cupti_handle,
    CUPTI_ERROR_UNKNOWN,
    cuptiPmSamplingGetCounterDataInfo(
        pParams: *mut CUpti_PmSampling_GetCounterDataInfo_Params,
    ) -> CUptiResult
);

dispatch_fn!(
    get_cupti_handle,
    CUPTI_ERROR_UNKNOWN,
    cuptiPmSamplingCounterDataGetSampleInfo(
        pParams: *mut CUpti_PmSampling_CounterData_GetSampleInfo_Params,
    ) -> CUptiResult
);

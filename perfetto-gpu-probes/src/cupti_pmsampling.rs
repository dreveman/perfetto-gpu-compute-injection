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

//! GPU utilization measured by the GPU itself, with CUPTI PM sampling.
//!
//! NVML refreshes utilization only every 200 ms or so, however often it is
//! read. PM sampling records the share of time that the GPU was executing work
//! at a fixed interval, for all processes on the GPU.

use crate::cupti_pmsampling_sys::*;
use crate::poller::{trace_time_ns, UtilizationSample, UtilizationSampler};
use crate::{perfetto_dlog, perfetto_elog};
use std::ffi::CStr;
use std::os::raw::{c_char, c_int};
use std::ptr;

/// Same meaning as the utilization from NVML: the share of time that one or
/// more kernels were executing.
///
/// There is no metric with the meaning of NVML's memory utilization.
/// `dram__throughput` and `dram__cycles_active` are lower.
const METRIC: &CStr = c"gr__cycles_active.avg.pct_of_peak_sustained_elapsed";

/// Buffer for samples that haven't been drained yet.
const HARDWARE_BUFFER_SIZE: usize = 64 << 20;

/// Samples decoded at a time.
const MAX_DECODED_SAMPLES: u32 = 1024;

fn get_result_string(result: CUptiResult) -> String {
    let mut string: *const c_char = ptr::null();
    unsafe {
        cuptiGetResultString(result, &mut string);
        if string.is_null() {
            return format!("Unknown error {result}");
        }
        CStr::from_ptr(string).to_string_lossy().into_owned()
    }
}

macro_rules! check_cupti {
    ($res:expr) => {
        let res = $res;
        if res != CUptiResult_CUPTI_SUCCESS {
            perfetto_elog!("CUPTI Error: {} ({})", get_result_string(res), res);
            return Err(res);
        }
    };
}

macro_rules! struct_size_up_to {
    ($ty:ty, $field:tt : $field_ty:ty) => {
        core::mem::offset_of!($ty, $field) + core::mem::size_of::<$field_ty>()
    };
}

/// Returns the CUDA device index of the GPU with the given NVML UUID. CUDA
/// can number devices differently, for example with `CUDA_VISIBLE_DEVICES`.
fn cuda_device_index(gpu_uuid: &str) -> Option<usize> {
    let mut count: c_int = 0;
    if unsafe { cuInit(0) } != 0 || unsafe { cuDeviceGetCount(&mut count) } != 0 {
        perfetto_elog!("could not initialize CUDA");
        return None;
    }
    let index = (0..count).find(|ordinal| {
        let mut device: CUdevice = 0;
        let mut uuid = CUuuid { bytes: [0; 16] };
        unsafe {
            cuDeviceGet(&mut device, *ordinal) == 0
                && cuDeviceGetUuid_v2(&mut uuid, device) == 0
                && format_uuid(&uuid) == gpu_uuid
        }
    });
    if index.is_none() {
        perfetto_elog!("{gpu_uuid} is not visible to CUDA");
    }
    index.map(|index| index as usize)
}

/// Formats a CUDA device UUID like NVML does.
fn format_uuid(uuid: &CUuuid) -> String {
    let hex: String = uuid.bytes.iter().map(|b| format!("{b:02x}")).collect();
    let (a, b, c, d, e) = (
        &hex[..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..],
    );
    format!("GPU-{a}-{b}-{c}-{d}-{e}")
}

/// PM sampling of one GPU.
pub(crate) struct PmSampler {
    host: *mut CUpti_Profiler_Host_Object,
    sampler: *mut CUpti_PmSampling_Object,
    interval_ns: u64,
    counter_data_image: Vec<u8>,
    // CUPTI keeps pointers to these.
    counter_availability_image: Vec<u8>,
    config_image: Vec<u8>,
}

// SAFETY: Only one thread at a time uses the CUPTI objects.
unsafe impl Send for PmSampler {}

impl PmSampler {
    /// Starts to sample the GPU with the given NVML UUID. Returns `None` if
    /// that isn't possible, for example without CUPTI or permission.
    pub(crate) fn start(gpu_uuid: &str, interval_us: u64) -> Option<Self> {
        let device_index = cuda_device_index(gpu_uuid)?;
        // Dropping this releases what was acquired if a step fails.
        let mut sampler = Self {
            host: ptr::null_mut(),
            sampler: ptr::null_mut(),
            interval_ns: interval_us.saturating_mul(1_000),
            counter_data_image: Vec::new(),
            counter_availability_image: Vec::new(),
            config_image: Vec::new(),
        };
        sampler.setup_host(device_index).ok()?;
        sampler.setup_sampling(device_index).ok()?;
        Some(sampler)
    }

    /// Sets up the evaluation of the metric.
    fn setup_host(&mut self, device_index: usize) -> Result<(), CUptiResult> {
        let mut params: CUpti_Profiler_Initialize_Params = unsafe { std::mem::zeroed() };
        params.structSize =
            struct_size_up_to!(CUpti_Profiler_Initialize_Params, pPriv: *mut std::os::raw::c_void);
        check_cupti!(unsafe { cuptiProfilerInitialize(&mut params) });

        let mut params: CUpti_Device_GetChipName_Params = unsafe { std::mem::zeroed() };
        params.structSize =
            struct_size_up_to!(CUpti_Device_GetChipName_Params, pChipName: *const c_char);
        params.deviceIndex = device_index;
        check_cupti!(unsafe { cuptiDeviceGetChipName(&mut params) });
        let chip_name = params.pChipName;

        let mut params: CUpti_PmSampling_GetCounterAvailability_Params =
            unsafe { std::mem::zeroed() };
        params.structSize = struct_size_up_to!(CUpti_PmSampling_GetCounterAvailability_Params, pCounterAvailabilityImage: *mut u8);
        params.deviceIndex = device_index;
        check_cupti!(unsafe { cuptiPmSamplingGetCounterAvailability(&mut params) });
        self.counter_availability_image = vec![0; params.counterAvailabilityImageSize];
        params.pCounterAvailabilityImage = self.counter_availability_image.as_mut_ptr();
        check_cupti!(unsafe { cuptiPmSamplingGetCounterAvailability(&mut params) });

        let mut params: CUpti_Profiler_Host_Initialize_Params = unsafe { std::mem::zeroed() };
        params.structSize = struct_size_up_to!(CUpti_Profiler_Host_Initialize_Params, pHostObject: *mut CUpti_Profiler_Host_Object);
        params.profilerType = CUpti_ProfilerType_CUPTI_PROFILER_TYPE_PM_SAMPLING;
        params.pChipName = chip_name;
        params.pCounterAvailabilityImage = self.counter_availability_image.as_ptr();
        check_cupti!(unsafe { cuptiProfilerHostInitialize(&mut params) });
        self.host = params.pHostObject;

        let mut metric_names = [METRIC.as_ptr()];
        let mut params: CUpti_Profiler_Host_ConfigAddMetrics_Params = unsafe { std::mem::zeroed() };
        params.structSize =
            struct_size_up_to!(CUpti_Profiler_Host_ConfigAddMetrics_Params, numMetrics: usize);
        params.pHostObject = self.host;
        params.ppMetricNames = metric_names.as_mut_ptr();
        params.numMetrics = metric_names.len();
        check_cupti!(unsafe { cuptiProfilerHostConfigAddMetrics(&mut params) });

        let mut params: CUpti_Profiler_Host_GetConfigImageSize_Params =
            unsafe { std::mem::zeroed() };
        params.structSize = struct_size_up_to!(CUpti_Profiler_Host_GetConfigImageSize_Params, configImageSize: usize);
        params.pHostObject = self.host;
        check_cupti!(unsafe { cuptiProfilerHostGetConfigImageSize(&mut params) });
        self.config_image = vec![0; params.configImageSize];

        let mut params: CUpti_Profiler_Host_GetConfigImage_Params = unsafe { std::mem::zeroed() };
        params.structSize =
            struct_size_up_to!(CUpti_Profiler_Host_GetConfigImage_Params, pConfigImage: *mut u8);
        params.pHostObject = self.host;
        params.configImageSize = self.config_image.len();
        params.pConfigImage = self.config_image.as_mut_ptr();
        check_cupti!(unsafe { cuptiProfilerHostGetConfigImage(&mut params) });
        Ok(())
    }

    /// Reserves the performance counters of the GPU and starts to sample.
    fn setup_sampling(&mut self, device_index: usize) -> Result<(), CUptiResult> {
        let mut params: CUpti_PmSampling_Enable_Params = unsafe { std::mem::zeroed() };
        params.structSize = struct_size_up_to!(CUpti_PmSampling_Enable_Params, pPmSamplingObject: *mut CUpti_PmSampling_Object);
        params.deviceIndex = device_index;
        check_cupti!(unsafe { cuptiPmSamplingEnable(&mut params) });
        self.sampler = params.pPmSamplingObject;

        let mut params: CUpti_PmSampling_SetConfig_Params = unsafe { std::mem::zeroed() };
        params.structSize = struct_size_up_to!(CUpti_PmSampling_SetConfig_Params, hwBufferAppendMode: CUpti_PmSampling_HardwareBuffer_AppendMode);
        params.pPmSamplingObject = self.sampler;
        params.configSize = self.config_image.len();
        params.pConfig = self.config_image.as_ptr();
        params.hardwareBufferSize = HARDWARE_BUFFER_SIZE;
        params.samplingInterval = self.interval_ns;
        params.triggerMode =
            CUpti_PmSampling_TriggerMode_CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_TIME_INTERVAL;
        params.hwBufferAppendMode = CUpti_PmSampling_HardwareBuffer_AppendMode_CUPTI_PM_SAMPLING_HARDWARE_BUFFER_APPEND_MODE_KEEP_LATEST;
        check_cupti!(unsafe { cuptiPmSamplingSetConfig(&mut params) });

        let mut metric_names = [METRIC.as_ptr()];
        let mut params: CUpti_PmSampling_GetCounterDataSize_Params = unsafe { std::mem::zeroed() };
        params.structSize =
            struct_size_up_to!(CUpti_PmSampling_GetCounterDataSize_Params, counterDataSize: usize);
        params.pPmSamplingObject = self.sampler;
        params.pMetricNames = metric_names.as_mut_ptr();
        params.numMetrics = metric_names.len();
        params.maxSamples = MAX_DECODED_SAMPLES;
        check_cupti!(unsafe { cuptiPmSamplingGetCounterDataSize(&mut params) });
        self.counter_data_image = vec![0; params.counterDataSize];
        self.initialize_counter_data_image()?;

        let mut params: CUpti_PmSampling_Start_Params = unsafe { std::mem::zeroed() };
        params.structSize = struct_size_up_to!(CUpti_PmSampling_Start_Params, pPmSamplingObject: *mut CUpti_PmSampling_Object);
        params.pPmSamplingObject = self.sampler;
        check_cupti!(unsafe { cuptiPmSamplingStart(&mut params) });
        Ok(())
    }

    fn initialize_counter_data_image(&mut self) -> Result<(), CUptiResult> {
        let mut params: CUpti_PmSampling_CounterDataImage_Initialize_Params =
            unsafe { std::mem::zeroed() };
        params.structSize = struct_size_up_to!(CUpti_PmSampling_CounterDataImage_Initialize_Params, pCounterData: *mut u8);
        params.pPmSamplingObject = self.sampler;
        params.counterDataSize = self.counter_data_image.len();
        params.pCounterData = self.counter_data_image.as_mut_ptr();
        check_cupti!(unsafe { cuptiPmSamplingCounterDataImageInitialize(&mut params) });
        Ok(())
    }

    fn try_stop(&mut self) -> Result<(), CUptiResult> {
        let mut params: CUpti_PmSampling_Stop_Params = unsafe { std::mem::zeroed() };
        params.structSize = struct_size_up_to!(CUpti_PmSampling_Stop_Params, pPmSamplingObject: *mut CUpti_PmSampling_Object);
        params.pPmSamplingObject = self.sampler;
        check_cupti!(unsafe { cuptiPmSamplingStop(&mut params) });
        Ok(())
    }

    fn try_drain(&mut self) -> Result<Vec<UtilizationSample>, CUptiResult> {
        // CUPTI timestamps are in a different clock than the trace.
        let before = trace_time_ns();
        let mut cupti_time = 0u64;
        check_cupti!(unsafe { cuptiGetTimestamp(&mut cupti_time) });
        let trace_time = before + (trace_time_ns() - before) / 2;

        let mut samples = Vec::new();
        loop {
            let mut decode: CUpti_PmSampling_DecodeData_Params = unsafe { std::mem::zeroed() };
            decode.structSize =
                struct_size_up_to!(CUpti_PmSampling_DecodeData_Params, overflow: u8);
            decode.pPmSamplingObject = self.sampler;
            decode.pCounterDataImage = self.counter_data_image.as_mut_ptr();
            decode.counterDataImageSize = self.counter_data_image.len();
            check_cupti!(unsafe { cuptiPmSamplingDecodeData(&mut decode) });
            if decode.overflow != 0 {
                perfetto_elog!("GPU utilization samples were lost");
            }

            let mut info: CUpti_PmSampling_GetCounterDataInfo_Params =
                unsafe { std::mem::zeroed() };
            info.structSize = struct_size_up_to!(CUpti_PmSampling_GetCounterDataInfo_Params, numCompletedSamples: usize);
            info.pCounterDataImage = self.counter_data_image.as_ptr();
            info.counterDataImageSize = self.counter_data_image.len();
            check_cupti!(unsafe { cuptiPmSamplingGetCounterDataInfo(&mut info) });

            for index in 0..info.numCompletedSamples {
                let (end, percent) = self.read_sample(index)?;
                // Not `startTimestamp`, which isn't valid for the first sample.
                let start = end.wrapping_sub(self.interval_ns);
                samples.push(UtilizationSample {
                    start: trace_time.wrapping_add(start.wrapping_sub(cupti_time)),
                    percent,
                });
            }
            self.initialize_counter_data_image()?;
            if decode.decodeStopReason != CUpti_PmSampling_DecodeStopReason_CUPTI_PM_SAMPLING_DECODE_STOP_REASON_COUNTER_DATA_FULL {
                return Ok(samples);
            }
        }
    }

    /// Returns the end time and the value of a decoded sample.
    fn read_sample(&self, index: usize) -> Result<(u64, f64), CUptiResult> {
        let mut info: CUpti_PmSampling_CounterData_GetSampleInfo_Params =
            unsafe { std::mem::zeroed() };
        info.structSize = struct_size_up_to!(CUpti_PmSampling_CounterData_GetSampleInfo_Params, endTimestamp: u64);
        info.pPmSamplingObject = self.sampler;
        info.pCounterDataImage = self.counter_data_image.as_ptr();
        info.counterDataImageSize = self.counter_data_image.len();
        info.sampleIndex = index;
        check_cupti!(unsafe { cuptiPmSamplingCounterDataGetSampleInfo(&mut info) });

        let mut metric_names = [METRIC.as_ptr()];
        let mut percent = 0.0;
        let mut params: CUpti_Profiler_Host_EvaluateToGpuValues_Params =
            unsafe { std::mem::zeroed() };
        params.structSize = struct_size_up_to!(CUpti_Profiler_Host_EvaluateToGpuValues_Params, pMetricValues: *mut f64);
        params.pHostObject = self.host;
        params.pCounterDataImage = self.counter_data_image.as_ptr();
        params.counterDataImageSize = self.counter_data_image.len();
        params.rangeIndex = index;
        params.ppMetricNames = metric_names.as_mut_ptr();
        params.numMetrics = metric_names.len();
        params.pMetricValues = &mut percent;
        check_cupti!(unsafe { cuptiProfilerHostEvaluateToGpuValues(&mut params) });
        Ok((info.endTimestamp, percent))
    }
}

impl UtilizationSampler for PmSampler {
    fn stop(&mut self) -> bool {
        self.try_stop().is_ok()
    }

    fn drain(&mut self) -> Option<Vec<UtilizationSample>> {
        let samples = self.try_drain().ok()?;
        perfetto_dlog!("{} GPU utilization samples", samples.len());
        Some(samples)
    }
}

impl Drop for PmSampler {
    fn drop(&mut self) {
        if !self.sampler.is_null() {
            let mut params: CUpti_PmSampling_Disable_Params = unsafe { std::mem::zeroed() };
            params.structSize = struct_size_up_to!(CUpti_PmSampling_Disable_Params, pPmSamplingObject: *mut CUpti_PmSampling_Object);
            params.pPmSamplingObject = self.sampler;
            unsafe { cuptiPmSamplingDisable(&mut params) };
        }
        if !self.host.is_null() {
            let mut params: CUpti_Profiler_Host_Deinitialize_Params = unsafe { std::mem::zeroed() };
            params.structSize = struct_size_up_to!(CUpti_Profiler_Host_Deinitialize_Params, pHostObject: *mut CUpti_Profiler_Host_Object);
            params.pHostObject = self.host;
            unsafe { cuptiProfilerHostDeinitialize(&mut params) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_uuid_format_matches_nvml() {
        let uuid = CUuuid {
            bytes: std::array::from_fn(|i| (i as u8 * 0x11) as c_char),
        };
        assert_eq!(
            format_uuid(&uuid),
            "GPU-00112233-4455-6677-8899-aabbccddeeff"
        );
    }
}

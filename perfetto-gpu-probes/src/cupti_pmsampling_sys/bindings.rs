/* Bindings for PM sampling in the format of rust-bindgen: the items of
 * perfetto-cuda-injection's bindings.rs that it needs, and cupti_pmsampling.h
 * of CUDA 13.0. Regenerate with `--features bindgen`. */

pub type CUdevice_v1 = ::std::os::raw::c_int;
pub type CUdevice = CUdevice_v1;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUuuid_st {
    pub bytes: [::std::os::raw::c_char; 16usize],
}
#[test]
fn bindgen_test_layout_CUuuid_st() {
    const UNINIT: ::std::mem::MaybeUninit<CUuuid_st> = ::std::mem::MaybeUninit::uninit();
    let ptr = UNINIT.as_ptr();
    assert_eq!(
        ::std::mem::size_of::<CUuuid_st>(),
        16usize,
        concat!("Size of: ", stringify!(CUuuid_st))
    );
    assert_eq!(
        ::std::mem::align_of::<CUuuid_st>(),
        1usize,
        concat!("Alignment of ", stringify!(CUuuid_st))
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).bytes) as usize - ptr as usize },
        0usize,
        concat!(
            "Offset of field: ",
            stringify!(CUuuid_st),
            "::",
            stringify!(bytes)
        )
    );
}
pub type CUuuid = CUuuid_st;
pub const cudaError_enum_CUDA_SUCCESS: cudaError_enum = 0;
pub const cudaError_enum_CUDA_ERROR_INVALID_VALUE: cudaError_enum = 1;
pub const cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY: cudaError_enum = 2;
pub const cudaError_enum_CUDA_ERROR_NOT_INITIALIZED: cudaError_enum = 3;
pub const cudaError_enum_CUDA_ERROR_DEINITIALIZED: cudaError_enum = 4;
pub const cudaError_enum_CUDA_ERROR_PROFILER_DISABLED: cudaError_enum = 5;
pub const cudaError_enum_CUDA_ERROR_PROFILER_NOT_INITIALIZED: cudaError_enum = 6;
pub const cudaError_enum_CUDA_ERROR_PROFILER_ALREADY_STARTED: cudaError_enum = 7;
pub const cudaError_enum_CUDA_ERROR_PROFILER_ALREADY_STOPPED: cudaError_enum = 8;
pub const cudaError_enum_CUDA_ERROR_STUB_LIBRARY: cudaError_enum = 34;
pub const cudaError_enum_CUDA_ERROR_CALL_REQUIRES_NEWER_DRIVER: cudaError_enum = 36;
pub const cudaError_enum_CUDA_ERROR_DEVICE_UNAVAILABLE: cudaError_enum = 46;
pub const cudaError_enum_CUDA_ERROR_NO_DEVICE: cudaError_enum = 100;
pub const cudaError_enum_CUDA_ERROR_INVALID_DEVICE: cudaError_enum = 101;
pub const cudaError_enum_CUDA_ERROR_DEVICE_NOT_LICENSED: cudaError_enum = 102;
pub const cudaError_enum_CUDA_ERROR_INVALID_IMAGE: cudaError_enum = 200;
pub const cudaError_enum_CUDA_ERROR_INVALID_CONTEXT: cudaError_enum = 201;
pub const cudaError_enum_CUDA_ERROR_CONTEXT_ALREADY_CURRENT: cudaError_enum = 202;
pub const cudaError_enum_CUDA_ERROR_MAP_FAILED: cudaError_enum = 205;
pub const cudaError_enum_CUDA_ERROR_UNMAP_FAILED: cudaError_enum = 206;
pub const cudaError_enum_CUDA_ERROR_ARRAY_IS_MAPPED: cudaError_enum = 207;
pub const cudaError_enum_CUDA_ERROR_ALREADY_MAPPED: cudaError_enum = 208;
pub const cudaError_enum_CUDA_ERROR_NO_BINARY_FOR_GPU: cudaError_enum = 209;
pub const cudaError_enum_CUDA_ERROR_ALREADY_ACQUIRED: cudaError_enum = 210;
pub const cudaError_enum_CUDA_ERROR_NOT_MAPPED: cudaError_enum = 211;
pub const cudaError_enum_CUDA_ERROR_NOT_MAPPED_AS_ARRAY: cudaError_enum = 212;
pub const cudaError_enum_CUDA_ERROR_NOT_MAPPED_AS_POINTER: cudaError_enum = 213;
pub const cudaError_enum_CUDA_ERROR_ECC_UNCORRECTABLE: cudaError_enum = 214;
pub const cudaError_enum_CUDA_ERROR_UNSUPPORTED_LIMIT: cudaError_enum = 215;
pub const cudaError_enum_CUDA_ERROR_CONTEXT_ALREADY_IN_USE: cudaError_enum = 216;
pub const cudaError_enum_CUDA_ERROR_PEER_ACCESS_UNSUPPORTED: cudaError_enum = 217;
pub const cudaError_enum_CUDA_ERROR_INVALID_PTX: cudaError_enum = 218;
pub const cudaError_enum_CUDA_ERROR_INVALID_GRAPHICS_CONTEXT: cudaError_enum = 219;
pub const cudaError_enum_CUDA_ERROR_NVLINK_UNCORRECTABLE: cudaError_enum = 220;
pub const cudaError_enum_CUDA_ERROR_JIT_COMPILER_NOT_FOUND: cudaError_enum = 221;
pub const cudaError_enum_CUDA_ERROR_UNSUPPORTED_PTX_VERSION: cudaError_enum = 222;
pub const cudaError_enum_CUDA_ERROR_JIT_COMPILATION_DISABLED: cudaError_enum = 223;
pub const cudaError_enum_CUDA_ERROR_UNSUPPORTED_EXEC_AFFINITY: cudaError_enum = 224;
pub const cudaError_enum_CUDA_ERROR_UNSUPPORTED_DEVSIDE_SYNC: cudaError_enum = 225;
pub const cudaError_enum_CUDA_ERROR_CONTAINED: cudaError_enum = 226;
pub const cudaError_enum_CUDA_ERROR_INVALID_SOURCE: cudaError_enum = 300;
pub const cudaError_enum_CUDA_ERROR_FILE_NOT_FOUND: cudaError_enum = 301;
pub const cudaError_enum_CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND: cudaError_enum = 302;
pub const cudaError_enum_CUDA_ERROR_SHARED_OBJECT_INIT_FAILED: cudaError_enum = 303;
pub const cudaError_enum_CUDA_ERROR_OPERATING_SYSTEM: cudaError_enum = 304;
pub const cudaError_enum_CUDA_ERROR_INVALID_HANDLE: cudaError_enum = 400;
pub const cudaError_enum_CUDA_ERROR_ILLEGAL_STATE: cudaError_enum = 401;
pub const cudaError_enum_CUDA_ERROR_LOSSY_QUERY: cudaError_enum = 402;
pub const cudaError_enum_CUDA_ERROR_NOT_FOUND: cudaError_enum = 500;
pub const cudaError_enum_CUDA_ERROR_NOT_READY: cudaError_enum = 600;
pub const cudaError_enum_CUDA_ERROR_ILLEGAL_ADDRESS: cudaError_enum = 700;
pub const cudaError_enum_CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES: cudaError_enum = 701;
pub const cudaError_enum_CUDA_ERROR_LAUNCH_TIMEOUT: cudaError_enum = 702;
pub const cudaError_enum_CUDA_ERROR_LAUNCH_INCOMPATIBLE_TEXTURING: cudaError_enum = 703;
pub const cudaError_enum_CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED: cudaError_enum = 704;
pub const cudaError_enum_CUDA_ERROR_PEER_ACCESS_NOT_ENABLED: cudaError_enum = 705;
pub const cudaError_enum_CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE: cudaError_enum = 708;
pub const cudaError_enum_CUDA_ERROR_CONTEXT_IS_DESTROYED: cudaError_enum = 709;
pub const cudaError_enum_CUDA_ERROR_ASSERT: cudaError_enum = 710;
pub const cudaError_enum_CUDA_ERROR_TOO_MANY_PEERS: cudaError_enum = 711;
pub const cudaError_enum_CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED: cudaError_enum = 712;
pub const cudaError_enum_CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED: cudaError_enum = 713;
pub const cudaError_enum_CUDA_ERROR_HARDWARE_STACK_ERROR: cudaError_enum = 714;
pub const cudaError_enum_CUDA_ERROR_ILLEGAL_INSTRUCTION: cudaError_enum = 715;
pub const cudaError_enum_CUDA_ERROR_MISALIGNED_ADDRESS: cudaError_enum = 716;
pub const cudaError_enum_CUDA_ERROR_INVALID_ADDRESS_SPACE: cudaError_enum = 717;
pub const cudaError_enum_CUDA_ERROR_INVALID_PC: cudaError_enum = 718;
pub const cudaError_enum_CUDA_ERROR_LAUNCH_FAILED: cudaError_enum = 719;
pub const cudaError_enum_CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE: cudaError_enum = 720;
pub const cudaError_enum_CUDA_ERROR_TENSOR_MEMORY_LEAK: cudaError_enum = 721;
pub const cudaError_enum_CUDA_ERROR_NOT_PERMITTED: cudaError_enum = 800;
pub const cudaError_enum_CUDA_ERROR_NOT_SUPPORTED: cudaError_enum = 801;
pub const cudaError_enum_CUDA_ERROR_SYSTEM_NOT_READY: cudaError_enum = 802;
pub const cudaError_enum_CUDA_ERROR_SYSTEM_DRIVER_MISMATCH: cudaError_enum = 803;
pub const cudaError_enum_CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE: cudaError_enum = 804;
pub const cudaError_enum_CUDA_ERROR_MPS_CONNECTION_FAILED: cudaError_enum = 805;
pub const cudaError_enum_CUDA_ERROR_MPS_RPC_FAILURE: cudaError_enum = 806;
pub const cudaError_enum_CUDA_ERROR_MPS_SERVER_NOT_READY: cudaError_enum = 807;
pub const cudaError_enum_CUDA_ERROR_MPS_MAX_CLIENTS_REACHED: cudaError_enum = 808;
pub const cudaError_enum_CUDA_ERROR_MPS_MAX_CONNECTIONS_REACHED: cudaError_enum = 809;
pub const cudaError_enum_CUDA_ERROR_MPS_CLIENT_TERMINATED: cudaError_enum = 810;
pub const cudaError_enum_CUDA_ERROR_CDP_NOT_SUPPORTED: cudaError_enum = 811;
pub const cudaError_enum_CUDA_ERROR_CDP_VERSION_MISMATCH: cudaError_enum = 812;
pub const cudaError_enum_CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED: cudaError_enum = 900;
pub const cudaError_enum_CUDA_ERROR_STREAM_CAPTURE_INVALIDATED: cudaError_enum = 901;
pub const cudaError_enum_CUDA_ERROR_STREAM_CAPTURE_MERGE: cudaError_enum = 902;
pub const cudaError_enum_CUDA_ERROR_STREAM_CAPTURE_UNMATCHED: cudaError_enum = 903;
pub const cudaError_enum_CUDA_ERROR_STREAM_CAPTURE_UNJOINED: cudaError_enum = 904;
pub const cudaError_enum_CUDA_ERROR_STREAM_CAPTURE_ISOLATION: cudaError_enum = 905;
pub const cudaError_enum_CUDA_ERROR_STREAM_CAPTURE_IMPLICIT: cudaError_enum = 906;
pub const cudaError_enum_CUDA_ERROR_CAPTURED_EVENT: cudaError_enum = 907;
pub const cudaError_enum_CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD: cudaError_enum = 908;
pub const cudaError_enum_CUDA_ERROR_TIMEOUT: cudaError_enum = 909;
pub const cudaError_enum_CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE: cudaError_enum = 910;
pub const cudaError_enum_CUDA_ERROR_EXTERNAL_DEVICE: cudaError_enum = 911;
pub const cudaError_enum_CUDA_ERROR_INVALID_CLUSTER_SIZE: cudaError_enum = 912;
pub const cudaError_enum_CUDA_ERROR_FUNCTION_NOT_LOADED: cudaError_enum = 913;
pub const cudaError_enum_CUDA_ERROR_INVALID_RESOURCE_TYPE: cudaError_enum = 914;
pub const cudaError_enum_CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION: cudaError_enum = 915;
pub const cudaError_enum_CUDA_ERROR_KEY_ROTATION: cudaError_enum = 916;
pub const cudaError_enum_CUDA_ERROR_STREAM_DETACHED: cudaError_enum = 917;
pub const cudaError_enum_CUDA_ERROR_UNKNOWN: cudaError_enum = 999;
pub type cudaError_enum = ::std::os::raw::c_uint;
pub use self::cudaError_enum as CUresult;
extern "C" {
    pub fn cuInit(Flags: ::std::os::raw::c_uint) -> CUresult;
}
extern "C" {
    pub fn cuDeviceGet(device: *mut CUdevice, ordinal: ::std::os::raw::c_int) -> CUresult;
}
extern "C" {
    pub fn cuDeviceGetCount(count: *mut ::std::os::raw::c_int) -> CUresult;
}
extern "C" {
    pub fn cuDeviceGetUuid_v2(uuid: *mut CUuuid, dev: CUdevice) -> CUresult;
}
pub const CUptiResult_CUPTI_SUCCESS: CUptiResult = 0;
pub const CUptiResult_CUPTI_ERROR_INVALID_PARAMETER: CUptiResult = 1;
pub const CUptiResult_CUPTI_ERROR_INVALID_DEVICE: CUptiResult = 2;
pub const CUptiResult_CUPTI_ERROR_INVALID_CONTEXT: CUptiResult = 3;
pub const CUptiResult_CUPTI_ERROR_INVALID_EVENT_DOMAIN_ID: CUptiResult = 4;
pub const CUptiResult_CUPTI_ERROR_INVALID_EVENT_ID: CUptiResult = 5;
pub const CUptiResult_CUPTI_ERROR_INVALID_EVENT_NAME: CUptiResult = 6;
pub const CUptiResult_CUPTI_ERROR_INVALID_OPERATION: CUptiResult = 7;
pub const CUptiResult_CUPTI_ERROR_OUT_OF_MEMORY: CUptiResult = 8;
pub const CUptiResult_CUPTI_ERROR_HARDWARE: CUptiResult = 9;
pub const CUptiResult_CUPTI_ERROR_PARAMETER_SIZE_NOT_SUFFICIENT: CUptiResult = 10;
pub const CUptiResult_CUPTI_ERROR_API_NOT_IMPLEMENTED: CUptiResult = 11;
pub const CUptiResult_CUPTI_ERROR_MAX_LIMIT_REACHED: CUptiResult = 12;
pub const CUptiResult_CUPTI_ERROR_NOT_READY: CUptiResult = 13;
pub const CUptiResult_CUPTI_ERROR_NOT_COMPATIBLE: CUptiResult = 14;
pub const CUptiResult_CUPTI_ERROR_NOT_INITIALIZED: CUptiResult = 15;
pub const CUptiResult_CUPTI_ERROR_INVALID_METRIC_ID: CUptiResult = 16;
pub const CUptiResult_CUPTI_ERROR_INVALID_METRIC_NAME: CUptiResult = 17;
pub const CUptiResult_CUPTI_ERROR_QUEUE_EMPTY: CUptiResult = 18;
pub const CUptiResult_CUPTI_ERROR_INVALID_HANDLE: CUptiResult = 19;
pub const CUptiResult_CUPTI_ERROR_INVALID_STREAM: CUptiResult = 20;
pub const CUptiResult_CUPTI_ERROR_INVALID_KIND: CUptiResult = 21;
pub const CUptiResult_CUPTI_ERROR_INVALID_EVENT_VALUE: CUptiResult = 22;
pub const CUptiResult_CUPTI_ERROR_DISABLED: CUptiResult = 23;
pub const CUptiResult_CUPTI_ERROR_INVALID_MODULE: CUptiResult = 24;
pub const CUptiResult_CUPTI_ERROR_INVALID_METRIC_VALUE: CUptiResult = 25;
pub const CUptiResult_CUPTI_ERROR_HARDWARE_BUSY: CUptiResult = 26;
pub const CUptiResult_CUPTI_ERROR_NOT_SUPPORTED: CUptiResult = 27;
pub const CUptiResult_CUPTI_ERROR_UM_PROFILING_NOT_SUPPORTED: CUptiResult = 28;
pub const CUptiResult_CUPTI_ERROR_UM_PROFILING_NOT_SUPPORTED_ON_DEVICE: CUptiResult = 29;
pub const CUptiResult_CUPTI_ERROR_UM_PROFILING_NOT_SUPPORTED_ON_NON_P2P_DEVICES: CUptiResult = 30;
pub const CUptiResult_CUPTI_ERROR_UM_PROFILING_NOT_SUPPORTED_WITH_MPS: CUptiResult = 31;
pub const CUptiResult_CUPTI_ERROR_CDP_TRACING_NOT_SUPPORTED: CUptiResult = 32;
pub const CUptiResult_CUPTI_ERROR_VIRTUALIZED_DEVICE_NOT_SUPPORTED: CUptiResult = 33;
pub const CUptiResult_CUPTI_ERROR_CUDA_COMPILER_NOT_COMPATIBLE: CUptiResult = 34;
pub const CUptiResult_CUPTI_ERROR_INSUFFICIENT_PRIVILEGES: CUptiResult = 35;
pub const CUptiResult_CUPTI_ERROR_OLD_PROFILER_API_INITIALIZED: CUptiResult = 36;
pub const CUptiResult_CUPTI_ERROR_OPENACC_UNDEFINED_ROUTINE: CUptiResult = 37;
pub const CUptiResult_CUPTI_ERROR_LEGACY_PROFILER_NOT_SUPPORTED: CUptiResult = 38;
pub const CUptiResult_CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED: CUptiResult = 39;
pub const CUptiResult_CUPTI_ERROR_VIRTUALIZED_DEVICE_INSUFFICIENT_PRIVILEGES: CUptiResult = 40;
pub const CUptiResult_CUPTI_ERROR_CONFIDENTIAL_COMPUTING_NOT_SUPPORTED: CUptiResult = 41;
pub const CUptiResult_CUPTI_ERROR_CMP_DEVICE_NOT_SUPPORTED: CUptiResult = 42;
pub const CUptiResult_CUPTI_ERROR_MIG_DEVICE_NOT_SUPPORTED: CUptiResult = 43;
pub const CUptiResult_CUPTI_ERROR_SLI_DEVICE_NOT_SUPPORTED: CUptiResult = 44;
pub const CUptiResult_CUPTI_ERROR_WSL_DEVICE_NOT_SUPPORTED: CUptiResult = 45;
pub const CUptiResult_CUPTI_ERROR_INVALID_CHIP_NAME: CUptiResult = 46;
pub const CUptiResult_CUPTI_ERROR_HES_TRACE_NOT_SUPPORTED_ON_MPS: CUptiResult = 47;
pub const CUptiResult_CUPTI_ERROR_UNKNOWN: CUptiResult = 999;
pub const CUptiResult_CUPTI_ERROR_FORCE_INT: CUptiResult = 2147483647;
pub type CUptiResult = ::std::os::raw::c_uint;
extern "C" {
    pub fn cuptiGetResultString(
        result: CUptiResult,
        str_: *mut *const ::std::os::raw::c_char,
    ) -> CUptiResult;
}
extern "C" {
    pub fn cuptiGetTimestamp(timestamp: *mut u64) -> CUptiResult;
}
pub const CUpti_ProfilerType_CUPTI_PROFILER_TYPE_RANGE_PROFILER: CUpti_ProfilerType = 0;
pub const CUpti_ProfilerType_CUPTI_PROFILER_TYPE_PM_SAMPLING: CUpti_ProfilerType = 1;
pub const CUpti_ProfilerType_CUPTI_PROFILER_TYPE_PROFILER_INVALID: CUpti_ProfilerType = 2;
pub type CUpti_ProfilerType = ::std::os::raw::c_uint;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_Host_Object {
    _unused: [u8; 0],
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_Host_Initialize_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub profilerType: CUpti_ProfilerType,
    pub pChipName: *const ::std::os::raw::c_char,
    pub pCounterAvailabilityImage: *const u8,
    pub pHostObject: *mut CUpti_Profiler_Host_Object,
}
#[test]
fn bindgen_test_layout_CUpti_Profiler_Host_Initialize_Params() {
    const UNINIT: ::std::mem::MaybeUninit<CUpti_Profiler_Host_Initialize_Params> =
        ::std::mem::MaybeUninit::uninit();
    let ptr = UNINIT.as_ptr();
    assert_eq!(
        ::std::mem::size_of::<CUpti_Profiler_Host_Initialize_Params>(),
        48usize,
        concat!(
            "Size of: ",
            stringify!(CUpti_Profiler_Host_Initialize_Params)
        )
    );
    assert_eq!(
        ::std::mem::align_of::<CUpti_Profiler_Host_Initialize_Params>(),
        8usize,
        concat!(
            "Alignment of ",
            stringify!(CUpti_Profiler_Host_Initialize_Params)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).structSize) as usize - ptr as usize },
        0usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_Initialize_Params),
            "::",
            stringify!(structSize)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pPriv) as usize - ptr as usize },
        8usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_Initialize_Params),
            "::",
            stringify!(pPriv)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).profilerType) as usize - ptr as usize },
        16usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_Initialize_Params),
            "::",
            stringify!(profilerType)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pChipName) as usize - ptr as usize },
        24usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_Initialize_Params),
            "::",
            stringify!(pChipName)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pCounterAvailabilityImage) as usize - ptr as usize },
        32usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_Initialize_Params),
            "::",
            stringify!(pCounterAvailabilityImage)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pHostObject) as usize - ptr as usize },
        40usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_Initialize_Params),
            "::",
            stringify!(pHostObject)
        )
    );
}
extern "C" {
    pub fn cuptiProfilerHostInitialize(
        pParams: *mut CUpti_Profiler_Host_Initialize_Params,
    ) -> CUptiResult;
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_Host_Deinitialize_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pHostObject: *mut CUpti_Profiler_Host_Object,
}
#[test]
fn bindgen_test_layout_CUpti_Profiler_Host_Deinitialize_Params() {
    const UNINIT: ::std::mem::MaybeUninit<CUpti_Profiler_Host_Deinitialize_Params> =
        ::std::mem::MaybeUninit::uninit();
    let ptr = UNINIT.as_ptr();
    assert_eq!(
        ::std::mem::size_of::<CUpti_Profiler_Host_Deinitialize_Params>(),
        24usize,
        concat!(
            "Size of: ",
            stringify!(CUpti_Profiler_Host_Deinitialize_Params)
        )
    );
    assert_eq!(
        ::std::mem::align_of::<CUpti_Profiler_Host_Deinitialize_Params>(),
        8usize,
        concat!(
            "Alignment of ",
            stringify!(CUpti_Profiler_Host_Deinitialize_Params)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).structSize) as usize - ptr as usize },
        0usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_Deinitialize_Params),
            "::",
            stringify!(structSize)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pPriv) as usize - ptr as usize },
        8usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_Deinitialize_Params),
            "::",
            stringify!(pPriv)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pHostObject) as usize - ptr as usize },
        16usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_Deinitialize_Params),
            "::",
            stringify!(pHostObject)
        )
    );
}
extern "C" {
    pub fn cuptiProfilerHostDeinitialize(
        pParams: *mut CUpti_Profiler_Host_Deinitialize_Params,
    ) -> CUptiResult;
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_Host_EvaluateToGpuValues_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pHostObject: *mut CUpti_Profiler_Host_Object,
    pub pCounterDataImage: *const u8,
    pub counterDataImageSize: usize,
    pub rangeIndex: usize,
    pub ppMetricNames: *mut *const ::std::os::raw::c_char,
    pub numMetrics: usize,
    pub pMetricValues: *mut f64,
}
#[test]
fn bindgen_test_layout_CUpti_Profiler_Host_EvaluateToGpuValues_Params() {
    const UNINIT: ::std::mem::MaybeUninit<CUpti_Profiler_Host_EvaluateToGpuValues_Params> =
        ::std::mem::MaybeUninit::uninit();
    let ptr = UNINIT.as_ptr();
    assert_eq!(
        ::std::mem::size_of::<CUpti_Profiler_Host_EvaluateToGpuValues_Params>(),
        72usize,
        concat!(
            "Size of: ",
            stringify!(CUpti_Profiler_Host_EvaluateToGpuValues_Params)
        )
    );
    assert_eq!(
        ::std::mem::align_of::<CUpti_Profiler_Host_EvaluateToGpuValues_Params>(),
        8usize,
        concat!(
            "Alignment of ",
            stringify!(CUpti_Profiler_Host_EvaluateToGpuValues_Params)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).structSize) as usize - ptr as usize },
        0usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_EvaluateToGpuValues_Params),
            "::",
            stringify!(structSize)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pPriv) as usize - ptr as usize },
        8usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_EvaluateToGpuValues_Params),
            "::",
            stringify!(pPriv)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pHostObject) as usize - ptr as usize },
        16usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_EvaluateToGpuValues_Params),
            "::",
            stringify!(pHostObject)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pCounterDataImage) as usize - ptr as usize },
        24usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_EvaluateToGpuValues_Params),
            "::",
            stringify!(pCounterDataImage)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).counterDataImageSize) as usize - ptr as usize },
        32usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_EvaluateToGpuValues_Params),
            "::",
            stringify!(counterDataImageSize)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).rangeIndex) as usize - ptr as usize },
        40usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_EvaluateToGpuValues_Params),
            "::",
            stringify!(rangeIndex)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).ppMetricNames) as usize - ptr as usize },
        48usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_EvaluateToGpuValues_Params),
            "::",
            stringify!(ppMetricNames)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).numMetrics) as usize - ptr as usize },
        56usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_EvaluateToGpuValues_Params),
            "::",
            stringify!(numMetrics)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pMetricValues) as usize - ptr as usize },
        64usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_EvaluateToGpuValues_Params),
            "::",
            stringify!(pMetricValues)
        )
    );
}
extern "C" {
    pub fn cuptiProfilerHostEvaluateToGpuValues(
        pParams: *mut CUpti_Profiler_Host_EvaluateToGpuValues_Params,
    ) -> CUptiResult;
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_Host_ConfigAddMetrics_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pHostObject: *mut CUpti_Profiler_Host_Object,
    pub ppMetricNames: *mut *const ::std::os::raw::c_char,
    pub numMetrics: usize,
}
#[test]
fn bindgen_test_layout_CUpti_Profiler_Host_ConfigAddMetrics_Params() {
    const UNINIT: ::std::mem::MaybeUninit<CUpti_Profiler_Host_ConfigAddMetrics_Params> =
        ::std::mem::MaybeUninit::uninit();
    let ptr = UNINIT.as_ptr();
    assert_eq!(
        ::std::mem::size_of::<CUpti_Profiler_Host_ConfigAddMetrics_Params>(),
        40usize,
        concat!(
            "Size of: ",
            stringify!(CUpti_Profiler_Host_ConfigAddMetrics_Params)
        )
    );
    assert_eq!(
        ::std::mem::align_of::<CUpti_Profiler_Host_ConfigAddMetrics_Params>(),
        8usize,
        concat!(
            "Alignment of ",
            stringify!(CUpti_Profiler_Host_ConfigAddMetrics_Params)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).structSize) as usize - ptr as usize },
        0usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_ConfigAddMetrics_Params),
            "::",
            stringify!(structSize)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pPriv) as usize - ptr as usize },
        8usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_ConfigAddMetrics_Params),
            "::",
            stringify!(pPriv)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pHostObject) as usize - ptr as usize },
        16usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_ConfigAddMetrics_Params),
            "::",
            stringify!(pHostObject)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).ppMetricNames) as usize - ptr as usize },
        24usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_ConfigAddMetrics_Params),
            "::",
            stringify!(ppMetricNames)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).numMetrics) as usize - ptr as usize },
        32usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_ConfigAddMetrics_Params),
            "::",
            stringify!(numMetrics)
        )
    );
}
extern "C" {
    pub fn cuptiProfilerHostConfigAddMetrics(
        pParams: *mut CUpti_Profiler_Host_ConfigAddMetrics_Params,
    ) -> CUptiResult;
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_Host_GetConfigImageSize_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pHostObject: *mut CUpti_Profiler_Host_Object,
    pub configImageSize: usize,
}
#[test]
fn bindgen_test_layout_CUpti_Profiler_Host_GetConfigImageSize_Params() {
    const UNINIT: ::std::mem::MaybeUninit<CUpti_Profiler_Host_GetConfigImageSize_Params> =
        ::std::mem::MaybeUninit::uninit();
    let ptr = UNINIT.as_ptr();
    assert_eq!(
        ::std::mem::size_of::<CUpti_Profiler_Host_GetConfigImageSize_Params>(),
        32usize,
        concat!(
            "Size of: ",
            stringify!(CUpti_Profiler_Host_GetConfigImageSize_Params)
        )
    );
    assert_eq!(
        ::std::mem::align_of::<CUpti_Profiler_Host_GetConfigImageSize_Params>(),
        8usize,
        concat!(
            "Alignment of ",
            stringify!(CUpti_Profiler_Host_GetConfigImageSize_Params)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).structSize) as usize - ptr as usize },
        0usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_GetConfigImageSize_Params),
            "::",
            stringify!(structSize)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pPriv) as usize - ptr as usize },
        8usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_GetConfigImageSize_Params),
            "::",
            stringify!(pPriv)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pHostObject) as usize - ptr as usize },
        16usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_GetConfigImageSize_Params),
            "::",
            stringify!(pHostObject)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).configImageSize) as usize - ptr as usize },
        24usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_GetConfigImageSize_Params),
            "::",
            stringify!(configImageSize)
        )
    );
}
extern "C" {
    pub fn cuptiProfilerHostGetConfigImageSize(
        pParams: *mut CUpti_Profiler_Host_GetConfigImageSize_Params,
    ) -> CUptiResult;
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_Host_GetConfigImage_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pHostObject: *mut CUpti_Profiler_Host_Object,
    pub configImageSize: usize,
    pub pConfigImage: *mut u8,
}
#[test]
fn bindgen_test_layout_CUpti_Profiler_Host_GetConfigImage_Params() {
    const UNINIT: ::std::mem::MaybeUninit<CUpti_Profiler_Host_GetConfigImage_Params> =
        ::std::mem::MaybeUninit::uninit();
    let ptr = UNINIT.as_ptr();
    assert_eq!(
        ::std::mem::size_of::<CUpti_Profiler_Host_GetConfigImage_Params>(),
        40usize,
        concat!(
            "Size of: ",
            stringify!(CUpti_Profiler_Host_GetConfigImage_Params)
        )
    );
    assert_eq!(
        ::std::mem::align_of::<CUpti_Profiler_Host_GetConfigImage_Params>(),
        8usize,
        concat!(
            "Alignment of ",
            stringify!(CUpti_Profiler_Host_GetConfigImage_Params)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).structSize) as usize - ptr as usize },
        0usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_GetConfigImage_Params),
            "::",
            stringify!(structSize)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pPriv) as usize - ptr as usize },
        8usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_GetConfigImage_Params),
            "::",
            stringify!(pPriv)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pHostObject) as usize - ptr as usize },
        16usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_GetConfigImage_Params),
            "::",
            stringify!(pHostObject)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).configImageSize) as usize - ptr as usize },
        24usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_GetConfigImage_Params),
            "::",
            stringify!(configImageSize)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pConfigImage) as usize - ptr as usize },
        32usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Host_GetConfigImage_Params),
            "::",
            stringify!(pConfigImage)
        )
    );
}
extern "C" {
    pub fn cuptiProfilerHostGetConfigImage(
        pParams: *mut CUpti_Profiler_Host_GetConfigImage_Params,
    ) -> CUptiResult;
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_Initialize_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
}
#[test]
fn bindgen_test_layout_CUpti_Profiler_Initialize_Params() {
    const UNINIT: ::std::mem::MaybeUninit<CUpti_Profiler_Initialize_Params> =
        ::std::mem::MaybeUninit::uninit();
    let ptr = UNINIT.as_ptr();
    assert_eq!(
        ::std::mem::size_of::<CUpti_Profiler_Initialize_Params>(),
        16usize,
        concat!("Size of: ", stringify!(CUpti_Profiler_Initialize_Params))
    );
    assert_eq!(
        ::std::mem::align_of::<CUpti_Profiler_Initialize_Params>(),
        8usize,
        concat!(
            "Alignment of ",
            stringify!(CUpti_Profiler_Initialize_Params)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).structSize) as usize - ptr as usize },
        0usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Initialize_Params),
            "::",
            stringify!(structSize)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pPriv) as usize - ptr as usize },
        8usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Profiler_Initialize_Params),
            "::",
            stringify!(pPriv)
        )
    );
}
extern "C" {
    pub fn cuptiProfilerInitialize(pParams: *mut CUpti_Profiler_Initialize_Params) -> CUptiResult;
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Device_GetChipName_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub deviceIndex: usize,
    pub pChipName: *const ::std::os::raw::c_char,
}
#[test]
fn bindgen_test_layout_CUpti_Device_GetChipName_Params() {
    const UNINIT: ::std::mem::MaybeUninit<CUpti_Device_GetChipName_Params> =
        ::std::mem::MaybeUninit::uninit();
    let ptr = UNINIT.as_ptr();
    assert_eq!(
        ::std::mem::size_of::<CUpti_Device_GetChipName_Params>(),
        32usize,
        concat!("Size of: ", stringify!(CUpti_Device_GetChipName_Params))
    );
    assert_eq!(
        ::std::mem::align_of::<CUpti_Device_GetChipName_Params>(),
        8usize,
        concat!("Alignment of ", stringify!(CUpti_Device_GetChipName_Params))
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).structSize) as usize - ptr as usize },
        0usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Device_GetChipName_Params),
            "::",
            stringify!(structSize)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pPriv) as usize - ptr as usize },
        8usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Device_GetChipName_Params),
            "::",
            stringify!(pPriv)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).deviceIndex) as usize - ptr as usize },
        16usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Device_GetChipName_Params),
            "::",
            stringify!(deviceIndex)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pChipName) as usize - ptr as usize },
        24usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_Device_GetChipName_Params),
            "::",
            stringify!(pChipName)
        )
    );
}
extern "C" {
    pub fn cuptiDeviceGetChipName(pParams: *mut CUpti_Device_GetChipName_Params) -> CUptiResult;
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PmSampling_Object {
    _unused: [u8; 0],
}
pub const CUpti_PmSampling_TriggerMode_CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_SYSCLK_INTERVAL:
    CUpti_PmSampling_TriggerMode = 0;
pub const CUpti_PmSampling_TriggerMode_CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_TIME_INTERVAL:
    CUpti_PmSampling_TriggerMode = 1;
pub const CUpti_PmSampling_TriggerMode_CUPTI_PM_SAMPLING_TRIGGER_MODE_COUNT:
    CUpti_PmSampling_TriggerMode = 2;
pub type CUpti_PmSampling_TriggerMode = ::std::os::raw::c_uint;
pub const CUpti_PmSampling_DecodeStopReason_CUPTI_PM_SAMPLING_DECODE_STOP_REASON_OTHER:
    CUpti_PmSampling_DecodeStopReason = 0;
pub const CUpti_PmSampling_DecodeStopReason_CUPTI_PM_SAMPLING_DECODE_STOP_REASON_COUNTER_DATA_FULL: CUpti_PmSampling_DecodeStopReason = 1;
pub const CUpti_PmSampling_DecodeStopReason_CUPTI_PM_SAMPLING_DECODE_STOP_REASON_END_OF_RECORDS:
    CUpti_PmSampling_DecodeStopReason = 2;
pub const CUpti_PmSampling_DecodeStopReason_CUPTI_PM_SAMPLING_DECODE_STOP_REASON_COUNT:
    CUpti_PmSampling_DecodeStopReason = 3;
pub type CUpti_PmSampling_DecodeStopReason = ::std::os::raw::c_uint;
pub const CUpti_PmSampling_HardwareBuffer_AppendMode_CUPTI_PM_SAMPLING_HARDWARE_BUFFER_APPEND_MODE_KEEP_OLDEST: CUpti_PmSampling_HardwareBuffer_AppendMode = 0;
pub const CUpti_PmSampling_HardwareBuffer_AppendMode_CUPTI_PM_SAMPLING_HARDWARE_BUFFER_APPEND_MODE_KEEP_LATEST: CUpti_PmSampling_HardwareBuffer_AppendMode = 1;
pub type CUpti_PmSampling_HardwareBuffer_AppendMode = ::std::os::raw::c_uint;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PmSampling_SetConfig_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pPmSamplingObject: *mut CUpti_PmSampling_Object,
    pub configSize: usize,
    pub pConfig: *const u8,
    pub hardwareBufferSize: usize,
    pub samplingInterval: u64,
    pub triggerMode: CUpti_PmSampling_TriggerMode,
    pub hwBufferAppendMode: CUpti_PmSampling_HardwareBuffer_AppendMode,
}
#[test]
fn bindgen_test_layout_CUpti_PmSampling_SetConfig_Params() {
    const UNINIT: ::std::mem::MaybeUninit<CUpti_PmSampling_SetConfig_Params> =
        ::std::mem::MaybeUninit::uninit();
    let ptr = UNINIT.as_ptr();
    assert_eq!(
        ::std::mem::size_of::<CUpti_PmSampling_SetConfig_Params>(),
        64usize,
        concat!("Size of: ", stringify!(CUpti_PmSampling_SetConfig_Params))
    );
    assert_eq!(
        ::std::mem::align_of::<CUpti_PmSampling_SetConfig_Params>(),
        8usize,
        concat!(
            "Alignment of ",
            stringify!(CUpti_PmSampling_SetConfig_Params)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).structSize) as usize - ptr as usize },
        0usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_SetConfig_Params),
            "::",
            stringify!(structSize)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pPriv) as usize - ptr as usize },
        8usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_SetConfig_Params),
            "::",
            stringify!(pPriv)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pPmSamplingObject) as usize - ptr as usize },
        16usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_SetConfig_Params),
            "::",
            stringify!(pPmSamplingObject)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).configSize) as usize - ptr as usize },
        24usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_SetConfig_Params),
            "::",
            stringify!(configSize)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pConfig) as usize - ptr as usize },
        32usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_SetConfig_Params),
            "::",
            stringify!(pConfig)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).hardwareBufferSize) as usize - ptr as usize },
        40usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_SetConfig_Params),
            "::",
            stringify!(hardwareBufferSize)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).samplingInterval) as usize - ptr as usize },
        48usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_SetConfig_Params),
            "::",
            stringify!(samplingInterval)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).triggerMode) as usize - ptr as usize },
        56usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_SetConfig_Params),
            "::",
            stringify!(triggerMode)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).hwBufferAppendMode) as usize - ptr as usize },
        60usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_SetConfig_Params),
            "::",
            stringify!(hwBufferAppendMode)
        )
    );
}
extern "C" {
    pub fn cuptiPmSamplingSetConfig(pParams: *mut CUpti_PmSampling_SetConfig_Params)
        -> CUptiResult;
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PmSampling_Enable_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub deviceIndex: usize,
    pub pPmSamplingObject: *mut CUpti_PmSampling_Object,
}
#[test]
fn bindgen_test_layout_CUpti_PmSampling_Enable_Params() {
    const UNINIT: ::std::mem::MaybeUninit<CUpti_PmSampling_Enable_Params> =
        ::std::mem::MaybeUninit::uninit();
    let ptr = UNINIT.as_ptr();
    assert_eq!(
        ::std::mem::size_of::<CUpti_PmSampling_Enable_Params>(),
        32usize,
        concat!("Size of: ", stringify!(CUpti_PmSampling_Enable_Params))
    );
    assert_eq!(
        ::std::mem::align_of::<CUpti_PmSampling_Enable_Params>(),
        8usize,
        concat!("Alignment of ", stringify!(CUpti_PmSampling_Enable_Params))
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).structSize) as usize - ptr as usize },
        0usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_Enable_Params),
            "::",
            stringify!(structSize)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pPriv) as usize - ptr as usize },
        8usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_Enable_Params),
            "::",
            stringify!(pPriv)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).deviceIndex) as usize - ptr as usize },
        16usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_Enable_Params),
            "::",
            stringify!(deviceIndex)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pPmSamplingObject) as usize - ptr as usize },
        24usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_Enable_Params),
            "::",
            stringify!(pPmSamplingObject)
        )
    );
}
extern "C" {
    pub fn cuptiPmSamplingEnable(pParams: *mut CUpti_PmSampling_Enable_Params) -> CUptiResult;
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PmSampling_Disable_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pPmSamplingObject: *mut CUpti_PmSampling_Object,
}
#[test]
fn bindgen_test_layout_CUpti_PmSampling_Disable_Params() {
    const UNINIT: ::std::mem::MaybeUninit<CUpti_PmSampling_Disable_Params> =
        ::std::mem::MaybeUninit::uninit();
    let ptr = UNINIT.as_ptr();
    assert_eq!(
        ::std::mem::size_of::<CUpti_PmSampling_Disable_Params>(),
        24usize,
        concat!("Size of: ", stringify!(CUpti_PmSampling_Disable_Params))
    );
    assert_eq!(
        ::std::mem::align_of::<CUpti_PmSampling_Disable_Params>(),
        8usize,
        concat!("Alignment of ", stringify!(CUpti_PmSampling_Disable_Params))
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).structSize) as usize - ptr as usize },
        0usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_Disable_Params),
            "::",
            stringify!(structSize)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pPriv) as usize - ptr as usize },
        8usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_Disable_Params),
            "::",
            stringify!(pPriv)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pPmSamplingObject) as usize - ptr as usize },
        16usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_Disable_Params),
            "::",
            stringify!(pPmSamplingObject)
        )
    );
}
extern "C" {
    pub fn cuptiPmSamplingDisable(pParams: *mut CUpti_PmSampling_Disable_Params) -> CUptiResult;
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PmSampling_Start_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pPmSamplingObject: *mut CUpti_PmSampling_Object,
}
#[test]
fn bindgen_test_layout_CUpti_PmSampling_Start_Params() {
    const UNINIT: ::std::mem::MaybeUninit<CUpti_PmSampling_Start_Params> =
        ::std::mem::MaybeUninit::uninit();
    let ptr = UNINIT.as_ptr();
    assert_eq!(
        ::std::mem::size_of::<CUpti_PmSampling_Start_Params>(),
        24usize,
        concat!("Size of: ", stringify!(CUpti_PmSampling_Start_Params))
    );
    assert_eq!(
        ::std::mem::align_of::<CUpti_PmSampling_Start_Params>(),
        8usize,
        concat!("Alignment of ", stringify!(CUpti_PmSampling_Start_Params))
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).structSize) as usize - ptr as usize },
        0usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_Start_Params),
            "::",
            stringify!(structSize)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pPriv) as usize - ptr as usize },
        8usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_Start_Params),
            "::",
            stringify!(pPriv)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pPmSamplingObject) as usize - ptr as usize },
        16usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_Start_Params),
            "::",
            stringify!(pPmSamplingObject)
        )
    );
}
extern "C" {
    pub fn cuptiPmSamplingStart(pParams: *mut CUpti_PmSampling_Start_Params) -> CUptiResult;
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PmSampling_Stop_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pPmSamplingObject: *mut CUpti_PmSampling_Object,
}
#[test]
fn bindgen_test_layout_CUpti_PmSampling_Stop_Params() {
    const UNINIT: ::std::mem::MaybeUninit<CUpti_PmSampling_Stop_Params> =
        ::std::mem::MaybeUninit::uninit();
    let ptr = UNINIT.as_ptr();
    assert_eq!(
        ::std::mem::size_of::<CUpti_PmSampling_Stop_Params>(),
        24usize,
        concat!("Size of: ", stringify!(CUpti_PmSampling_Stop_Params))
    );
    assert_eq!(
        ::std::mem::align_of::<CUpti_PmSampling_Stop_Params>(),
        8usize,
        concat!("Alignment of ", stringify!(CUpti_PmSampling_Stop_Params))
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).structSize) as usize - ptr as usize },
        0usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_Stop_Params),
            "::",
            stringify!(structSize)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pPriv) as usize - ptr as usize },
        8usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_Stop_Params),
            "::",
            stringify!(pPriv)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pPmSamplingObject) as usize - ptr as usize },
        16usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_Stop_Params),
            "::",
            stringify!(pPmSamplingObject)
        )
    );
}
extern "C" {
    pub fn cuptiPmSamplingStop(pParams: *mut CUpti_PmSampling_Stop_Params) -> CUptiResult;
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PmSampling_DecodeData_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pPmSamplingObject: *mut CUpti_PmSampling_Object,
    pub pCounterDataImage: *mut u8,
    pub counterDataImageSize: usize,
    pub decodeStopReason: CUpti_PmSampling_DecodeStopReason,
    pub overflow: u8,
}
#[test]
fn bindgen_test_layout_CUpti_PmSampling_DecodeData_Params() {
    const UNINIT: ::std::mem::MaybeUninit<CUpti_PmSampling_DecodeData_Params> =
        ::std::mem::MaybeUninit::uninit();
    let ptr = UNINIT.as_ptr();
    assert_eq!(
        ::std::mem::size_of::<CUpti_PmSampling_DecodeData_Params>(),
        48usize,
        concat!("Size of: ", stringify!(CUpti_PmSampling_DecodeData_Params))
    );
    assert_eq!(
        ::std::mem::align_of::<CUpti_PmSampling_DecodeData_Params>(),
        8usize,
        concat!(
            "Alignment of ",
            stringify!(CUpti_PmSampling_DecodeData_Params)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).structSize) as usize - ptr as usize },
        0usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_DecodeData_Params),
            "::",
            stringify!(structSize)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pPriv) as usize - ptr as usize },
        8usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_DecodeData_Params),
            "::",
            stringify!(pPriv)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pPmSamplingObject) as usize - ptr as usize },
        16usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_DecodeData_Params),
            "::",
            stringify!(pPmSamplingObject)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pCounterDataImage) as usize - ptr as usize },
        24usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_DecodeData_Params),
            "::",
            stringify!(pCounterDataImage)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).counterDataImageSize) as usize - ptr as usize },
        32usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_DecodeData_Params),
            "::",
            stringify!(counterDataImageSize)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).decodeStopReason) as usize - ptr as usize },
        40usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_DecodeData_Params),
            "::",
            stringify!(decodeStopReason)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).overflow) as usize - ptr as usize },
        44usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_DecodeData_Params),
            "::",
            stringify!(overflow)
        )
    );
}
extern "C" {
    pub fn cuptiPmSamplingDecodeData(
        pParams: *mut CUpti_PmSampling_DecodeData_Params,
    ) -> CUptiResult;
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PmSampling_GetCounterAvailability_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub deviceIndex: usize,
    pub counterAvailabilityImageSize: usize,
    pub pCounterAvailabilityImage: *mut u8,
}
#[test]
fn bindgen_test_layout_CUpti_PmSampling_GetCounterAvailability_Params() {
    const UNINIT: ::std::mem::MaybeUninit<CUpti_PmSampling_GetCounterAvailability_Params> =
        ::std::mem::MaybeUninit::uninit();
    let ptr = UNINIT.as_ptr();
    assert_eq!(
        ::std::mem::size_of::<CUpti_PmSampling_GetCounterAvailability_Params>(),
        40usize,
        concat!(
            "Size of: ",
            stringify!(CUpti_PmSampling_GetCounterAvailability_Params)
        )
    );
    assert_eq!(
        ::std::mem::align_of::<CUpti_PmSampling_GetCounterAvailability_Params>(),
        8usize,
        concat!(
            "Alignment of ",
            stringify!(CUpti_PmSampling_GetCounterAvailability_Params)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).structSize) as usize - ptr as usize },
        0usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_GetCounterAvailability_Params),
            "::",
            stringify!(structSize)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pPriv) as usize - ptr as usize },
        8usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_GetCounterAvailability_Params),
            "::",
            stringify!(pPriv)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).deviceIndex) as usize - ptr as usize },
        16usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_GetCounterAvailability_Params),
            "::",
            stringify!(deviceIndex)
        )
    );
    assert_eq!(
        unsafe {
            ::std::ptr::addr_of!((*ptr).counterAvailabilityImageSize) as usize - ptr as usize
        },
        24usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_GetCounterAvailability_Params),
            "::",
            stringify!(counterAvailabilityImageSize)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pCounterAvailabilityImage) as usize - ptr as usize },
        32usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_GetCounterAvailability_Params),
            "::",
            stringify!(pCounterAvailabilityImage)
        )
    );
}
extern "C" {
    pub fn cuptiPmSamplingGetCounterAvailability(
        pParams: *mut CUpti_PmSampling_GetCounterAvailability_Params,
    ) -> CUptiResult;
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PmSampling_GetCounterDataSize_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pPmSamplingObject: *mut CUpti_PmSampling_Object,
    pub pMetricNames: *mut *const ::std::os::raw::c_char,
    pub numMetrics: usize,
    pub maxSamples: u32,
    pub counterDataSize: usize,
}
#[test]
fn bindgen_test_layout_CUpti_PmSampling_GetCounterDataSize_Params() {
    const UNINIT: ::std::mem::MaybeUninit<CUpti_PmSampling_GetCounterDataSize_Params> =
        ::std::mem::MaybeUninit::uninit();
    let ptr = UNINIT.as_ptr();
    assert_eq!(
        ::std::mem::size_of::<CUpti_PmSampling_GetCounterDataSize_Params>(),
        56usize,
        concat!(
            "Size of: ",
            stringify!(CUpti_PmSampling_GetCounterDataSize_Params)
        )
    );
    assert_eq!(
        ::std::mem::align_of::<CUpti_PmSampling_GetCounterDataSize_Params>(),
        8usize,
        concat!(
            "Alignment of ",
            stringify!(CUpti_PmSampling_GetCounterDataSize_Params)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).structSize) as usize - ptr as usize },
        0usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_GetCounterDataSize_Params),
            "::",
            stringify!(structSize)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pPriv) as usize - ptr as usize },
        8usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_GetCounterDataSize_Params),
            "::",
            stringify!(pPriv)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pPmSamplingObject) as usize - ptr as usize },
        16usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_GetCounterDataSize_Params),
            "::",
            stringify!(pPmSamplingObject)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pMetricNames) as usize - ptr as usize },
        24usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_GetCounterDataSize_Params),
            "::",
            stringify!(pMetricNames)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).numMetrics) as usize - ptr as usize },
        32usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_GetCounterDataSize_Params),
            "::",
            stringify!(numMetrics)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).maxSamples) as usize - ptr as usize },
        40usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_GetCounterDataSize_Params),
            "::",
            stringify!(maxSamples)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).counterDataSize) as usize - ptr as usize },
        48usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_GetCounterDataSize_Params),
            "::",
            stringify!(counterDataSize)
        )
    );
}
extern "C" {
    pub fn cuptiPmSamplingGetCounterDataSize(
        pParams: *mut CUpti_PmSampling_GetCounterDataSize_Params,
    ) -> CUptiResult;
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PmSampling_CounterDataImage_Initialize_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pPmSamplingObject: *mut CUpti_PmSampling_Object,
    pub counterDataSize: usize,
    pub pCounterData: *mut u8,
}
#[test]
fn bindgen_test_layout_CUpti_PmSampling_CounterDataImage_Initialize_Params() {
    const UNINIT: ::std::mem::MaybeUninit<CUpti_PmSampling_CounterDataImage_Initialize_Params> =
        ::std::mem::MaybeUninit::uninit();
    let ptr = UNINIT.as_ptr();
    assert_eq!(
        ::std::mem::size_of::<CUpti_PmSampling_CounterDataImage_Initialize_Params>(),
        40usize,
        concat!(
            "Size of: ",
            stringify!(CUpti_PmSampling_CounterDataImage_Initialize_Params)
        )
    );
    assert_eq!(
        ::std::mem::align_of::<CUpti_PmSampling_CounterDataImage_Initialize_Params>(),
        8usize,
        concat!(
            "Alignment of ",
            stringify!(CUpti_PmSampling_CounterDataImage_Initialize_Params)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).structSize) as usize - ptr as usize },
        0usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_CounterDataImage_Initialize_Params),
            "::",
            stringify!(structSize)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pPriv) as usize - ptr as usize },
        8usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_CounterDataImage_Initialize_Params),
            "::",
            stringify!(pPriv)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pPmSamplingObject) as usize - ptr as usize },
        16usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_CounterDataImage_Initialize_Params),
            "::",
            stringify!(pPmSamplingObject)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).counterDataSize) as usize - ptr as usize },
        24usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_CounterDataImage_Initialize_Params),
            "::",
            stringify!(counterDataSize)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pCounterData) as usize - ptr as usize },
        32usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_CounterDataImage_Initialize_Params),
            "::",
            stringify!(pCounterData)
        )
    );
}
extern "C" {
    pub fn cuptiPmSamplingCounterDataImageInitialize(
        pParams: *mut CUpti_PmSampling_CounterDataImage_Initialize_Params,
    ) -> CUptiResult;
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PmSampling_GetCounterDataInfo_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pCounterDataImage: *const u8,
    pub counterDataImageSize: usize,
    pub numTotalSamples: usize,
    pub numPopulatedSamples: usize,
    pub numCompletedSamples: usize,
}
#[test]
fn bindgen_test_layout_CUpti_PmSampling_GetCounterDataInfo_Params() {
    const UNINIT: ::std::mem::MaybeUninit<CUpti_PmSampling_GetCounterDataInfo_Params> =
        ::std::mem::MaybeUninit::uninit();
    let ptr = UNINIT.as_ptr();
    assert_eq!(
        ::std::mem::size_of::<CUpti_PmSampling_GetCounterDataInfo_Params>(),
        56usize,
        concat!(
            "Size of: ",
            stringify!(CUpti_PmSampling_GetCounterDataInfo_Params)
        )
    );
    assert_eq!(
        ::std::mem::align_of::<CUpti_PmSampling_GetCounterDataInfo_Params>(),
        8usize,
        concat!(
            "Alignment of ",
            stringify!(CUpti_PmSampling_GetCounterDataInfo_Params)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).structSize) as usize - ptr as usize },
        0usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_GetCounterDataInfo_Params),
            "::",
            stringify!(structSize)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pPriv) as usize - ptr as usize },
        8usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_GetCounterDataInfo_Params),
            "::",
            stringify!(pPriv)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pCounterDataImage) as usize - ptr as usize },
        16usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_GetCounterDataInfo_Params),
            "::",
            stringify!(pCounterDataImage)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).counterDataImageSize) as usize - ptr as usize },
        24usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_GetCounterDataInfo_Params),
            "::",
            stringify!(counterDataImageSize)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).numTotalSamples) as usize - ptr as usize },
        32usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_GetCounterDataInfo_Params),
            "::",
            stringify!(numTotalSamples)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).numPopulatedSamples) as usize - ptr as usize },
        40usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_GetCounterDataInfo_Params),
            "::",
            stringify!(numPopulatedSamples)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).numCompletedSamples) as usize - ptr as usize },
        48usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_GetCounterDataInfo_Params),
            "::",
            stringify!(numCompletedSamples)
        )
    );
}
extern "C" {
    pub fn cuptiPmSamplingGetCounterDataInfo(
        pParams: *mut CUpti_PmSampling_GetCounterDataInfo_Params,
    ) -> CUptiResult;
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PmSampling_CounterData_GetSampleInfo_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pPmSamplingObject: *mut CUpti_PmSampling_Object,
    pub pCounterDataImage: *const u8,
    pub counterDataImageSize: usize,
    pub sampleIndex: usize,
    pub startTimestamp: u64,
    pub endTimestamp: u64,
}
#[test]
fn bindgen_test_layout_CUpti_PmSampling_CounterData_GetSampleInfo_Params() {
    const UNINIT: ::std::mem::MaybeUninit<CUpti_PmSampling_CounterData_GetSampleInfo_Params> =
        ::std::mem::MaybeUninit::uninit();
    let ptr = UNINIT.as_ptr();
    assert_eq!(
        ::std::mem::size_of::<CUpti_PmSampling_CounterData_GetSampleInfo_Params>(),
        64usize,
        concat!(
            "Size of: ",
            stringify!(CUpti_PmSampling_CounterData_GetSampleInfo_Params)
        )
    );
    assert_eq!(
        ::std::mem::align_of::<CUpti_PmSampling_CounterData_GetSampleInfo_Params>(),
        8usize,
        concat!(
            "Alignment of ",
            stringify!(CUpti_PmSampling_CounterData_GetSampleInfo_Params)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).structSize) as usize - ptr as usize },
        0usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_CounterData_GetSampleInfo_Params),
            "::",
            stringify!(structSize)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pPriv) as usize - ptr as usize },
        8usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_CounterData_GetSampleInfo_Params),
            "::",
            stringify!(pPriv)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pPmSamplingObject) as usize - ptr as usize },
        16usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_CounterData_GetSampleInfo_Params),
            "::",
            stringify!(pPmSamplingObject)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).pCounterDataImage) as usize - ptr as usize },
        24usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_CounterData_GetSampleInfo_Params),
            "::",
            stringify!(pCounterDataImage)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).counterDataImageSize) as usize - ptr as usize },
        32usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_CounterData_GetSampleInfo_Params),
            "::",
            stringify!(counterDataImageSize)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).sampleIndex) as usize - ptr as usize },
        40usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_CounterData_GetSampleInfo_Params),
            "::",
            stringify!(sampleIndex)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).startTimestamp) as usize - ptr as usize },
        48usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_CounterData_GetSampleInfo_Params),
            "::",
            stringify!(startTimestamp)
        )
    );
    assert_eq!(
        unsafe { ::std::ptr::addr_of!((*ptr).endTimestamp) as usize - ptr as usize },
        56usize,
        concat!(
            "Offset of field: ",
            stringify!(CUpti_PmSampling_CounterData_GetSampleInfo_Params),
            "::",
            stringify!(endTimestamp)
        )
    );
}
extern "C" {
    pub fn cuptiPmSamplingCounterDataGetSampleInfo(
        pParams: *mut CUpti_PmSampling_CounterData_GetSampleInfo_Params,
    ) -> CUptiResult;
}

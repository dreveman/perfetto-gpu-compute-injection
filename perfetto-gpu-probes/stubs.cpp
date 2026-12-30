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

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

typedef unsigned int nvmlReturn_t;
#define NVML_SUCCESS 0
typedef void* nvmlDevice_t;
typedef unsigned int nvmlClockType_t;

typedef struct {
  unsigned long long total;
  unsigned long long free;
  unsigned long long used;
} nvmlMemory_t;

typedef struct {
  char busIdLegacy[16];
  unsigned int domain;
  unsigned int bus;
  unsigned int device;
  unsigned int pciDeviceId;
  unsigned int pciSubSystemId;
  char busId[32];
} nvmlPciInfo_t;

typedef struct {
  unsigned int gpu;
  unsigned int memory;
} nvmlUtilization_t;

typedef unsigned int nvmlTemperatureSensors_t;

// Stub storage: 2 fake GPUs.
static void* stub_devices[2] = {(void*)0x1, (void*)0x2};

extern "C" {

nvmlReturn_t nvmlInit_v2() { return NVML_SUCCESS; }

nvmlReturn_t nvmlDeviceGetCount_v2(unsigned int* deviceCount) {
  *deviceCount = 2;
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetHandleByIndex_v2(unsigned int index,
                                           nvmlDevice_t* device) {
  if (index < 2) {
    *device = stub_devices[index];
  }
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetClockInfo(nvmlDevice_t device, nvmlClockType_t type_,
                                    unsigned int* clock) {
  (void)device;
  switch (type_) {
    case 1:
      *clock = 1500;
      break;  // SM clock
    case 2:
      *clock = 1200;
      break;  // Memory clock
    default:
      *clock = 1500;
      break;  // Graphics clock
  }
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetName(nvmlDevice_t device, char* name,
                               unsigned int length) {
  (void)device;
  const char* stub_name = "Stub GPU";
  strncpy(name, stub_name, length);
  if (length > 0) {
    name[length - 1] = '\0';
  }
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetMemoryInfo(nvmlDevice_t device,
                                     nvmlMemory_t* memory) {
  (void)device;
  memory->total = 8ULL * 1024 * 1024 * 1024;  // 8 GB
  memory->free = 4ULL * 1024 * 1024 * 1024;   // 4 GB
  memory->used = 4ULL * 1024 * 1024 * 1024;   // 4 GB
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetUUID(nvmlDevice_t device, char* uuid,
                               unsigned int length) {
  (void)device;
  const char* stub_uuid = "GPU-00000000-0000-0000-0000-000000000000";
  strncpy(uuid, stub_uuid, length);
  if (length > 0) {
    uuid[length - 1] = '\0';
  }
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetPciInfo_v3(nvmlDevice_t device, nvmlPciInfo_t* pci) {
  (void)device;
  memset(pci, 0, sizeof(*pci));
  strncpy(pci->busId, "0000:01:00.0", sizeof(pci->busId) - 1);
  strncpy(pci->busIdLegacy, "0000:01:00.0", sizeof(pci->busIdLegacy) - 1);
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetArchitecture(nvmlDevice_t device,
                                       unsigned int* arch) {
  (void)device;
  *arch = 7;  // Ampere
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetCudaComputeCapability(nvmlDevice_t device, int* major,
                                                int* minor) {
  (void)device;
  *major = 8;
  *minor = 0;
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetBoardPartNumber(nvmlDevice_t device, char* partNumber,
                                          unsigned int length) {
  (void)device;
  const char* stub_part = "900-STUB";
  strncpy(partNumber, stub_part, length);
  if (length > 0) {
    partNumber[length - 1] = '\0';
  }
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlSystemGetDriverVersion(char* version, unsigned int length) {
  const char* stub_version = "550.0.0";
  strncpy(version, stub_version, length);
  if (length > 0) {
    version[length - 1] = '\0';
  }
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetVbiosVersion(nvmlDevice_t device, char* version,
                                       unsigned int length) {
  (void)device;
  const char* stub_version = "96.00.00.00";
  strncpy(version, stub_version, length);
  if (length > 0) {
    version[length - 1] = '\0';
  }
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetPowerManagementDefaultLimit(nvmlDevice_t device,
                                                      unsigned int* limit) {
  (void)device;
  *limit = 300000;  // milliwatts
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetNumGpuCores(nvmlDevice_t device,
                                      unsigned int* numCores) {
  (void)device;
  *numCores = 8192;
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetTemperature(nvmlDevice_t device,
                                      nvmlTemperatureSensors_t sensorType,
                                      unsigned int* temp) {
  (void)device;
  (void)sensorType;
  *temp = 65;
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetPowerUsage(nvmlDevice_t device, unsigned int* power) {
  (void)device;
  *power = 150000;  // milliwatts
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetUtilizationRates(nvmlDevice_t device,
                                           nvmlUtilization_t* utilization) {
  (void)device;
  utilization->gpu = 45;
  utilization->memory = 30;
  return NVML_SUCCESS;
}

}  // extern "C"

// ---------------------------------------------------------------------------
// CUDA driver and CUPTI PM sampling: one sample per interval since the last
// decode, alternating between 0 and 100 %.
// ---------------------------------------------------------------------------

typedef int CUptiResult;
#define CUPTI_SUCCESS 0

typedef struct {
  size_t structSize;
  void* pPriv;
} CUpti_Profiler_Initialize_Params;

typedef struct {
  size_t structSize;
  void* pPriv;
  size_t deviceIndex;
  const char* pChipName;
} CUpti_Device_GetChipName_Params;

typedef struct {
  size_t structSize;
  void* pPriv;
  size_t deviceIndex;
  size_t counterAvailabilityImageSize;
  uint8_t* pCounterAvailabilityImage;
} CUpti_PmSampling_GetCounterAvailability_Params;

typedef struct {
  size_t structSize;
  void* pPriv;
  int profilerType;
  const char* pChipName;
  const uint8_t* pCounterAvailabilityImage;
  void* pHostObject;
} CUpti_Profiler_Host_Initialize_Params;

typedef struct {
  size_t structSize;
  void* pPriv;
  void* pHostObject;
  size_t configImageSize;
} CUpti_Profiler_Host_GetConfigImageSize_Params;

typedef struct {
  size_t structSize;
  void* pPriv;
  void* pHostObject;
  const uint8_t* pCounterDataImage;
  size_t counterDataImageSize;
  size_t rangeIndex;
  const char** ppMetricNames;
  size_t numMetrics;
  double* pMetricValues;
} CUpti_Profiler_Host_EvaluateToGpuValues_Params;

typedef struct {
  uint64_t interval;
  uint64_t next;  // Start time of the next sample.
} StubSampler;

typedef struct {
  size_t structSize;
  void* pPriv;
  size_t deviceIndex;
  StubSampler* pPmSamplingObject;
} CUpti_PmSampling_Enable_Params;

typedef struct {
  size_t structSize;
  void* pPriv;
  StubSampler* pPmSamplingObject;
  size_t configSize;
  const uint8_t* pConfig;
  size_t hardwareBufferSize;
  uint64_t samplingInterval;
  int triggerMode;
  int hwBufferAppendMode;
} CUpti_PmSampling_SetConfig_Params;

typedef struct {
  size_t structSize;
  void* pPriv;
  StubSampler* pPmSamplingObject;
} CUpti_PmSampling_Start_Params;

typedef struct {
  size_t structSize;
  void* pPriv;
  StubSampler* pPmSamplingObject;
  const char** pMetricNames;
  size_t numMetrics;
  uint32_t maxSamples;
  size_t counterDataSize;
} CUpti_PmSampling_GetCounterDataSize_Params;

typedef struct {
  uint64_t start;
  size_t count;
} StubCounterData;

typedef struct {
  size_t structSize;
  void* pPriv;
  StubSampler* pPmSamplingObject;
  StubCounterData* pCounterDataImage;
  size_t counterDataImageSize;
  int decodeStopReason;
  uint8_t overflow;
} CUpti_PmSampling_DecodeData_Params;

typedef struct {
  size_t structSize;
  void* pPriv;
  const StubCounterData* pCounterDataImage;
  size_t counterDataImageSize;
  size_t numTotalSamples;
  size_t numPopulatedSamples;
  size_t numCompletedSamples;
} CUpti_PmSampling_GetCounterDataInfo_Params;

typedef struct {
  size_t structSize;
  void* pPriv;
  StubSampler* pPmSamplingObject;
  const StubCounterData* pCounterDataImage;
  size_t counterDataImageSize;
  size_t sampleIndex;
  uint64_t startTimestamp;
  uint64_t endTimestamp;
} CUpti_PmSampling_CounterData_GetSampleInfo_Params;

extern "C" {

int cuInit(unsigned int flags) {
  (void)flags;
  return 0;
}

int cuDeviceGetCount(int* count) {
  *count = 1;
  return 0;
}

int cuDeviceGet(int* device, int ordinal) {
  *device = ordinal;
  return 0;
}

int cuDeviceGetUuid_v2(void* uuid, int device) {
  (void)device;
  memset(uuid, 0, 16);  // Same as nvmlDeviceGetUUID.
  return 0;
}

CUptiResult cuptiGetResultString(CUptiResult result, const char** str) {
  (void)result;
  *str = "CUPTI_ERROR_STUB";
  return CUPTI_SUCCESS;
}

CUptiResult cuptiGetTimestamp(uint64_t* timestamp) {
  struct timespec now;
  clock_gettime(CLOCK_REALTIME, &now);
  *timestamp = (uint64_t)now.tv_sec * 1000000000 + (uint64_t)now.tv_nsec;
  return CUPTI_SUCCESS;
}

CUptiResult cuptiProfilerInitialize(CUpti_Profiler_Initialize_Params* p) {
  (void)p;
  return CUPTI_SUCCESS;
}

CUptiResult cuptiDeviceGetChipName(CUpti_Device_GetChipName_Params* p) {
  p->pChipName = "STUB";
  return CUPTI_SUCCESS;
}

CUptiResult cuptiPmSamplingGetCounterAvailability(
    CUpti_PmSampling_GetCounterAvailability_Params* p) {
  p->counterAvailabilityImageSize = 1;
  return CUPTI_SUCCESS;
}

CUptiResult cuptiProfilerHostInitialize(
    CUpti_Profiler_Host_Initialize_Params* p) {
  p->pHostObject = (void*)0x1;
  return CUPTI_SUCCESS;
}

CUptiResult cuptiProfilerHostDeinitialize(void* p) {
  (void)p;
  return CUPTI_SUCCESS;
}

CUptiResult cuptiProfilerHostConfigAddMetrics(void* p) {
  (void)p;
  return CUPTI_SUCCESS;
}

CUptiResult cuptiProfilerHostGetConfigImageSize(
    CUpti_Profiler_Host_GetConfigImageSize_Params* p) {
  p->configImageSize = 1;
  return CUPTI_SUCCESS;
}

CUptiResult cuptiProfilerHostGetConfigImage(void* p) {
  (void)p;
  return CUPTI_SUCCESS;
}

CUptiResult cuptiProfilerHostEvaluateToGpuValues(
    CUpti_Profiler_Host_EvaluateToGpuValues_Params* p) {
  p->pMetricValues[0] = p->rangeIndex % 2 ? 100 : 0;
  return CUPTI_SUCCESS;
}

CUptiResult cuptiPmSamplingEnable(CUpti_PmSampling_Enable_Params* p) {
  p->pPmSamplingObject = new StubSampler();
  return CUPTI_SUCCESS;
}

CUptiResult cuptiPmSamplingDisable(CUpti_PmSampling_Start_Params* p) {
  delete p->pPmSamplingObject;
  return CUPTI_SUCCESS;
}

CUptiResult cuptiPmSamplingSetConfig(CUpti_PmSampling_SetConfig_Params* p) {
  p->pPmSamplingObject->interval = p->samplingInterval;
  return CUPTI_SUCCESS;
}

CUptiResult cuptiPmSamplingGetCounterDataSize(
    CUpti_PmSampling_GetCounterDataSize_Params* p) {
  p->counterDataSize = sizeof(StubCounterData);
  return CUPTI_SUCCESS;
}

CUptiResult cuptiPmSamplingCounterDataImageInitialize(void* p) {
  (void)p;
  return CUPTI_SUCCESS;
}

CUptiResult cuptiPmSamplingStart(CUpti_PmSampling_Start_Params* p) {
  return cuptiGetTimestamp(&p->pPmSamplingObject->next);
}

CUptiResult cuptiPmSamplingStop(CUpti_PmSampling_Start_Params* p) {
  (void)p;
  return CUPTI_SUCCESS;
}

CUptiResult cuptiPmSamplingDecodeData(CUpti_PmSampling_DecodeData_Params* p) {
  StubSampler* sampler = p->pPmSamplingObject;
  uint64_t now;
  cuptiGetTimestamp(&now);
  StubCounterData data = {sampler->next,
                          (size_t)((now - sampler->next) / sampler->interval)};
  memcpy(p->pCounterDataImage, &data, sizeof(data));
  sampler->next += data.count * sampler->interval;
  p->decodeStopReason = 2;  // END_OF_RECORDS
  p->overflow = 0;
  return CUPTI_SUCCESS;
}

CUptiResult cuptiPmSamplingGetCounterDataInfo(
    CUpti_PmSampling_GetCounterDataInfo_Params* p) {
  StubCounterData data;
  memcpy(&data, p->pCounterDataImage, sizeof(data));
  p->numCompletedSamples = data.count;
  return CUPTI_SUCCESS;
}

CUptiResult cuptiPmSamplingCounterDataGetSampleInfo(
    CUpti_PmSampling_CounterData_GetSampleInfo_Params* p) {
  StubCounterData data;
  memcpy(&data, p->pCounterDataImage, sizeof(data));
  uint64_t interval = p->pPmSamplingObject->interval;
  p->startTimestamp = data.start + p->sampleIndex * interval;
  p->endTimestamp = p->startTimestamp + interval;
  return CUPTI_SUCCESS;
}

}  // extern "C"

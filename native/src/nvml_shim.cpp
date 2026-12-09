#include "nvml.h"
#include "backend.h"

#include <cstdio>
#include <cstring>

struct nvmlDevice_st {
    unsigned int index;
};

static nvmlDevice_st g_dev0{0};
static bool g_nvml_init = false;

extern "C" {

nvmlReturn_t nvmlInit_v2(void) {
    if (cm_init() != 0) return NVML_ERROR_UNKNOWN;
    g_nvml_init = true;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlShutdown(void) {
    g_nvml_init = false;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetCount_v2(unsigned int *deviceCount) {
    if (!deviceCount) return NVML_ERROR_INVALID_ARGUMENT;
    *deviceCount = static_cast<unsigned int>(cm_get_device_count());
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetHandleByIndex_v2(unsigned int index, nvmlDevice_t *device) {
    if (!device) return NVML_ERROR_INVALID_ARGUMENT;
    if (!g_nvml_init) nvmlInit_v2();
    if (index >= static_cast<unsigned int>(cm_get_device_count())) return NVML_ERROR_NOT_FOUND;
    *device = &g_dev0;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetName(nvmlDevice_t device, char *name, unsigned int length) {
    if (!device || !name || length == 0) return NVML_ERROR_INVALID_ARGUMENT;
    CudaMetalDeviceInfo info;
    if (cm_get_device_info(&info) != 0) return NVML_ERROR_UNKNOWN;
    std::snprintf(name, length, "%s", info.name);
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetMemoryInfo(nvmlDevice_t device, nvmlMemory_t *memory) {
    if (!device || !memory) return NVML_ERROR_INVALID_ARGUMENT;
    CudaMetalDeviceInfo info;
    if (cm_get_device_info(&info) != 0) return NVML_ERROR_UNKNOWN;
    memory->total = static_cast<unsigned long long>(info.total_mem);
    memory->free = static_cast<unsigned long long>(info.free_mem);
    memory->used = (memory->total >= memory->free) ? (memory->total - memory->free) : 0ULL;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetUtilizationRates(nvmlDevice_t device, nvmlUtilization_t *utilization) {
    if (!device || !utilization) return NVML_ERROR_INVALID_ARGUMENT;
    utilization->gpu = 0;
    utilization->memory = 0;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetTemperature(nvmlDevice_t device, nvmlTemperatureSensors_t sensorType, unsigned int *temp) {
    (void)sensorType;
    if (!device || !temp) return NVML_ERROR_INVALID_ARGUMENT;
    *temp = 45;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlSystemGetDriverVersion(char *version, unsigned int length) {
    if (!version || length == 0) return NVML_ERROR_INVALID_ARGUMENT;
    std::snprintf(version, length, "550.54.14-cudametal");
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlSystemGetCudaDriverVersion(int *cudaDriverVersion) {
    if (!cudaDriverVersion) return NVML_ERROR_INVALID_ARGUMENT;
    *cudaDriverVersion = 12040;
    return NVML_SUCCESS;
}

const char *nvmlErrorString(nvmlReturn_t result) {
    switch (result) {
        case NVML_SUCCESS: return "Success";
        case NVML_ERROR_UNINITIALIZED: return "Uninitialized";
        case NVML_ERROR_INVALID_ARGUMENT: return "Invalid Argument";
        case NVML_ERROR_NOT_SUPPORTED: return "Not Supported";
        case NVML_ERROR_NO_PERMISSION: return "Insufficient Permissions";
        case NVML_ERROR_NOT_FOUND: return "Not Found";
        case NVML_ERROR_INSUFFICIENT_SIZE: return "Insufficient Size";
        default: return "Unknown Error";
    }
}

}  // extern "C"

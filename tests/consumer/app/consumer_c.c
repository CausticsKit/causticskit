#include <opencaustics/opencaustics.h>
#include <opencaustics/opencaustics_gpu.h>

#include <stdio.h>
#include <stdlib.h>

/* Every entry point, from C99. */
int main(void) {
    OCDeviceDesc desc;
    OCGpuDeviceDesc gpu_desc;
    OCDevice d, g;
    bool gpu;
    double bytes = -1.0;
    const char* message = NULL;
    ocDeviceDescInit(&desc);
    d = ocNewDevice(&desc);
    if (!d || ocGetVersion() != OC_VERSION)
        return 1;
    ocRetainDevice(d);
    ocReleaseDevice(d);
    if (ocGetDeviceError(d, &message) != OC_ERROR_NONE || !message)
        return 1;
    if (ocDeviceSupports(d, "no such feature") || !ocDeviceGetStat(d, "memory.bytes", &bytes) ||
        bytes != 0.0)
        return 1;
    ocGpuDeviceDescInit(&gpu_desc);
    g = ocNewGpuDevice(d, &gpu_desc);
    gpu = ocDeviceSupports(d, "gpu");
    if (gpu && !getenv("OC_CONSUMER_NO_CUDA_DEVICE")
            ? !g
            : g || ocGetDeviceError(NULL, NULL) !=
                       (gpu ? OC_ERROR_INVALID_ARGUMENT : OC_ERROR_UNSUPPORTED))
        return 1;
    ocReleaseDevice(g);
    ocReleaseDevice(d);
    desc.view_version = OC_VIEW_VERSION + 1;
    if (ocNewDevice(&desc) || ocGetDeviceError(NULL, NULL) != OC_ERROR_VERSION_MISMATCH)
        return 1;
    printf("OpenCaustics %s from C\n", ocGetVersionString());
    return 0;
}

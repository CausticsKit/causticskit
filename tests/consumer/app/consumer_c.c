#include <opencaustics/opencaustics.h>

#include <stdio.h>

/* Every entry point, from C99. */
int main(void) {
    OCDeviceDesc desc;
    OCDevice d;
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
    ocReleaseDevice(d);
    desc.view_version = OC_VIEW_VERSION + 1;
    if (ocNewDevice(&desc) || ocGetDeviceError(NULL, NULL) != OC_ERROR_VERSION_MISMATCH)
        return 1;
    printf("OpenCaustics %s from C\n", ocGetVersionString());
    return 0;
}

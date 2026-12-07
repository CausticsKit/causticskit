#include <causticskit/causticskit.h>
#include <causticskit/causticskit_gpu.h>

#include <stdio.h>
#include <stdlib.h>

/* Every entry point, from C99. */
int main(void) {
    CSKDeviceDesc desc;
    CSKGpuDeviceDesc gpu_desc;
    CSKDevice d, g;
    CSKGpuMapDesc map_desc;
    CSKGpuPhotonMap gmap;
    CSKGpuPhotonMapData gdata;
    CSKPhotonMap map;
    CSKGpuBeamMap gbeams;
    CSKGpuBeamMapData gbdata;
    CSKBeamMapDesc beam_desc;
    CSKBeamMap beams;
    CSKPassDesc pass_desc;
    CSKPass pass;
    bool gpu;
    double bytes = -1.0;
    const char* message = NULL;
    cskDeviceDescInit(&desc);
    d = cskNewDevice(&desc);
    if (!d || cskGetVersion() != CSK_VERSION)
        return 1;
    cskRetainDevice(d);
    cskReleaseDevice(d);
    if (cskGetDeviceError(d, &message) != CSK_ERROR_NONE || !message)
        return 1;
    if (cskDeviceSupports(d, "no such feature") || !cskDeviceGetStat(d, "memory.bytes", &bytes) ||
        bytes != 0.0)
        return 1;
    cskGpuDeviceDescInit(&gpu_desc);
    g = cskNewGpuDevice(d, &gpu_desc);
    gpu = cskDeviceSupports(d, "gpu");
    if (gpu && !getenv("CSK_CONSUMER_NO_CUDA_DEVICE")
            ? !g
            : g ||
                  cskGetDeviceError(NULL, NULL) != (gpu ? CSK_ERROR_DEVICE : CSK_ERROR_UNSUPPORTED))
        return 1;
    /* Arrays only: a device without OptiX makes no acceleration structure. */
    cskGpuMapDescInit(&map_desc);
    map_desc.accel = CSK_GPU_ACCEL_NONE;
    gmap = cskNewGpuPhotonMap(g ? g : d, &map_desc);
    map = cskNewPhotonMap(d);
    cskPhotonMapClear(map); /* a generation, so the upload copies */
    if (!gmap != !g ||
        (g && (!cskGpuPhotonMapUpload(gmap, map) || !cskGpuPhotonMapGetData(gmap, &gdata) ||
               gdata.count != 0 || gdata.generation == 0)))
        return 1;
    cskRetainGpuPhotonMap(gmap);
    cskReleaseGpuPhotonMap(gmap);
    cskGpuPhotonMapClear(gmap);
    cskReleaseGpuPhotonMap(gmap);
    cskReleasePhotonMap(map);
    gbeams = cskNewGpuBeamMap(g ? g : d, &map_desc);
    /* Built empty, so that it has a generation and the upload copies. */
    cskBeamMapDescInit(&beam_desc);
    beams = cskNewBeamMap(d, &beam_desc);
    cskPassDescInit(&pass_desc);
    pass_desc.kind = CSK_PASS_BEAMS;
    pass = cskNewPass(d, &pass_desc);
    if (!gbeams != !(g && cskDeviceSupports(d, "beams")) ||
        (gbeams && (!cskBeamMapBuild(beams, pass, 1.0f) || cskGpuBeamMapUpload(gbeams, NULL) ||
                    !cskGpuBeamMapUpload(gbeams, beams) || !cskGpuBeamMapGetData(gbeams, &gbdata) ||
                    gbdata.count != 0 || gbdata.generation == 0)))
        return 1;
    cskRetainGpuBeamMap(gbeams);
    cskReleaseGpuBeamMap(gbeams);
    cskGpuBeamMapClear(gbeams);
    cskReleaseGpuBeamMap(gbeams);
    cskBeamMapClear(beams);
    cskReleasePass(pass);
    cskReleaseBeamMap(beams);
    cskReleaseDevice(g);
    cskReleaseDevice(d);
    desc.view_version = CSK_VIEW_VERSION + 1;
    if (cskNewDevice(&desc) || cskGetDeviceError(NULL, NULL) != CSK_ERROR_VERSION_MISMATCH)
        return 1;
    printf("CausticsKit %s from C\n", cskGetVersionString());
    return 0;
}

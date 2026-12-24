#include <causticskit/causticskit.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Calls the C API from C99. */
int main(void) {
    CSKDeviceDesc desc;
    CSKGpuDeviceDesc gpu_desc;
    CSKDevice d, g;
    CSKPhotonMapDesc map_desc;
    CSKPhotonMap gmap, gbuilt;
    CSKPhotonMapData gdata, gbuilt_data;
    CSKDepositsDesc store_desc;
    CSKPhotonDeposits store;
    CSKCullMask cull;
    CSKGpuPhotonArrays arrays;
    CSKGpuBeamArrays beam_arrays;
    CSKPhotonMap map;
    CSKPhotonMapData data;
    CSKPhotonHeader deposits[3];
    CSKRadiusDesc radius;
    CSKBeamMap gbeams;
    CSKBeamMapData gbdata;
    CSKDepositsDesc gbeam_store_desc;
    CSKBeamDeposits gbeam_store;
    CSKBeamMapDesc gbeam_desc, beam_desc;
    CSKBeamMap beams;
    CSKDepositsDesc cpu_desc;
    CSKPhotonDeposits photons;
    CSKBeamDeposits beam_store;
    CSKEmitter emitter = {7, 0};
    CSKCaster caster = {9, {0.0f, 0.0f, 0.0f}, 1.0f};
    float prior = 1.0f;
    CSKGuideDesc guide_desc;
    CSKGuideData guide_data;
    CSKGuide guide;
    static const float xs[3] = {0.0f, 0.5f, 2.0f};
    int i;
    bool gpu;
    double bytes = -1.0;
    const char* message = NULL;
    cskDeviceDescInit(&desc);
    d = cskNewDevice(&desc);
    if (!d || cskRuntimeGetVersion() != CSK_VERSION)
        return 1;
    cskRetainDevice(d);
    cskReleaseDevice(d);
    if (cskDeviceGetError(d, &message) != CSK_ERROR_NONE || !message)
        return 1;
    if (cskDeviceSupports(d, "no such feature") || !cskDeviceGetStat(d, "memory.bytes", &bytes) ||
        bytes != 0.0)
        return 1;

    /* Deposits at x = 0, 0.5 and 2 under a Global radius of 1. */
    memset(deposits, 0, sizeof deposits);
    for (i = 0; i < 3; ++i)
        deposits[i].pos[0] = xs[i];
    cskDepositsDescInit(&cpu_desc);
    photons = cskNewPhotonDeposits(d, &cpu_desc);
    cskRadiusDescInit(&radius);
    radius.policy = CSK_RADIUS_GLOBAL;
    radius.r0 = 1.0f;
    map = cskNewPhotonMap(d, NULL);
    if (!cskPhotonDepositsAppend(photons, 0, deposits, NULL, NULL, 3) ||
        cskPhotonDepositsGetCount(photons) != 3 || !cskPhotonMapBuild(map, photons, &radius) ||
        cskPhotonDepositsGetCount(photons) != 0 || !cskPhotonMapGetData(map, &data) ||
        data.count != 3 || data.root.lo[0] != 0.0f || data.root.hi[0] != 2.0f)
        return 1;
    cskReleasePhotonDeposits(photons);

    /* A Pairs guide of one pair's 2 x 2 cells. */
    cskGuideDescInit(&guide_desc);
    guide_desc.kind = CSK_GUIDE_PAIRS;
    guide_desc.emitters = &emitter;
    guide_desc.n_emitters = 1;
    guide_desc.casters = &caster;
    guide_desc.n_casters = 1;
    guide_desc.weights = &prior;
    guide_desc.tile_res = 2;
    guide = cskNewGuide(d);
    if (!cskGuideBuild(guide, &guide_desc) || !cskGuideGetData(guide, &guide_data) ||
        guide_data.n_feedback != 4)
        return 1;
    cskReleaseGuide(guide);

    cskGpuDeviceDescInit(&gpu_desc);
    g = cskNewGpuDevice(d, &gpu_desc);
    gpu = cskDeviceSupports(d, "gpu");
    if (gpu && !getenv("CSK_CONSUMER_NO_CUDA_DEVICE")
            ? !g
            : g ||
                  cskDeviceGetError(NULL, NULL) != (gpu ? CSK_ERROR_DEVICE : CSK_ERROR_UNSUPPORTED))
        return 1;
    /* Arrays only: a device without OptiX makes no acceleration structure. Without a GPU
       device these are CPU objects, which refuse the GPU calls. */
    cskPhotonMapDescInit(&map_desc);
    map_desc.gpu.accel = CSK_GPU_ACCEL_NONE;
    gmap = cskNewPhotonMap(g ? g : d, &map_desc);
    if (!gmap || cskPhotonMapUpload(gmap, map) != !!g ||
        (g && (!cskPhotonMapGetData(gmap, &gdata) || gdata.count != 3 ||
               gdata.generation != data.generation)))
        return 1;
    /* The device builds from the host's arrays (here empty) and from an empty store. */
    gbuilt = cskNewPhotonMap(g ? g : d, &map_desc);
    cskDepositsDescInit(&store_desc);
    store_desc.slots = 1;
    store = cskNewPhotonDeposits(g ? g : d, &store_desc);
    cskGpuPhotonArraysInit(&arrays);
    if (!gbuilt || !store || cskPhotonMapBuildArrays(gbuilt, &arrays, &radius) != !!g ||
        (g && (!cskPhotonMapGetData(gbuilt, &gbuilt_data) || gbuilt_data.count != 0 ||
               gbuilt_data.generation <= gdata.generation)) ||
        !cskPhotonMapBuild(gbuilt, store, &radius) || !cskPhotonMapGetData(gbuilt, &gbuilt_data) ||
        gbuilt_data.count != 0)
        return 1;
    cskReleasePhotonDeposits(store);
    cull = cskNewCullMask(g ? g : d, 1.0f);
    if (!cull || !cskCullMaskClear(cull))
        return 1;
    cskReleaseCullMask(cull);
    cskReleasePhotonMap(gbuilt);
    cskRetainPhotonMap(gmap);
    cskReleasePhotonMap(gmap);
    cskPhotonMapClear(gmap);
    cskReleasePhotonMap(gmap);
    cskPhotonMapClear(map);
    cskReleasePhotonMap(map);
    cskBeamMapDescInit(&gbeam_desc);
    gbeam_desc.gpu.accel = CSK_GPU_ACCEL_NONE;
    gbeams = cskNewBeamMap(g ? g : d, &gbeam_desc);
    /* Built empty, so that it has a generation and the upload copies. */
    cskBeamMapDescInit(&beam_desc);
    beams = cskNewBeamMap(d, &beam_desc);
    beam_store = cskNewBeamDeposits(d, &cpu_desc);
    if (!gbeams != !cskDeviceSupports(d, "beams") ||
        (gbeams && (!cskBeamMapBuild(beams, beam_store) || cskBeamMapUpload(gbeams, NULL) ||
                    cskBeamMapUpload(gbeams, beams) != !!g ||
                    (g && (!cskBeamMapGetData(gbeams, &gbdata) || gbdata.count != 0 ||
                           gbdata.generation == 0)))))
        return 1;
    /* A device beam store, empty, and the map built over it. */
    cskDepositsDescInit(&gbeam_store_desc);
    gbeam_store_desc.slots = 1;
    gbeam_store = cskNewBeamDeposits(g ? g : d, &gbeam_store_desc);
    if (!gbeam_store || cskBeamDepositsCompact(gbeam_store) != !!g ||
        (gbeams && (!cskBeamMapBuild(gbeams, gbeam_store) || !cskBeamMapGetData(gbeams, &gbdata) ||
                    gbdata.count != 0)))
        return 1;
    /* And from the host's arrays, here empty. */
    cskGpuBeamArraysInit(&beam_arrays);
    if (gbeams && cskBeamMapBuildArrays(gbeams, &beam_arrays) != !!g)
        return 1;
    cskReleaseBeamDeposits(gbeam_store);
    cskRetainBeamMap(gbeams);
    cskReleaseBeamMap(gbeams);
    cskBeamMapClear(gbeams);
    cskReleaseBeamMap(gbeams);
    cskBeamMapClear(beams);
    cskReleaseBeamDeposits(beam_store);
    cskReleaseBeamMap(beams);
    cskReleaseDevice(g);
    cskReleaseDevice(d);
    desc.view_version = CSK_VIEW_VERSION + 1;
    if (cskNewDevice(&desc) || cskDeviceGetError(NULL, NULL) != CSK_ERROR_VERSION_MISMATCH)
        return 1;
    printf("CausticsKit %s from C\n", CSK_VERSION_STRING);
    return 0;
}

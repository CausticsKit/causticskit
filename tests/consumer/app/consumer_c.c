#include <causticskit/causticskit.h>
#include <causticskit/causticskit_gpu.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct Found {
    const CSKPhotonHeader* nodes;
    unsigned bits, visits; /* the sum of the host_bits visited, and the visits: 3 in 2 is
                              deposits 0 and 1, each once */
} Found;

static void found(void* user, uint32_t index, float weight) {
    Found* f = (Found*)user;
    (void)weight;
    f->bits += f->nodes[index].host_bits;
    ++f->visits;
}

/* Every entry point, from C99. */
int main(void) {
    CSKDeviceDesc desc;
    CSKGpuDeviceDesc gpu_desc;
    CSKDevice d, g;
    CSKGpuMapDesc map_desc;
    CSKGpuPhotonMap gmap, gbuilt;
    CSKGpuPhotonMapData gdata, gbuilt_data;
    CSKGpuDepositsDesc store_desc;
    CSKGpuDeposits store;
    CSKGpuCullMask gcull;
    CSKGpuDepositArrays arrays;
    CSKPhotonMap map;
    CSKPhotonMapData data;
    CSKPhotonHeader deposits[3];
    CSKRadiusDesc radius;
    CSKQuery query;
    Found f;
    CSKGpuBeamMap gbeams;
    CSKGpuBeamMapData gbdata;
    CSKGpuBeamsDesc gbeam_store_desc;
    CSKGpuBeams gbeam_store;
    CSKBeamMapDesc beam_desc;
    CSKBeamMap beams;
    CSKPassDesc pass_desc;
    CSKPass pass;
    CSKEmitter emitter = {7, 0};
    CSKCaster caster = {9, {0.0f, 0.0f, 0.0f}, 1.0f};
    float prior = 1.0f;
    CSKGuideDesc guide_desc;
    CSKGuideData guide_data;
    CSKGuide guide, copy;
    uint64_t credits[4] = {1, 2, 3, 4};
    unsigned char blob[256], again[256];
    size_t stored;
    static const float xs[3] = {0.0f, 0.5f, 2.0f};
    int i;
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

    /* Deposits at x = 0, 0.5 and 2 under a Global radius of 1: a gather at the origin finds
       the first two (PLAN.md: the ABI tests call cskPhotonMapGather). */
    memset(deposits, 0, sizeof deposits);
    for (i = 0; i < 3; ++i) {
        deposits[i].pos[0] = xs[i];
        deposits[i].host_bits = (uint16_t)(1u << i);
    }
    cskPassDescInit(&pass_desc);
    pass = cskNewPass(d, &pass_desc);
    cskRadiusDescInit(&radius);
    radius.policy = CSK_RADIUS_GLOBAL;
    radius.r0 = 1.0f;
    map = cskNewPhotonMap(d);
    if (!cskPassAppend(pass, 0, deposits, NULL, NULL, 3) || cskPassCount(pass) != 3 ||
        !cskPhotonMapBuild(map, pass, &radius) || cskPassCount(pass) != 0 ||
        !cskPhotonMapGetData(map, &data) || data.count != 3)
        return 1;
    cskReleasePass(pass);
    memset(&query, 0, sizeof query);
    f.nodes = data.nodes;
    f.bits = f.visits = 0;
    if (!cskPhotonMapGather(map, &query, CSK_KERNEL_UNIFORM, found, &f) || f.bits != 3u ||
        f.visits != 2u)
        return 1;

    /* A Pairs guide's credits, stored and loaded into a guide built from the same desc. */
    cskGuideDescInit(&guide_desc);
    guide_desc.kind = CSK_GUIDE_PAIRS;
    guide_desc.emitters = &emitter;
    guide_desc.n_emitters = 1;
    guide_desc.casters = &caster;
    guide_desc.n_casters = 1;
    guide_desc.weights = &prior;
    guide_desc.tile_res = 2;
    guide = cskNewGuide(d);
    copy = cskNewGuide(d);
    if (!cskGuideBuild(guide, &guide_desc) || !cskGuideBuild(copy, &guide_desc) ||
        !cskGuideGetData(guide, &guide_data) || guide_data.n_feedback != 4 ||
        !cskGuideAddFeedback(guide, CSK_CHANNEL_SURFACE, credits, 4) ||
        memcmp(guide_data.feedback_surface, credits, sizeof credits) != 0 ||
        (stored = cskGuideStore(guide, blob, sizeof blob)) == 0 || stored > sizeof blob ||
        !cskGuideLoad(copy, blob, stored) || cskGuideStore(copy, again, sizeof again) != stored ||
        memcmp(blob, again, stored) != 0)
        return 1;
    cskReleaseGuide(copy);
    cskReleaseGuide(guide);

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
    if (!gmap != !g ||
        (g && (!cskGpuPhotonMapUpload(gmap, map) || !cskGpuPhotonMapGetData(gmap, &gdata) ||
               gdata.count != 3 || gdata.generation != data.generation)))
        return 1;
    /* The device builds: over the uploaded nodes, as device code could leave them, into kd
       order, then over an empty store. Without a GPU device each object is refused and each
       build false. */
    gbuilt = cskNewGpuPhotonMap(g ? g : d, &map_desc);
    cskGpuDepositsDescInit(&store_desc);
    store_desc.slots = 1;
    store = cskNewGpuDeposits(g ? g : d, &store_desc);
    memset(&arrays, 0, sizeof arrays);
    arrays.size = sizeof arrays;
    if (g) {
        arrays.nodes = gdata.nodes;
        arrays.count = gdata.count;
    }
    if (!gbuilt != !g || !store != !g || cskGpuPhotonMapBuild(gbuilt, &arrays, &radius) != !!g ||
        (g && (!cskGpuPhotonMapGetData(gbuilt, &gbuilt_data) || gbuilt_data.count != 3 ||
               gbuilt_data.generation <= gdata.generation)) ||
        cskGpuPhotonMapBuildDeposits(gbuilt, store, &radius) != !!g ||
        (g && (!cskGpuPhotonMapGetData(gbuilt, &gbuilt_data) || gbuilt_data.count != 0)))
        return 1;
    cskReleaseGpuDeposits(store);
    /* A GPU cull mask: device memory for the host's device code, or refused. */
    gcull = cskNewGpuCullMask(g ? g : d, 1.0f);
    if (!gcull != !g)
        return 1;
    cskReleaseGpuCullMask(gcull);
    cskReleaseGpuPhotonMap(gbuilt);
    cskRetainGpuPhotonMap(gmap);
    cskReleaseGpuPhotonMap(gmap);
    cskGpuPhotonMapClear(gmap);
    cskReleaseGpuPhotonMap(gmap);
    cskPhotonMapClear(map);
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
    /* A device beam store, empty, and the map built over it. */
    cskGpuBeamsDescInit(&gbeam_store_desc);
    gbeam_store_desc.slots = 1;
    gbeam_store = cskNewGpuBeams(g ? g : d, &gbeam_store_desc);
    if (!gbeam_store != !g || cskGpuBeamsCompact(gbeam_store) != !!g ||
        (gbeams && (!cskGpuBeamMapBuildBeams(gbeams, gbeam_store, 1.0f) ||
                    !cskGpuBeamMapGetData(gbeams, &gbdata) || gbdata.count != 0)))
        return 1;
    cskReleaseGpuBeams(gbeam_store);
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

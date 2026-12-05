#include <opencaustics/opencaustics.h>
#include <opencaustics/opencaustics_gpu.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct Found {
    const OCPhotonHeader* nodes;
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
    OCDeviceDesc desc;
    OCGpuDeviceDesc gpu_desc;
    OCDevice d, g;
    OCGpuMapDesc map_desc;
    OCGpuPhotonMap gmap, gbuilt;
    OCGpuPhotonMapData gdata, gbuilt_data;
    OCGpuDepositsDesc store_desc;
    OCGpuDeposits store;
    OCGpuDepositArrays arrays;
    OCPhotonMap map;
    OCPhotonMapData data;
    OCPhotonHeader deposits[3];
    OCRadiusDesc radius;
    OCQuery query;
    Found f;
    OCGpuBeamMap gbeams;
    OCGpuBeamMapData gbdata;
    OCBeamMapDesc beam_desc;
    OCBeamMap beams;
    OCPassDesc pass_desc;
    OCPass pass;
    OCEmitter emitter = {7, 0};
    OCCaster caster = {9, {0.0f, 0.0f, 0.0f}, 1.0f};
    float prior = 1.0f;
    OCGuideDesc guide_desc;
    OCGuideData guide_data;
    OCGuide guide, copy;
    uint64_t credits[4] = {1, 2, 3, 4};
    unsigned char blob[256], again[256];
    size_t stored;
    static const float xs[3] = {0.0f, 0.5f, 2.0f};
    int i;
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

    /* Deposits at x = 0, 0.5 and 2 under a Global radius of 1: a gather at the origin finds
       the first two (PLAN.md: the ABI tests call ocPhotonMapGather). */
    memset(deposits, 0, sizeof deposits);
    for (i = 0; i < 3; ++i) {
        deposits[i].pos[0] = xs[i];
        deposits[i].host_bits = (uint16_t)(1u << i);
    }
    ocPassDescInit(&pass_desc);
    pass = ocNewPass(d, &pass_desc);
    ocRadiusDescInit(&radius);
    radius.policy = OC_RADIUS_GLOBAL;
    radius.r0 = 1.0f;
    map = ocNewPhotonMap(d);
    if (!ocPassAppend(pass, 0, deposits, NULL, NULL, 3) || ocPassCount(pass) != 3 ||
        !ocPhotonMapBuild(map, pass, &radius) || ocPassCount(pass) != 0 ||
        !ocPhotonMapGetData(map, &data) || data.count != 3)
        return 1;
    ocReleasePass(pass);
    memset(&query, 0, sizeof query);
    f.nodes = data.nodes;
    f.bits = f.visits = 0;
    if (!ocPhotonMapGather(map, &query, OC_KERNEL_UNIFORM, found, &f) || f.bits != 3u ||
        f.visits != 2u)
        return 1;

    /* A Pairs guide's credits, stored and loaded into a guide built from the same desc. */
    ocGuideDescInit(&guide_desc);
    guide_desc.kind = OC_GUIDE_PAIRS;
    guide_desc.emitters = &emitter;
    guide_desc.n_emitters = 1;
    guide_desc.casters = &caster;
    guide_desc.n_casters = 1;
    guide_desc.weights = &prior;
    guide_desc.tile_res = 2;
    guide = ocNewGuide(d);
    copy = ocNewGuide(d);
    if (!ocGuideBuild(guide, &guide_desc) || !ocGuideBuild(copy, &guide_desc) ||
        !ocGuideGetData(guide, &guide_data) || guide_data.n_feedback != 4 ||
        !ocGuideAddFeedback(guide, OC_CHANNEL_SURFACE, credits, 4) ||
        memcmp(guide_data.feedback_surface, credits, sizeof credits) != 0 ||
        (stored = ocGuideStore(guide, blob, sizeof blob)) == 0 || stored > sizeof blob ||
        !ocGuideLoad(copy, blob, stored) || ocGuideStore(copy, again, sizeof again) != stored ||
        memcmp(blob, again, stored) != 0)
        return 1;
    ocReleaseGuide(copy);
    ocReleaseGuide(guide);

    ocGpuDeviceDescInit(&gpu_desc);
    g = ocNewGpuDevice(d, &gpu_desc);
    gpu = ocDeviceSupports(d, "gpu");
    if (gpu && !getenv("OC_CONSUMER_NO_CUDA_DEVICE")
            ? !g
            : g || ocGetDeviceError(NULL, NULL) != (gpu ? OC_ERROR_DEVICE : OC_ERROR_UNSUPPORTED))
        return 1;
    /* Arrays only: a device without OptiX makes no acceleration structure. */
    ocGpuMapDescInit(&map_desc);
    map_desc.accel = OC_GPU_ACCEL_NONE;
    gmap = ocNewGpuPhotonMap(g ? g : d, &map_desc);
    if (!gmap != !g ||
        (g && (!ocGpuPhotonMapUpload(gmap, map) || !ocGpuPhotonMapGetData(gmap, &gdata) ||
               gdata.count != 3 || gdata.generation != data.generation)))
        return 1;
    /* GL9's device builds: over the uploaded nodes, as device code could leave them, then over
       an empty store. Without a GPU device each object is refused and each build false. */
    gbuilt = ocNewGpuPhotonMap(g ? g : d, &map_desc);
    ocGpuDepositsDescInit(&store_desc);
    store_desc.slots = 1;
    store = ocNewGpuDeposits(g ? g : d, &store_desc);
    memset(&arrays, 0, sizeof arrays);
    arrays.size = sizeof arrays;
    if (g) {
        arrays.nodes = gdata.nodes;
        arrays.count = gdata.count;
    }
    if (!gbuilt != !g || !store != !g || ocGpuPhotonMapBuild(gbuilt, &arrays, &radius) != !!g ||
        (g && (!ocGpuPhotonMapGetData(gbuilt, &gbuilt_data) || gbuilt_data.count != 3 ||
               gbuilt_data.kd != 0 || gbuilt_data.generation <= gdata.generation)) ||
        ocGpuPhotonMapBuildDeposits(gbuilt, store, &radius) != !!g ||
        (g && (!ocGpuPhotonMapGetData(gbuilt, &gbuilt_data) || gbuilt_data.count != 0)))
        return 1;
    ocReleaseGpuDeposits(store);
    ocReleaseGpuPhotonMap(gbuilt);
    ocRetainGpuPhotonMap(gmap);
    ocReleaseGpuPhotonMap(gmap);
    ocGpuPhotonMapClear(gmap);
    ocReleaseGpuPhotonMap(gmap);
    ocPhotonMapClear(map);
    ocReleasePhotonMap(map);
    gbeams = ocNewGpuBeamMap(g ? g : d, &map_desc);
    /* Built empty, so that it has a generation and the upload copies. */
    ocBeamMapDescInit(&beam_desc);
    beams = ocNewBeamMap(d, &beam_desc);
    ocPassDescInit(&pass_desc);
    pass_desc.kind = OC_PASS_BEAMS;
    pass = ocNewPass(d, &pass_desc);
    if (!gbeams != !(g && ocDeviceSupports(d, "beams")) ||
        (gbeams && (!ocBeamMapBuild(beams, pass, 1.0f) || ocGpuBeamMapUpload(gbeams, NULL) ||
                    !ocGpuBeamMapUpload(gbeams, beams) || !ocGpuBeamMapGetData(gbeams, &gbdata) ||
                    gbdata.count != 0 || gbdata.generation == 0)))
        return 1;
    ocRetainGpuBeamMap(gbeams);
    ocReleaseGpuBeamMap(gbeams);
    ocGpuBeamMapClear(gbeams);
    ocReleaseGpuBeamMap(gbeams);
    ocBeamMapClear(beams);
    ocReleasePass(pass);
    ocReleaseBeamMap(beams);
    ocReleaseDevice(g);
    ocReleaseDevice(d);
    desc.view_version = OC_VIEW_VERSION + 1;
    if (ocNewDevice(&desc) || ocGetDeviceError(NULL, NULL) != OC_ERROR_VERSION_MISMATCH)
        return 1;
    printf("OpenCaustics %s from C\n", ocGetVersionString());
    return 0;
}

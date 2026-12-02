#include <opencaustics/opencaustics.hpp>

#include <atomic>
#include <string>
#include <vector>

#include <gtest/gtest.h>

OC_NAMESPACE_USE

TEST(Device, Version) {
    EXPECT_EQ(ocGetVersion(), uint32_t(OC_VERSION));
    EXPECT_STREQ(ocGetVersionString(), OC_VERSION_STRING);
    EXPECT_TRUE(OC_VERSION_GREATER_EQUAL(OC_VERSION_MAJOR, OC_VERSION_MINOR, 0));
    EXPECT_FALSE(OC_VERSION_GREATER_EQUAL(OC_VERSION_MAJOR, OC_VERSION_MINOR + 1, 0));
}

TEST(Device, CreateAndSupports) {
    oc::Device d(oc::DeviceDesc::defaults());
    ASSERT_TRUE(d);
    EXPECT_EQ(d.supports("beams"), OC_ENABLE_BEAMS != 0);
    EXPECT_FALSE(d.supports("no such feature"));
    EXPECT_EQ(d.error(), OC_ERROR_NONE);
    EXPECT_EQ(d.stat("memory.bytes"), 0.0);
}

TEST(Device, RefusesAnotherViewVersion) {
    struct Seen {
        OCError code = OC_ERROR_NONE;
    } seen;
    oc::DeviceDesc dd;
    dd.view_version = OC_VIEW_VERSION + 1;
    dd.error = [](void* u, OCError c, OCSeverity, char const*) { static_cast<Seen*>(u)->code = c; };
    dd.error_user = &seen;
    EXPECT_EQ(ocNewDevice(&dd), nullptr);
    EXPECT_EQ(seen.code, OC_ERROR_VERSION_MISMATCH);
}

TEST(Device, RefusesUninitializedDesc) {
    OCDeviceDesc dd{};
    EXPECT_EQ(ocNewDevice(&dd), nullptr);
    EXPECT_EQ(ocGetDeviceError(nullptr, nullptr), OC_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(ocNewDevice(nullptr), nullptr);
}

// Without a callback, the creation error is the thread's (Embree, OIDN).
TEST(Device, CreationErrorWithoutCallback) {
    oc::DeviceDesc dd;
    dd.view_version = OC_VIEW_VERSION + 1;
    oc::Device d(dd);
    EXPECT_FALSE(d);
    std::string m;
    EXPECT_EQ(d.error(&m), OC_ERROR_VERSION_MISMATCH);
    EXPECT_FALSE(m.empty());
    EXPECT_EQ(d.error(), OC_ERROR_NONE); // cleared

    oc::DeviceDesc neg;
    neg.memory_budget = -1;
    EXPECT_FALSE(oc::Device(neg));
    EXPECT_EQ(ocGetDeviceError(nullptr, nullptr), OC_ERROR_INVALID_ARGUMENT);
}

TEST(Device, RetainRelease) {
    oc::Device a(oc::DeviceDesc::defaults());
    oc::Device b = a; // retains
    a = oc::Device();
    EXPECT_TRUE(b);
    EXPECT_EQ(b.error(), OC_ERROR_NONE);
}

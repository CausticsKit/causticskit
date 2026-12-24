// A tree built on a GPU device (gpu_tree.cu) over photons, beam pieces or window pieces.
#pragma once

#include <string>

#include "gpu_device.h"

CSK_NAMESPACE_BEGIN
namespace detail {

// A tree over n > 0 items, with the scratch memory of its build. Each call queues work on the
// device's stream, or throws a Failure whose message begins with `at`.
class GpuTree {
  public:
    // Orders the items (PhotonHeaders by position, or Boxes by centre) into leaves of at most
    // `most` items, and waits for the number of leaves.
    template <class Item>
    GpuTree(CSKDeviceImpl* d, Item const* items, uint32_t n, uint32_t most, std::string at);

    // Copies the rows `from` (`bytes` per item) to `to` in the tree's order, `pitch` bytes apart.
    void rows(void const* from, uint32_t bytes, void* to, std::size_t pitch) const;
    // Builds the nodes and the root over PhotonBalls in tree order, or Boxes in the caller's order.
    template <class Item> void climb(Item const* items);
    // Waits for the stream and returns the root.
    PhotonBox root() const;

    TreeOrder order;
    DeviceMemory nodes;
    uint32_t node_count() const { return leaves_ - 1; }

  private:
    CSKDeviceImpl* const device_;
    uint32_t const n_;
    uint32_t leaves_ = 0;
    std::string const at_;
    DeviceMemory scratch_;
};

} // namespace detail
CSK_NAMESPACE_END

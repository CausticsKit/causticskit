#include "gpu_tree.h"

#include "tree.h"

CSK_NAMESPACE_BEGIN
namespace detail {

template <class Item>
GpuTree::GpuTree(CSKDeviceImpl* d, Item const* items, uint32_t n, uint32_t most, std::string at)
    : device_(d), n_(n), at_(std::move(at)) {
    if (n > kMaxItems)
        throw Failure(CSK_ERROR_CAPACITY, at_ + ": more items than it holds (2^27)");
    std::size_t bytes = 0;
    check_cuda(tree_order_bytes(n, bytes), at_.c_str());
    scratch_.allocate(d, bytes, alignof(PhotonBox), at_.c_str());
    TreeFound found{};
    for (bool twice : {false, true})
        if (!twice || slows(found.crowd, n)) {
            check_cuda(
                tree_order(items, n, most, twice, scratch_.get(), order, d->gpu->desc.stream),
                at_.c_str());
            read_back(d, &found, order.found, sizeof(found));
        }
    leaves_ = found.leaves;
    nodes.allocate(d, node_count() * sizeof(PhotonNode), alignof(PhotonNode), at_.c_str());
}
template GpuTree::GpuTree(CSKDeviceImpl*, PhotonHeader const*, uint32_t, uint32_t, std::string);
template GpuTree::GpuTree(CSKDeviceImpl*, Box const*, uint32_t, uint32_t, std::string);

void GpuTree::rows(void const* from, uint32_t bytes, void* to, std::size_t pitch) const {
    if (bytes)
        check_cuda(tree_rows(from, bytes, order, n_, to, pitch, device_->gpu->desc.stream),
                   at_.c_str());
}

template <class Item> void GpuTree::climb(Item const* items) {
    check_cuda(tree_climb(items, order, n_, leaves_, static_cast<PhotonNode*>(nodes.get()),
                          device_->gpu->desc.stream),
               at_.c_str());
}
template void GpuTree::climb(PhotonBall const*);
template void GpuTree::climb(Box const*);

PhotonBox GpuTree::root() const {
    PhotonBox root;
    read_back(device_, &root, order.root, sizeof(root));
    return root;
}

} // namespace detail
CSK_NAMESPACE_END

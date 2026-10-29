#include "sx/npu_backend.h"

#include <xrt/xrt_device.h>
#include <xrt/xrt_bo.h>
#include <xrt/experimental/xrt_xclbin.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>

#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

namespace sx {

struct NpuXrtBackend::Impl {
  struct Slot {
    std::unique_ptr<xrt::bo> a, b, c;
    std::vector<std::unique_ptr<xrt::bo>> rtp;
    std::unique_ptr<xrt::run> run;
    size_t a_size = 0, b_size = 0, c_size = 0;
  };

  xrt::device device;
  xrt::xclbin xclbin;
  xrt::hw_context context;
  xrt::kernel kernel;
  std::vector<uint32_t> instr;
  std::unique_ptr<xrt::bo> bo_instr;
  bool instr_synced = false;
  Slot slots[2];

  void ensure_instr() {
    if (bo_instr) return;
    const size_t bytes = instr.size() * sizeof(uint32_t);
    bo_instr = std::make_unique<xrt::bo>(device, bytes, XCL_BO_FLAGS_CACHEABLE, kernel.group_id(1));
    std::memcpy(bo_instr->map(), instr.data(), bytes);
    bo_instr->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    instr_synced = true;
  }

  void ensure_slot(int s, size_t a_size, size_t b_size, size_t c_size) {
    auto& sl = slots[s];
    if (sl.a) return;
    sl.a = std::make_unique<xrt::bo>(device, a_size, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(3));
    sl.b = std::make_unique<xrt::bo>(device, b_size, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(4));
    sl.c = std::make_unique<xrt::bo>(device, c_size, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(5));
    for (unsigned i = 0; i < 2; ++i) {
      try {
        sl.rtp.emplace_back(std::make_unique<xrt::bo>(device, 2 * sizeof(int32_t),
            XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(6 + i)));
      } catch (...) { break; }
    }
    sl.run = std::make_unique<xrt::run>(kernel);
    sl.a_size = a_size; sl.b_size = b_size; sl.c_size = c_size;
  }
};

NpuXrtBackend::NpuXrtBackend() : impl_(std::make_unique<Impl>()) {}
NpuXrtBackend::~NpuXrtBackend() = default;

bool NpuXrtBackend::open(const std::string& xclbin_path,
                         const std::string& insts_path,
                         std::string* error) {
  try {
    FILE* f = std::fopen(insts_path.c_str(), "rb");
    if (!f) { if (error) *error = "open insts failed"; return false; }
    std::fseek(f, 0, SEEK_END);
    long bytes = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    impl_->instr.resize(bytes / 4);
    size_t got = std::fread(impl_->instr.data(), 1, bytes, f);
    std::fclose(f);
    if (got != (size_t)bytes) { if (error) *error = "read insts failed"; return false; }

    bool found = false;
    for (unsigned i = 0; i < 8; ++i) {
      try { impl_->device = xrt::device(i); found = true; break; }
      catch (...) { }
    }
    if (!found) { if (error) *error = "no NPU device"; return false; }

    impl_->xclbin = xrt::xclbin(xclbin_path);
    impl_->device.register_xclbin(impl_->xclbin);
    impl_->context = xrt::hw_context(impl_->device, impl_->xclbin.get_uuid());
    auto kernels = impl_->xclbin.get_kernels();
    if (kernels.empty()) { if (error) *error = "no kernel"; return false; }
    impl_->kernel = xrt::kernel(impl_->context, kernels[0].get_name());
    impl_->ensure_instr();
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

bool NpuXrtBackend::start(int slot, int M, int N, int K,
                          const int8_t* a, const int8_t* b,
                          std::string* error) {
  try {
    if (slot < 0 || slot > 1) { if (error) *error = "bad slot"; return false; }
    const size_t a_size = (size_t)M * K;
    const size_t b_size = (size_t)K * N;
    const size_t c_size = (size_t)M * N * sizeof(int32_t);
    impl_->ensure_slot(slot, a_size, b_size, c_size);
    auto& sl = impl_->slots[slot];
    if (a_size != sl.a_size || b_size != sl.b_size) { if (error) *error = "BO size mismatch"; return false; }
    std::memcpy(sl.a->map(), a, a_size);
    std::memcpy(sl.b->map(), b, b_size);
    // C is device-written: the whole-array design zeroes every output tile with
    // its on-device zero kernel before accumulating, so the host-side memset is
    // redundant (12.5 us per 1 MiB on host-b) and is not needed. The C->device
    // sync below must stay: it is what pins/faults the host pages for the DMA.
    sl.a->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    sl.b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    sl.c->sync(XCL_BO_SYNC_BO_TO_DEVICE);

    auto& run = *sl.run;
    run.set_arg(0, 3u);
    run.set_arg(1, *impl_->bo_instr);
    run.set_arg(2, (uint32_t)impl_->instr.size());
    run.set_arg(3, *sl.a);
    run.set_arg(4, *sl.b);
    run.set_arg(5, *sl.c);
    for (unsigned i = 0; i < sl.rtp.size(); ++i) run.set_arg(6 + i, *sl.rtp[i]);
    run.start();
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

bool NpuXrtBackend::wait(int slot, int32_t* c, std::string* error) {
  try {
    if (slot < 0 || slot > 1) { if (error) *error = "bad slot"; return false; }
    auto& sl = impl_->slots[slot];
    if (!sl.c) { if (error) *error = "slot not started"; return false; }
    sl.run->wait();
    sl.c->sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    std::memcpy(c, sl.c->map(), sl.c_size);
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

bool NpuXrtBackend::run(int M, int N, int K,
                        const int8_t* a,
                        const int8_t* b,
                        int32_t* c,
                        std::string* error) {
  if (!start(0, M, N, K, a, b, error)) return false;
  return wait(0, c, error);
}

}  // namespace sx

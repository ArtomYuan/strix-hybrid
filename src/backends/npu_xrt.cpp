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
  xrt::device device;
  xrt::xclbin xclbin;
  xrt::hw_context context;
  xrt::kernel kernel;
  std::vector<uint32_t> instr;
  size_t a_size = 0, b_size = 0, c_size = 0;
  std::unique_ptr<xrt::bo> bo_instr, bo_a, bo_b, bo_c;
  std::vector<std::unique_ptr<xrt::bo>> bo_rtp;
  std::unique_ptr<xrt::run> run;
  bool instr_synced = false;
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
    impl_->run = std::make_unique<xrt::run>(impl_->kernel);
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
  try {
    const size_t a_size = (size_t)M * K;
    const size_t b_size = (size_t)K * N;
    const size_t c_size = (size_t)M * N * sizeof(int32_t);
    const size_t instr_bytes = impl_->instr.size() * sizeof(uint32_t);

    if (!impl_->bo_instr) {
      impl_->bo_instr = std::make_unique<xrt::bo>(impl_->device, instr_bytes,
          XCL_BO_FLAGS_CACHEABLE, impl_->kernel.group_id(1));
      impl_->bo_a = std::make_unique<xrt::bo>(impl_->device, a_size,
          XRT_BO_FLAGS_HOST_ONLY, impl_->kernel.group_id(3));
      impl_->bo_b = std::make_unique<xrt::bo>(impl_->device, b_size,
          XRT_BO_FLAGS_HOST_ONLY, impl_->kernel.group_id(4));
      impl_->bo_c = std::make_unique<xrt::bo>(impl_->device, c_size,
          XRT_BO_FLAGS_HOST_ONLY, impl_->kernel.group_id(5));
      for (unsigned i = 0; i < 2; ++i) {
        try {
          impl_->bo_rtp.emplace_back(std::make_unique<xrt::bo>(impl_->device,
              2 * sizeof(int32_t), XRT_BO_FLAGS_HOST_ONLY, impl_->kernel.group_id(6 + i)));
        } catch (...) { break; }
      }
      impl_->a_size = a_size; impl_->b_size = b_size; impl_->c_size = c_size;
    }

    if (a_size != impl_->a_size || b_size != impl_->b_size) {
      if (error) *error = "BO size mismatch";
      return false;
    }

    if (!impl_->instr_synced) {
      std::memcpy(impl_->bo_instr->map(), impl_->instr.data(), instr_bytes);
      impl_->bo_instr->sync(XCL_BO_SYNC_BO_TO_DEVICE);
      impl_->instr_synced = true;
    }
    std::memcpy(impl_->bo_a->map(), a, a_size);
    std::memcpy(impl_->bo_b->map(), b, b_size);
    std::memset(impl_->bo_c->map(), 0, c_size);
    impl_->bo_a->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    impl_->bo_b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    impl_->bo_c->sync(XCL_BO_SYNC_BO_TO_DEVICE);

    auto& run = *impl_->run;
    run.set_arg(0, 3u);
    run.set_arg(1, *impl_->bo_instr);
    run.set_arg(2, (uint32_t)impl_->instr.size());
    run.set_arg(3, *impl_->bo_a);
    run.set_arg(4, *impl_->bo_b);
    run.set_arg(5, *impl_->bo_c);
    for (unsigned i = 0; i < impl_->bo_rtp.size(); ++i)
      run.set_arg(6 + i, *impl_->bo_rtp[i]);
    run.start();
    run.wait();

    impl_->bo_c->sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    std::memcpy(c, impl_->bo_c->map(), c_size);
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

}  // namespace sx

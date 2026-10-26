#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace sx {

// NPU backend interface. The engine owns the contract; XRT is one implementation.
class NpuBackend {
 public:
  virtual ~NpuBackend() = default;

  virtual bool open(const std::string& xclbin,
                    const std::string& insts,
                    std::string* error) = 0;

  // A: M x K int8, row-major. B: K x N int8, row-major. C: M x N int32.
  virtual bool run(int M, int N, int K,
                   const int8_t* a,
                   const int8_t* b,
                   int32_t* c,
                   std::string* error) = 0;
};

class NpuXrtBackend : public NpuBackend {
 public:
  NpuXrtBackend();
  ~NpuXrtBackend() override;

  bool open(const std::string& xclbin,
            const std::string& insts,
            std::string* error) override;

  bool run(int M, int N, int K,
           const int8_t* a,
           const int8_t* b,
           int32_t* c,
           std::string* error) override;

  bool start(int slot, int M, int N, int K,
             const int8_t* a, const int8_t* b, std::string* error);
  bool wait(int slot, int32_t* c, std::string* error);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sx

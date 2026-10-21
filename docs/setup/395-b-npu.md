# 395-B NPU bring-up

**Target:** `host-b` (10.0.0.11), Ryzen AI MAX+ 395, Ubuntu 26.04.1, kernel 7.0.0-38.

## 1. Enable IOMMU

`amdxdna` needs SVA, which requires the AMD IOMMU. The machine was booting with `amd_iommu=off`.

Edit `/etc/default/grub`:

```diff
-GRUB_CMDLINE_LINUX="amd_iommu=off"
+GRUB_CMDLINE_LINUX="amd_iommu=on iommu=pt"
```

Then:

```bash
sudo update-grub
sudo reboot
```

Verify:

```bash
cat /proc/cmdline   # must contain amd_iommu=on iommu=pt
```

## 2. Install XRT

```bash
sudo apt-get install -y libxrt-npu2 libxrt-utils-npu libxrt-dev
xrt-smi examine
```

Expected: `Device(s) Present` shows `RyzenAI-npu5`.

## 3. Raise memlock

XRT maps 64 MB device buffers. With the default 8 MB `RLIMIT_MEMLOCK`, `xrt-smi` and IRON fail with:

```text
mmap(... len=67108864 ...) failed (err=-11): Resource temporarily unavailable
```

Create `/etc/security/limits.d/99-xrt-npu.conf`:

```text
@render soft memlock unlimited
@render hard memlock unlimited
user soft memlock unlimited
user hard memlock unlimited
```

Re-login and verify `ulimit -l` reports `unlimited`.

## 4. IRON / MLIR-AIE

IRON requires Python 3.12, while Ubuntu 26.04 ships 3.14. Install a 3.12 interpreter with `uv`, then use the repo's installer:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
~/.local/bin/uv python install 3.12

git clone --depth 1 https://github.com/Xilinx/mlir-aie.git ~/source/mlir-aie
cd ~/source/mlir-aie
git fetch --tags --depth=1
git checkout v1.3.4

export PATH=$HOME/.local/bin:$HOME/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu/bin:$PATH
source utils/env_install.sh --latest
```

## 5. Build pyxrt for Python 3.12

The Ubuntu package ships `pyxrt` for 3.14 only. Build it from XRT at the matching tag:

```bash
sudo apt-get install -y uuid-dev libboost-dev

git clone --depth 1 https://github.com/Xilinx/XRT.git ~/source/XRT
cd ~/source/XRT
git fetch --depth 1 origin tag 2.21.75
git checkout 2.21.75

source ~/source/mlir-aie/ironenv/bin/activate
pip install pybind11

PYINC=$(python -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
PBINC=$(python -c 'import pybind11; print(pybind11.get_include())')
g++ -O2 -shared -fPIC -std=c++17 \
  -I"$PYINC" -I"$PBINC" -I/usr/include/xrt \
  ~/source/XRT/src/python/pybind11/src/pyxrt.cpp \
  -L/usr/lib/x86_64-linux-gnu -lxrt_coreutil -luuid -lpthread \
  -o ~/source/mlir-aie/ironenv/lib/python3.12/site-packages/pyxrt$(python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
```

## 6. Smoke test

```bash
cd ~/source/mlir-aie/programming_examples/getting_started/00_memcpy
source ~/source/mlir-aie/ironenv/bin/activate
export PATH=$HOME/source/mlir-aie/ironenv/lib/python3.12/site-packages/mlir_aie/bin:$HOME/source/mlir-aie/ironenv/lib/python3.12/site-packages/llvm-aie/bin:$PATH
export LD_LIBRARY_PATH=$HOME/source/mlir-aie/ironenv/lib/python3.12/site-packages/mlir_aie/lib:
python3 memcpy.py
```

Expected: `PASS!` and `Effective bandwidth (NPU avg)` around 76 GB/s.

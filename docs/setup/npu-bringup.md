# NPU bring-up（Ryzen AI MAX+ 395 / gfx1151）

> **前提（哪个环境）：** 本文的步骤与错误文本来自一台 Ryzen AI MAX+ 395（`gfx1151`）的 Ubuntu 26.04.1、
> kernel 7.0.0-38。换机型或换发行版内核，第 1、3 节的坑可能出现也可能不出现，第 6 节必须重跑。
> **占位：** `<mlir-aie-src>`、`<xrt-src>`、`<venv>` 按你自己的目录替换——绝对路径不入库
> （`documents/environment-independent`，agent-ready-repo-spec 3.3.0，tag v3.3.0 已发布）。

NPU 不在第一版关键路径上（ADR-0009），这份文档是背景资料：把工具链搭起来需要的步骤，
以及两处**不看就会踩**的坑。

## 1. IOMMU 默认是关的

**事实：** `amdxdna` 需要 SVA，进而需要 AMD IOMMU；该机型出厂 `cmdline` 带 `amd_iommu=off`，
NPU 设备能列出来但无法映射。

改 `/etc/default/grub`：

```diff
-GRUB_CMDLINE_LINUX="amd_iommu=off"
+GRUB_CMDLINE_LINUX="amd_iommu=on iommu=pt"
```

```bash
sudo update-grub && sudo reboot
cat /proc/cmdline     # 必须含 amd_iommu=on iommu=pt
```

## 2. 装 XRT

```bash
sudo apt-get install -y libxrt-npu2 libxrt-utils-npu libxrt-dev
xrt-smi examine       # Device(s) Present 应显示 RyzenAI-npu5
```

## 3. memlock 只有 8 MB 会让 XRT 失败

**事实：** XRT 映射 64 MB 设备缓冲；默认 `RLIMIT_MEMLOCK` 是 8 MB，于是 `xrt-smi` 与 IRON 报：

```text
mmap(... len=67108864 ...) failed (err=-11): Resource temporarily unavailable
```

新建 `/etc/security/limits.d/99-xrt-npu.conf`：

```text
@render soft memlock unlimited
@render hard memlock unlimited
user   soft memlock unlimited
user   hard memlock unlimited
```

重新登录，`ulimit -l` 应为 `unlimited`。

## 4. IRON / MLIR-AIE

IRON 需要 Python 3.12，而 Ubuntu 26.04 自带 3.14。用 `uv` 装一个 3.12：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv python install 3.12

git clone --depth 1 https://github.com/Xilinx/mlir-aie.git <mlir-aie-src>
cd <mlir-aie-src>
git fetch --tags --depth=1 && git checkout v1.3.4

export PATH=$HOME/.local/bin:$(dirname "$(uv python find 3.12)"):$PATH
source utils/env_install.sh --latest
```

## 5. 给 3.12 编 pyxrt

发行版只带 3.14 的 `pyxrt`。按与 mlir-aie 匹配的 tag 从源码编：

```bash
sudo apt-get install -y uuid-dev libboost-dev

git clone --depth 1 https://github.com/Xilinx/XRT.git <xrt-src>
cd <xrt-src>
git fetch --depth 1 origin tag 2.21.75 && git checkout 2.21.75

source <venv>/bin/activate
pip install pybind11

PYINC=$(python -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
PBINC=$(python -c 'import pybind11; print(pybind11.get_include())')
g++ -O2 -shared -fPIC -std=c++17 \
  -I"$PYINC" -I"$PBINC" -I/usr/include/xrt \
  <xrt-src>/src/python/pybind11/src/pyxrt.cpp \
  -L/usr/lib/x86_64-linux-gnu -lxrt_coreutil -luuid -lpthread \
  -o <venv>/lib/python3.12/site-packages/pyxrt$(python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
```

## 6. 冒烟测试（唯一判据）

```bash
cd <mlir-aie-src>/programming_examples/getting_started/00_memcpy
source <venv>/bin/activate
export PATH=<venv>/lib/python3.12/site-packages/mlir_aie/bin:$PATH
export LD_LIBRARY_PATH=<venv>/lib/python3.12/site-packages/mlir_aie/lib:$LD_LIBRARY_PATH
python3 memcpy.py
```

期望：`PASS!`，且 `Effective bandwidth (NPU avg)` 约 76 GB/s。**这两条是本文档唯一的验收判据**；
换内核或换 XRT 版本后先跑它，再谈别的。

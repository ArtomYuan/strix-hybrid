# NPU xclbin 构建配方（whole_array INT8 GEMM）

本文件是 NPU prefill GEMM kernel 的**冻结构建配方**。按这里的工具链、源文件与命令，
可以从零重建设轮使用的全部 xclbin/insts 对，并用 md5 判据验证重建产物与原件的
功能一致性。改 kernel（换形状、换列数、换 tile）的那一轮必须先按本配方重建出
同一份产物，再谈改动。

## 1. 产物清单（本轮提交）

所有 xclbin 都是 `whole_array.py` 生成的 INT8×INT8→INT32 GEMM：
`C[M,N] = A[M,K] @ B[K,N]`，设备 `npu2`（AIE2P；**4 行 × 8 列 = 32 个 compute
core**；`xrt-smi` 的 `6x8` topology 含 2 行非 compute）。历史件与诊断件用
tile `m=k=n=32`；当前最终件 `wa1536_K512_N512_t64_4r` 用 **`m=k=n=64`**
（`build_kernels.sh` 里按 target 的 `TILE` 映射选择，不再固定 32）。

| 名称 | 形状 M×K×N | 列数 | 用途 | xclbin md5 | insts md5 | 大小 |
|:--|:--|--:|:--|:--|:--|:--|
| `wa512_4c_i8` | 512×512×512 | 4 | 冻结基线（Step 1 量账、A/B/C 的对照） | `6fd161ea9df95a098c2fc5fda12ac1d5` | `1492e40eba3acadbfe921ce4c5bdbeca` | 58617 / 7632 |
| `wa512_K512_N512_8c` | 512×512×512 | 8 | B 方向：4c→8c | `92f1996d601363cc34e1eddb465cb31a` | `9adf91ddaa571f1d74bd586416762fa1` | 108143 / 13328 |
| `wa1536_K512_N512_8c` | 1536×512×512 | 8 | 旧最终件（tile 32×32×32），保留作回退 | `7d3f0d41d23843b971d85095cb98fa9f` | `d48f55f93f3b931d3bf318d57e837a68` | 108143 / 38032 |
| `wa1536_K512_N512_t64_4r` | 1536×512×512 | 8 | **当前最终件**：tile m=k=n=64，4 行 8 列（32 compute core）；npu_ms −29%，md5 28/28 | `8ee4d5e48f5dcf1b76867b885ddda035` | `e80f54b5bdda4d0ae542db74398d007e` | 109167 / 19504 |

产物在 `bench/npu/xclbin/artifacts/`，校验和在其 `SHA256SUMS`。
生成器输出（`aiecc` 的输入 IR，只读快照）在 `bench/npu/xclbin/design/*.aie.mlir`。

诊断件（不进仓库、不用于验收，只用于 Step 1 的 work-scaling 斜率）：

| 名称 | 形状 M×K×N | 列数 | 用途 |
|:--|:--|--:|:--|
| `wa512_K2048_N512_4c` | 512×2048×512 | 4 | K 折叠（4 张 kt 一次投）斜率点 |
| `wa512_K512_N1024_4c` | 512×512×1024 | 4 | N 合并（2 张 nt 一次投）反例 |
| `wa1536_K512_N512_4c` | 1536×512×512 | 4 | A 单独（4c） |
| `wa1536_K512_N512_8c` | 1536×512×512 | 8 | 旧最终件的 8c 版本 |
| `wa1536_K512_N512_t64_4r` | 1536×512×512 | 8 | 当前最终件（tile 64×64×64） |

## 2. 工具链

实测机 `host-b`（Ryzen AI MAX+ 395 / Radeon 8060S，kernel 7.0.0-38，Ubuntu 26.04）。

| 组件 | 版本/路径 | 说明 |
|:--|:--|:--|
| NPU 设备 | `/dev/accel0`，`npu2`（XDNA2，8 列） | `amd_iommu=on iommu=pt` + amdxdna，见 `docs/setup/npu-bringup.md` |
| XRT（用户态） | `/opt/xilinx/xrt`；`xrt-smi --version` = 2.25.37 | 运行时链接 `/opt/xilinx/xrt/lib`；构建 kernel 不用 xrt-smi |
| mlir-aie 源码 | `<mlir-aie-src>`，tag **v1.4.4**，commit `e5c705c7b04bb8470db7364287843ba96e487a6e` | aiecc / aie-opt 在 `build/bin` |
| mlir-aie Python 包 | **`<mlir-aie-src>/build/python`**（v1.4.4 构建树） | **不能用** `ironenv/lib/python3.12/site-packages` 里 pip 装的 1.3.4 wheel：没有 `DispatchTime`，`whole_array.py` 导入即失败 |
| mlir-aie venv | `<mlir-aie-src>/ironenv`（Python 3.12） | 提供运行时依赖 |
| Peano（AIE 编译器） | `<mlir-aie-src>/ironenv/lib/python3.12/site-packages/llvm-aie` | `llvm-aie` 2026-09-21 构建；aiecc 用它编译 kernel 源码 |
| 生成器源文件 | `programming_examples/basic/matrix_multiplication/whole_array/whole_array.py` | v1.4.4 内容，md5 `942bff95ecf013da49636a6f68a2f789` |

> 上表的 `<mlir-aie-src>` / `<models-dir>` 是布局占位，按你自己的路径替换；绝对路径不入库（`documents/environment-independent`，agent-ready-repo-spec 3.3.0，tag v3.3.0 已发布）。

## 3. 环境

```bash
source <mlir-aie-src>/ironenv/bin/activate
export PATH=<mlir-aie-src>/build/bin:<mlir-aie-src>/ironenv/lib/python3.12/site-packages/llvm-aie/bin:$PATH
export PYTHONPATH=<mlir-aie-src>/build/python
export LD_LIBRARY_PATH=<mlir-aie-src>/build/lib:<mlir-aie-src>/ironenv/lib/python3.12/site-packages/mlir_aie/lib
```

## 4. 构建命令

在生成器目录执行（`--xclbin-path`/`--insts-path` 是编译模式，不跑 NPU）：

```bash
cd <mlir-aie-src>/programming_examples/basic/matrix_multiplication/whole_array
python3 whole_array.py \
  -M <M> -K <K> -N <N> -m 32 -k 32 -n 32 \
  --n-aie-cols <1|2|4|8> --b-col-maj 0 --c-col-maj 0 \
  --dtype_in i8 --dtype_out i32 \
  --use-chess 0 --emulate-bf16-mmul-with-bfp16 0 \
  --dev npu2 \
  --xclbin-path=<out>.xclbin --insts-path=<out>.bin
```

四个产物的具体参数（tile 参数见 `build_kernels.sh` 的 `TILE` 映射）：

| 产物 | `-M -K -N` | `-m -k -n` | `--n-aie-cols` |
|:--|:--|:--|--:|
| `wa512_4c_i8` | `-M 512 -K 512 -N 512` | `32 32 32` | 4 |
| `wa512_K512_N512_8c` | `-M 512 -K 512 -N 512` | `32 32 32` | 8 |
| `wa1536_K512_N512_8c` | `-M 1536 -K 512 -N 512` | `32 32 32` | 8 |
| `wa1536_K512_N512_t64_4r` | `-M 1536 -K 512 -N 512` | `64 64 64` | 8 |

`bench/npu/xclbin/build_kernels.sh` 是上述命令的封装（`--all` 构建全部、`--verify`
校验 md5 判据、`--clean` 让 `NPU_CACHE_HOME` 指向临时目录强制完整构建）。
JIT 缓存命中时一次构建 <1 s；`--clean` 完整构建约 1–2 min。缓存位置 `<npu-jit-cache>`
（`objects/` 是 kernel 目标文件缓存，`builds/` 是 per-design 成品缓存）。

tile64 最终件的可重建判据（同一配方重建后 `--verify` 应输出 `VERIFY-OK`）：

```bash
./bench/npu/xclbin/build_kernels.sh --outdir /tmp/repro --verify \
    wa1536_K512_N512_t64_4r
# insts md5  e80f54b5bdda4d0ae542db74398d007e  (19504 B)
# pdi   md5  3653649064db4ad02d14863a9a4c57b6
# aie.mlir sha256 0bd54b4bf71f1b1a782c4ee653c3cf7a955c65e3c170aff567ba932c7f285b3d
# CDO（per-target 覆盖）：elfs 07743bd19648702fa12f120c2687c1f2,
#   enable 0c7d9af064fe93aff22885d033a10711, init 44af2d907c098f3aa2087dfb87d44c7c
```

旧最终件 `wa1536_K512_N512_8c` 仍保留在 artifacts 中，回退方式：

```bash
SX_XCLBIN=bench/npu/xclbin/artifacts/wa1536_K512_N512_8c.xclbin \
SX_INSTS=bench/npu/xclbin/artifacts/wa1536_K512_N512_8c.bin \
  python3 tools/sx-engine.py     # 或 sx-npu-all 的两个位置参数
```

## 5. 可重建性判据

`xclbin` 里有两类内容：**功能载荷**（AIE 指令流、PDI、CDO、每个 core 的 ELF/对象）
和**元数据**（xclbin UUID、`uniqueId`、`timeStamp`、`AIE_PARTITION` UUID 及其镜像 JSON）。
前者必须逐字节可复现；后者每次构建随机，**不能**拿 xclbin 整体 md5 当判据。

冻结基线 `wa512_4c_i8` 的实测判据（重建件 vs 原件）：

| 文件 | md5 | 结果 |
|:--|:--|:--|
| `insts.bin` | `1492e40eba3acadbfe921ce4c5bdbeca` | **逐字节一致** |
| `.prj/main.pdi` | `eae6f8787529031c58c12ccb57064f2b` | **逐字节一致** |
| `.prj/cdo_main/main_aie_cdo_elfs.bin` | `1dd155919ab16c1ea757e0f15cc40bba` | **逐字节一致** |
| `.prj/cdo_main/main_aie_cdo_enable.bin` | `e8149d6c225128116a4eee9b79e6a7c6` | **逐字节一致** |
| `.prj/cdo_main/main_aie_cdo_init.bin` | `a828317c9e7a633d3d71f08a279edb97` | **逐字节一致** |
| `xclbin` 本体 | — | 大小相同（58617 B），`cmp -l` 差异 **77–80 字节**（随构建时间戳的字节值抖动，不是固定数）；差异全部落在 `axlf` 的 `uniqueId`/`timeStamp`/`uuid`、`AIE_PARTITION` 元数据尾部 16 B UUID、以及尾部 `XCLBIN_MIRROR_DATA` JSON 的 UniqueID/TimeStamp/XclBinUUID 字符串；`AIE_PARTITION` 载荷除该 16 B UUID 外逐字节相同 |

**功能等价验收**（比 md5 更硬的判据）：重建出的 kernel 必须配**同一 kernel 形状时代的
消费者二进制**才能跑 28 层。配错不是静默通过——28 层 md5 会直接变成 0/28：

- 验收 `wa512_4c_i8`（M=512，4 列）：消费者是 4c 时代二进制
  （`07029bf^`，即基线 `5538096`；`sx-npu-all` sha256
  `183022219b734b04a85475d4f942a12c9523a62d4937f7a88f301baefe1bab40`）。
  HEAD 的二进制固定发 M=1536 堆叠 call，和 M=512 kernel 的 BO 尺寸不匹配。
- 验收 `wa1536_K512_N512_8c`（最终件）：消费者是 HEAD 二进制
  （sha256 `4f4f79f0853b89a9423e9bfb3bd279bbd51912562a03bac70de822d63632053b`）
  配提交的 `bench/npu/xclbin/artifacts/`。

```bash
# host-b；输入与基线 md5 列表见 bench/npu/xclbin/base_expected_abs.md5
# 4c 基线重建件：先 `git checkout 5538096 -- tools/sx-npu-all.cpp src/backends/npu_xrt.cpp`
# 后 make sx-npu-all（或用已构建的 4c 时代二进制）
SX_ALL=1 SX_PACK_CACHE=/tmp/sx_pack_old ./sx-npu-all \
  <models-dir>/Qwen3-1.7B-gptq-xpu.sx \
  <rebuilt-4c>.xclbin <rebuilt-4c>.bin 0 /tmp/prof_in.bin
md5sum -c bench/npu/xclbin/base_expected_abs.md5   # 期望 28/28

# 最终件同理，换成 <rebuilt-1536-8c> 与 HEAD 二进制；也期望 28/28
```

本轮实测：4c 重建件（UUID 不同）+ 4c 时代二进制第一次跑 28 层 **5.618 s /
`npu_ms=3956.229` / md5 28/28**（日志 `/tmp/npu-lab/logs/repro_rebuilt.log`；
输入 `/tmp/prof_in.bin` md5 `09cdaea834360446bd7f432c89e3780d`）；最终 8c 重建件
+ HEAD 二进制 **28/28**（执行方与复核方各一次）。即 **xclbin 元数据不同，
功能完全同一**。

A/B/C 三个新 kernel 的数值正确性另用 `bench/npu/callbench.cpp` 做纯整型逐元素比对
（INT32 精确，不是浮点容差）：

- `wa512_K512_N512_8c` 的 `C` 与 4c `wa512_4c_i8` 的 `C` 逐元素相等（max_abs=0）；
- `wa1536_K512_N512_8c` 的 3 个 512 行块分别等于 3 次 4c 512³ 的 `C`（max_abs=0）；
- `wa512_K2048_N512_4c` = 4 次 512³ 之和；`wa512_K512_N1024_4c` 的左右半 = 2 次 512³（都 exact）；
- 各 kernel 的 `.prj/main.pdi`：4c 与 8c 的 PDI 不同（阵列配置不同），同列数的 M 形状变化 PDI 相同。

## 6. 已知边界

- 生成器只支持 `M % (m*n_aie_rows)==0`、`K % k==0`、`N % (n*n_aie_cols)==0`；
  `M=1536, N=512, K=512` 与 `n_aie_cols=8` 均满足。
- `n_aie_cols=8` 用满 32 个 core；再叠 `M`（limb 堆叠）不超 L1/L2 容量（每 core 12×4 个 32×32 输出块）。
- xclbin 的 UUID 随机是工具链行为，不是失败；不要为了让 md5 相同去改 UUID，也不要拿整体
  md5 相符当作可重建性判据。
- 本配方依赖 `<mlir-aie-src>` 的 v1.4.4 构建树与 Peano；换版本前必须先按 §5 重跑判据，
  否则 `input_with_addresses.mlir` 的指令调度可能变化。

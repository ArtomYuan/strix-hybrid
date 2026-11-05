# strix-hybrid — 自写引擎记录库

**这不是一个还在开发的产品引擎。** 这里保存的是 2026-10 期间在 AMD Strix Halo（Ryzen AI MAX+ 395）
上自写一个 NPU + GPU 异构推理引擎的全过程记录：每一轮改了什么、量到了什么、哪些路走通了、
哪些路被数据否决了。

产品线的推理引擎已经交给成熟实现（llama.cpp / Strata）。本仓库的价值不在代码，在于
**一份带数字和口径的实测记录**——它能让下一个碰 395 的人不必重走这些路。

## 只有十分钟？读这三节

1. [`docs/LESSONS.md` §1 结论摘要](docs/LESSONS.md) — 十轮优化的收益与被证伪的判断
2. [`docs/LESSONS.md` §5 被证伪的假设](docs/LESSONS.md) — 哪些想法试过、为什么不行
3. [`docs/LESSONS.md` §6 踩坑清单](docs/LESSONS.md) — 哪些坑会让人白跑一轮

## 最终状态（tag `v0.1-lab`）

```text
端到端      短 prompt n=3：2.80 s（prefill 2.69 / decode 0.11）
            真 512-token prompt：3.51 s
首 token    444，与 HF 参考一致
28 层输出   md5 be1edcc7…（从第一次优化到最后一次，逐字节未变）
服务形态    HTTP 127.0.0.1:8088，OpenAI 兼容子集 + SSE 流式
测试        58 项 selftest（54 pass / 4 skip，离线可跑，不依赖第二台机器）
吞吐上限    约 0.36 req/s（单 prefill 串行，这是硬件的形状）
```

同机对照（同一台机器、同一个 512-token prompt）：

```text
llama.cpp ROCm（F16, GPU）   prefill 3646 tok/s（140 ms）   decode 49.2 tok/s
本引擎（NPU INT8 + 3 limb）  prefill  198 tok/s（2.69 s）   decode 43 tok/s
```

**GPU 的预填比 NPU 路径快 18 倍**——这是本仓库最重要的一个结论，也是"产品交给成熟引擎"的原因。

## 仓库怎么读

| 想知道什么 | 去哪 |
|:--|:--|
| 结论与判断 | [`docs/LESSONS.md`](docs/LESSONS.md) |
| 按主题导航 | [`docs/INDEX.md`](docs/INDEX.md) |
| 每一轮的过程 | [`docs/devlog/`](docs/devlog/)（按日期） |
| 硬件与环境的原始测量 | [`docs/bench/`](docs/bench/) |
| NPU 工具链怎么搭 | [`docs/setup/`](docs/setup/) |
| xclbin 怎么重建 | [`docs/npu/xclbin-build.md`](docs/npu/xclbin-build.md) |
| 数字的原始产出 | [`bench/evidence/`](bench/evidence/README.md) |

## 如果要把它跑起来

见 [`docs/devlog/2026-10-30-delivery-chain.md`](docs/devlog/2026-10-30-delivery-chain.md)：
提交 → 单目录同步 → `sha256sum -c` 校验 → `make -B` 重建 → `first == 444` 烟测。
**这四步不是形式，缺任何一步都会得到"看起来对"的错读数**（本仓库记录过一次这样的误判）。

## 许可证与边界

本仓库记录的是自研实验代码，不含模型权重。模型、xclbin 产物需按 `docs/setup/` 自行准备。

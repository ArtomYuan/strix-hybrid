<!--
按 agent-ready-repo-spec 的 PR 模板判据写：
documents/pr-template（旧 R012）· writing/pr-template-checklist（旧 R039）·
governance/pr-declaration（旧 R048）· governance/revertable（旧 R049）。

「怎么验证的」请贴真实输出或可复现步骤——不要写「已测试」。
「非目标」必须写：不写，reviewer 会把刻意没做的部分当漏洞。
-->

## 改了什么

## 为什么

## 影响面

<!-- 谁需要因此动作：受影响的文件/目录、平台设置、发布物、下游引用。
     没有影响面就写「仅本文档」——但要先想过一遍。 -->

## 下一步

<!-- 一条，或者「无」。 -->

## 非目标

<!-- 这次刻意没做的部分。 -->

## 怎么验证的

<!-- 贴命令与输出；没有证据的结论按「未验证」处理（AGENTS.md §6）。 -->

## 怎么回滚

<!-- 列出 git 撤不掉的副作用：ruleset / tag / Release / topics / 已发布引用；没有就写「无」。 -->

## 本次是否有 agent 参与

工具 / 模型：<DSH (deepseek-flash) / 无> · 人工复核人：@<user>

## 自检清单

- [ ] 未触碰 `AGENTS.md` §13 的禁区；若触碰，说明当次指令出处
- [ ] `CHANGELOG` 的 `[Unreleased]` 已更新，中英两版同步
- [ ] 文档里新增/改动的相对路径都存在
- [ ] 涉及 ADR 时已新增记录并更新 `docs/decisions/README.md`
- [ ] 没有新增会失效的计数或状态句（会变的数指向命令输出）

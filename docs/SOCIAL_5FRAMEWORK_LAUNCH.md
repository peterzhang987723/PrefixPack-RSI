# 5-Framework Zero-GPU Audit & Benchmark — Social Launch Pack

## 1. X / Twitter Thread (Ready to Post)

**Tweet 1/5 (Hook)**
We audited 5 major LLM & RL infra codebases—vLLM V1, SGLang, verl, AReaL & OpenEvolve—using ZERO GPUs.

Result:
- 4 upstream PRs + 1 architecture RFC submitted
- 20,000-step randomized KV fuzzing (honest negative results on vLLM & SGLang!)
- 3.18M-token cross-framework prefix benchmark

Thread + open-source repo below:
https://github.com/peterzhang987723/PrefixPack-RSI

**Tweet 2/5 (Honest Negative Results)**
Not everything is a bug—and good infra audits report clean systems honestly:
- `vLLM V1 BlockPool` (`0ee12948`): 8,000 random alloc/free/touch/unpin/deprioritize/evict steps -> 0 invariant failures.
- `SGLang RadixCache` (`c17042d2`): 12,000 random steps across LRU/LFU/SLRU/EAGLE -> 0 invariant failures.

So we hooked both pinned engines into a bit-exact replay benchmark instead of inventing fake PRs.

**Tweet 3/5 (4 Real Bugs / Guard PRs Upstream)**
Where CPU control-plane fuzzing DID catch real issues:
- `verl` PR #8885 (`seqlen_balancing.py`): non-contiguous same-UID splitting, all-zero `attention_mask` `IndexError`, `divmod` chunking (+3 regression tests).
- `verl` PR #8886 (`math_reward.py`): `\fbox` / mixed `\boxed` priority, multi-`\text{` `AssertionError` crash, empty frac/sqrt guards.
- `OpenEvolve` PR #625 & #626: boolean/NaN/Inf fitness poisoning guards + `max_code_length` silent starvation diagnostics & nested-fence rewrite parsing (1,175 + 1,168 unit tests passing).

https://github.com/verl-project/verl/pull/8885
https://github.com/verl-project/verl/pull/8886
https://github.com/algorithmicsuperintelligence/openevolve/pull/625
https://github.com/algorithmicsuperintelligence/openevolve/pull/626

**Tweet 4/5 (Track A: KV Pressure Changes Everything)**
Across 24 multi-turn / GRPO / SWE workloads (3.185M prompt tokens, 60.96% trie reuse ceiling):
At 100% KV capacity, FCFS vs LPM/DFS barely differs (~60.1% vs 60.96%).
At 25% KV budget:
- `vLLM V1 (B=16, FCFS)`: 52.19%
- `SGLang (P=16, FCFS)`: 50.98%
- `SGLang (P=1, LPM / DFS-Weight)`: **60.96%** (+16.3 pts on tight bin traps!)

**Tweet 5/5 (Track B: Training-Side PrefixPack-RSI + AReaL RFC)**
On the RL training side (RFC Issue #2014 in AReaL):
`PrefixPack-RSI Stage-2` achieves:
- **1.8462x** effective GPU step speedup vs AReaL `_greedy_build_tries` (**2.0850x** vs verl `karmarkar_karp`)
- **50.62%** prefix token savings (`0.4938` unique token ratio)
- **0.9892** rank balance in **6.47 ms** CPU (vs AReaL's 49.65 ms)

AReaL RFC: https://github.com/areal-project/AReaL/issues/2014
Reproduce on any laptop CPU: `pytest test_benchmark.py areal_pr_module/ cross_framework_bench/`

---

## 2. Hacker News (`Show HN`)

**Title**: Show HN: Auditing 5 LLM/RL Frameworks (vLLM, SGLang, verl, AReaL, OpenEvolve) on CPU Only

**Text**:
I wanted to find out how much real infrastructure engineering you can do on modern LLM serving & RL training stacks with zero GPUs—just property-based invariant fuzzing, static control-plane auditing, and deterministic trace replay.

Everything is open-source in https://github.com/peterzhang987723/PrefixPack-RSI with a pure-CPU test suite (`3.18M` prompt tokens across 24 multi-turn & GRPO workloads):

1. Honest negative fuzz results: `vLLM V1 BlockPool` (8,000 randomized steps, 0 failures) and `SGLang RadixCache` (12,000 steps across 6 configs including LRU/LFU/SLRU/EAGLE, 0 failures).
2. Confirmed upstream PRs:
   - verl PR #8885 (`seqlen_balancing.py`: non-contiguous UID grouping, all-zero mask crash, non-divisible logging)
   - verl PR #8886 (`math_reward.py`: `\fbox`, mixed `\boxed`, multiple `\text{` units crash)
   - OpenEvolve PR #625 & #626 (boolean/NaN metric integrity + `max_code_length` starvation diagnostics & nested fence parsing)
3. Cross-framework benchmark (bit-exact verified against pinned `SGLang` and `vLLM`): under tight 25% KV capacity, FCFS prefix hit rate drops to 50.98%-52.19%, while LPM/DFS-Weight maintains the 60.96% trie ceiling. On RL training packing, `PrefixPack-RSI` achieves 1.85x vs AReaL / 2.09x vs verl at 0.9892 rank balance (RFC open in `areal-project/AReaL#2014`).

Feedback from serving and RL infra engineers welcome!

---

## 3. Zhihu / V2EX / Linux.do 中文短帖

**标题**：零 GPU 深挖五大 LLM/RL 框架（vLLM、SGLang、verl、AReaL、OpenEvolve）：4 个上游 PR、1 个 RFC 与 318 万 Token 横评全开源

没租 H100，仅靠纯 CPU 状态机 Fuzzing 和控面审计，最近系统过了一遍五大热门 LLM 推理与 RL 框架源码：
- **诚实阴性结果**：对 `vLLM V1 BlockPool`（8,000 步）和 `SGLang RadixCache`（12,000 步 × 6 策略）做随机状态机 Fuzzing，**零不变量报错**，双向链表和前缀树锁维护都很稳。
- **已提 4 个实质修复 PR**：
  - `verl` [#8885](https://github.com/verl-project/verl/pull/8885)：`seqlen_balancing` 非连续 UID 拆分、全零 `attention_mask` 崩溃与非整除统计修复；
  - `verl` [#8886](https://github.com/verl-project/verl/pull/8886)：`math_reward` 多 `\text{` 单位断言崩溃、`\fbox` 与混用空格提取修复；
  - `OpenEvolve` [#625](https://github.com/algorithmicsuperintelligence/openevolve/pull/625) & [#626](https://github.com/algorithmicsuperintelligence/openevolve/pull/626)：bool/NaN 指标防污染（1,175 单测）及 `max_code_length` 静默丢代码诊断/嵌套反引号解析修复（1,168 单测）。
- **五框架前缀复用横评**（`3,185,513` token 锁定工作负载 + 与真实 vLLM/SGLang 对拍一致）：
  - Serving 侧在 `25%` 高压 KV 下，`FCFS` 命中率掉到 `50.98% ~ 52.19%`，换成 `LPM` / `DFS-Weight` 可守住 `60.96%` 理论天花板；
  - RL 训练侧在 `AReaL` 已提 RFC [#2014](https://github.com/areal-project/AReaL/issues/2014)，`PrefixPack-RSI` 较 `AReaL` 提速 `1.85×`、较 `verl` 提速 `2.09×`（rank balance `0.9892`）。

完整文章、实验脚本与可视化图已整理到：https://github.com/peterzhang987723/PrefixPack-RSI

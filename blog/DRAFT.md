# A 64-Token Sink Recovered the Start of a 4,096-Token Prompt on Qwen3-0.6B. The Middle Was Still Gone.
### This is prompt construction, not kernel sliding-window attention. Full KV scored 9/9 at every depth. A last-512 window scored 0/9 until the needle sat inside the window.

I wanted to measure sliding-window attention against a full KV cache on Qwen3-0.6B. I could not. The 0.6B Qwen3 checkpoint is a full-attention model (`n_swa = 0` in the GGUF). llama.cpp build 12230’s Qwen3 loader does not honor a `qwen3.attention.sliding_window` key even when that key is injected into a copied file. This box has no C++ toolchain, so I could not patch the kernel. A later GPU run may take the kernel question; this one does not.

What I could measure is a policy people use when they cannot keep a full cache: drop the middle of the prompt, or keep a short “attention sink” at the start plus a recent window. StreamingLLM keeps those early tokens as KV entries so attention stays stable; I re-encoded a truncated prompt. The spirit is the same — protect the start, drop the middle — the mechanism is not. That is a weaker claim than “sliding-window attention is faster.” It is still a claim worth numbers.

The numbers, on this CPU, are sharp. On a ~4,096-token haystack, full KV found a planted project code at every depth, 9/9. Keeping only the last 512 tokens scored 0/9 at every depth outside that window, including 75% of the way through — a depth that is still 512 tokens short of the window. Adding a 64-token sink recovered the start, 9/9, and did nothing for the middle, 0/9. When the code sat inside the last 512 tokens, all three arms scored 9/9.

## What I ran

The model is the local `qwen3-0.6b-q8.gguf`, thinking turned off, temperature 0, CPU only, two threads, flash-attention on.

The quality task is a needle in a numbered haystack. Three haystack seeds and three needle phrasings give nine unique documents at each of five depths (0%, 25%, 50%, 75%, 99%) and three arms, 135 prompts in all. The question is always “What is the secret project code? Answer with only the code.” A hit is an exact match of the code, case-insensitive. Decision rules were written in `README.md` at 16:43 IST on 2026-11-10, before these quality runs.

- **Full KV.** The entire haystack stays in context.
- **Window-512.** Only the last 512 tokens of the haystack plus the question.
- **Sink-64 + window-512.** The first 64 tokens, then the last 448 tokens of the haystack, plus the question. Same total context budget as the naive window.

A first prompt builder reused filler text across seeds, so the “nine” documents collapsed to three unique strings and the server cached them. Those rows were archived and are not in the results below. The rebuilt prompts include the seed in every filler sentence; all 135 are unique.

## The sink saves the beginning. It does not save the middle.

![Needle accuracy by depth and arm](../charts/needle_accuracy.png)

![Accuracy table](../charts/table_needles.png)

Full KV was 9/9 at 0%, 25%, 50%, 75%, and 99%. This 0.6B model can retrieve this particular fact when the fact is in context. The failures below are not “the model is too small to do needle-in-haystack.” They are “the fact was not in the prompt.”

The naive window was 0/9 at 0%, 25%, 50%, and 75%, and 9/9 at 99%. The 75% result is easy to misread. On a 4,096-token haystack, 75% is token 3,072. A last-512 window starts at token 3,584. The needle is still outside. Only the 99% depth is guaranteed to sit in the window, and that is the only depth at which the window scored a hit.

The sink arm was 9/9 at 0%, 0/9 at 25%, 50%, and 75%, and 9/9 at 99%. At 0% the needle sits inside the first 64 tokens, so the sink arm keeps it verbatim. That is close to true by construction, and it is still the point: a short kept prefix is enough, on this task, to recover a code planted at the very start. It does not create a path to a fact that was dropped with the middle.

The pre-registered tests used a 95% paired bootstrap over the nine items (10,000 draws, seed 20261110):

![Pre-registered verdicts](../charts/table_verdicts.png)

- **H1** (outside the window is lost): the rule required the 95% interval for full minus window at depth 0% to sit entirely above 40 pp. The difference is 100 pp, interval [100, 100]. **PROVEN** (it met the pre-registered rule).
- **H2** (sinks recover the start, not the middle): sink minus window had to clear 40 pp at depth 0%, and the two windowed arms had to differ by less than 20 pp (interval inside ±20) at depth 50%. The differences are 100 pp [100, 100] and 0 pp [0, 0]. **PROVEN.**
- **H3** (inside the window, windowing should not tank quality): the interval for full minus window at depth 99% had to sit inside ±20 pp. The difference is 0 pp [0, 0]. **PROVEN.**

Every comparison here was unanimous, so the bootstrap interval collapses to a point. That is accurate, and it is also a small-n fact: nine items, zero disagreements. I would not treat [100, 100] as a license to claim a 100-point gap on a different needle, a different model, or a messier fact.

## Full-KV prefill gets more expensive as the prompt grows. That is not a kernel-SWA speedup.

![Full-KV prefill throughput](../charts/prefill_throughput.png)

![Full-KV timing table](../charts/table_timing.png)

`llama-bench` on the same GGUF, five repetitions, two CPU threads, flash-attention on, is the clean timing source. Prefill throughput fell from 449.2 tok/s (sd 18.6) at 512 tokens to 377.0 (sd 7.1) at 1,024, 257.6 (sd 46.6) at 2,048, and 197.2 (sd 2.3) at 4,096. The 2,048-token cell has one slow repeat at 175.8 tok/s against four in the 269–292 range; that outlier is in the table. Decode-only (64 new tokens, empty prefix) averaged 40.1 tok/s (sd 14.2), with one slow repeat at 14.8. I am reporting the repeats rather than dropping them.

The analytical KV size for this model at f16 is 114,688 bytes per token (28 layers × 8 KV heads × 128 dim × 2 for K and V × 2 bytes), or 112 KiB per token, about 448 MiB at 4,096 tokens. That is a formula, not an RSS measurement.

Windowed quality prompts are shorter, so they were cheaper in wall-clock on this box. I am not treating those quality-run clocks as a benchmark. The box was sharing CPU and memory with another long-running server, and prefill times moved around with load. The llama-bench curve above is the number I trust for full-KV cost. I have no kernel-SWA curve to put next to it, because I could not run one.

## How I ran this, including the messy parts

Quality prompts went to a local llama-server. An earlier attempt to force sliding-window through GGUF metadata left `n_swa = 0`; that copy of the file was not used for the numbers here. Two mid-run server deaths were OOM kills on a 16 GiB box that was also hosting another llama-server. The runner was changed to abort on a dead server instead of recording empty misses, and the restart used `--cache-ram 256` so unique 4k prefixes would not fill the default 8 GiB prompt cache. 135 unique completed rows remain. Those operational details do not change the accuracy table.

Reproduce from `scripts/build_needles.py`, `scripts/run_needles.py`, `scripts/analyze_needles.py`, and the llama-bench JSON in `results/`.

## What this does not say

This is not a measurement of sliding-window attention. There is no O(nW) kernel here, and no evidence about whether a model *trained* with SWA would keep mid-context facts. Qwen3-0.6B was not.

The haystack is synthetic numbered filler and the needle is a short, unique code. That is a clean test of “is this string in the context I kept?” It is not a test of long-document reasoning, multi-hop facts, or production chat truncation.

n = 9 per cell is enough for the pre-registered margins of 40 and 20 percentage points when the outcomes are this lopsided. It is not a large sample. The collapsed confidence intervals are a consequence of zero variation, not of having measured the universe.

Wall-clock from the quality run should not be quoted as a speed result. Use the llama-bench table.

This is a CPU v1 of the experiment. A later GPU run can try to answer the kernel-SWA question this box could not.

## How to read this if you truncate context

If you drop the prefix of a long prompt on a full-attention model, you should expect to lose facts that lived in the prefix. A short attention sink can bring the very start back, cheaply, without bringing the middle back. Facts that already sit in the recent window were not hurt by this form of truncation on this model and this needle.

If you need mid-document memory and you cannot afford a full KV cache, prompt windowing is not a substitute for a model and kernel actually built for a sliding window. I have not shown you that alternative, because I could not run it here.

*Editor notes (remove before publishing): quality bar Towards AI; drafts only, never publish from this folder. This is CPU v1, prompt-construction windowing, not kernel SWA; a GPU v3 may follow separately. Charts in sliding-window-vs-full-kv/charts/. All quality figures from results/needles_summary.json, seed 20261110, n_boot=10000, n=9 unique items per cell. Timing from results/llama_bench_fullkv.json. Do not use archived_dup_seeds or the OOM error rows.*

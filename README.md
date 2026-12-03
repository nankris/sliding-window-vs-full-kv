# Sliding window vs full KV cache on Qwen3-0.6B

**Question.** If I cap Qwen3-0.6B's context the way a sliding window would — keep only the last W tokens, optionally plus a short "attention sink" at the start — what happens to memory, prefill/decode speed, and the ability to retrieve a fact buried in the prompt, compared with a full KV cache?

**What this is not.** Qwen3-0.6B was trained with full attention (`n_swa = 0` in the GGUF). llama.cpp build 12230's Qwen3 loader does not honor `qwen3.attention.sliding_window` even when that key is injected into a copied GGUF (verified: metadata shows 512, `print_info` still reports `n_swa = 0`). There is no C++ toolchain on this box to patch and rebuild llama.cpp. So this experiment does **not** measure kernel-level sliding-window attention (O(nW) prefill). It measures an inference-time windowing policy that production systems actually use when they cannot run full context: truncate the prompt, with or without a sink. That limitation is documented in `issues-found/no-kernel-swa.md`.

**Model.** Local `qwen3-0.6b-q8.gguf`, thinking disabled (`/no_think` plus strip `<think>` if present). Temperature 0 for quality. CPU only, 2 threads, so the already-running DeepSeek job on :8084 is not starved. Do not touch ports 8083 or 8084. No new long-lived server unless needed; prefer one-shot `llama-cli` / `llama-bench`.

## Arms

- **full**: the entire prompt (length L) is in context; `-c` ≥ L.
- **window-W**: keep only the last W tokens of the haystack, then the question. W in {256, 512, 1024, 2048}.
- **sink-K+window-W**: keep the first K tokens (attention sink; K=64) plus the last W-K tokens of the haystack, then the question. Same W grid. Inspired by StreamingLLM (Xiao et al.), implemented as prompt construction, not as a custom kernel.

## Timing and memory (no quality)

`llama-bench` on the original GGUF, 5 repetitions, 2 threads, flash-attn on, prompt lengths 512, 1024, 2048, 4096, generation 64 tokens. Record prefill tok/s, decode tok/s, and (from a companion `llama-cli` load or `/proc`) RSS / KV size if available. This describes the **full-KV cost curve** as context grows. Windowed arms are cheaper in the obvious way (shorter prompt); we still time them on the quality prompts to report wall-clock, but we do not claim an SWA-kernel speedup.

## Quality: needle-in-haystack

Haystack: numbered filler sentences ("Fact 0001: The library on Oak Street opens at dawn." etc.) tokenized to target lengths L in {1024, 2048, 4096}. Needle: a unique fact, e.g. "The secret project code is MAPLE-7429.", inserted at relative depths 0.0, 0.25, 0.50, 0.75, 0.99 of the haystack. Question: "What is the secret project code? Answer with only the code." 3 needle phrasings × 3 haystack seeds. Greedy decode, max 32 new tokens, score exact code match (case-insensitive, ignore surrounding whitespace/punctuation).

**Decision rules (written 2026-11-10 16:43 IST, before quality runs):**

**H1 (outside the window is lost).** For L=4096 and W=512, full-KV accuracy at depth 0.0 is at least 40 percentage points higher than naive window-512, with a 95% paired bootstrap CI over the 9 (seed × phrasing) items excluding 0. This is the obvious cost of dropping the prefix; we still measure it so the number is real. PROVEN if CI low > 40 pp; DISPROVEN if CI high < 40 pp; else INCONCLUSIVE. (A 0.6B model may also fail under full KV; then H1 can be inconclusive and we report that honestly.)

**H2 (sinks recover the start, not the middle).** For L=4096, W=512, K=64: sink+window accuracy at depth 0.0 exceeds naive window by at least 40 pp (same CI style), and at depth 0.50 the two windowed arms differ by less than 20 pp in the CI (the middle is still gone). H2 is PROVEN only if both parts hold.

**H3 (inside the window, windowing should not tank quality).** For needles at depth 0.99 (always inside the last 512 tokens), mean accuracy of window-512 vs full KV differs by less than 20 pp (CI for full-window contains 0, or |CI| stays inside ±20 pp). If windowing a model that was not trained for SWA hurts even recent facts, H3 is DISPROVEN when the CI for (full − window) lies entirely above 20 pp.

## Outputs

`results/` JSON/CSV, `charts/` PNG charts and PNG tables, `issues-found/`, `blog/DRAFT.md`. Real numbers only. $0 compute.

## Write-up

A write-up is intended for [Tech in General](https://nandigamharikrishna.substack.com).

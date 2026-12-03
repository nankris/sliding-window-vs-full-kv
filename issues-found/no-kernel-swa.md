# No kernel-level SWA on Qwen3 in llama.cpp b12230

**What I tried.** Copied `qwen3-0.6b-q8.gguf` and added `qwen3.attention.sliding_window = 512` (UINT32) with `gguf` (`scripts/inject_swa.py`). The key is present in the copy. `llama-cli --verbose` still prints `n_swa = 0` and `is_swa_any = 0`. `--override-kv qwen3.attention.sliding_window=int:512` on the original file also left `n_swa = 0`.

**Why.** The Qwen3 loader in llama.cpp (`src/models/qwen3.cpp`, `load_arch_hparams`) reads RMSNorm epsilon and does not call `ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa)`. Architectures that support SWA (e.g. Plamo3) do that explicitly. Qwen3-0.6B itself was trained with full attention.

**Why I did not rebuild.** This box has no `g++` or `cmake`. Installing a toolchain and compiling llama.cpp would compete with the already-running DeepSeek job and was not required to finish an honest experiment today.

**Consequence.** Timing results are the full-KV cost curve, plus wall-clock for shorter windowed prompts. Quality results compare prompt-construction policies (full vs last-W vs sink+last-W), not a sliding-window kernel. The blog must say this in the lede, not in a footnote.

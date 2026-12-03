# Haystack seeds did not change the prompt (first build)

The first `needles_primary.jsonl` claimed 3 seeds × 3 needles = 9 items per cell, but all three seeds produced byte-identical prompts for a given needle. `build_haystack` took a seed argument, and `filler_sentence` used `(i + seed) % 8` on a cycle of 8 towns; in the built file the resulting text still matched across seeds 11, 23, and 47. The llama-server prompt cache then reused 4,147 tokens (`prompt_n=1`, `cache_n=4147`) on the repeats.

I stopped the run after 27 rows (depth 0.0 only). Those rows are archived under `results/archived_dup_seeds/`. They are **not** used for H1–H3: the effective sample was 3 unique documents, not 9.

The builder now puts `series {seed}` into every filler sentence and draws towns/verbs from `Random(seed, i)`. After the rebuild I checked that each (seed, needle, depth, arm) prompt is unique where it should be, then reran from scratch.

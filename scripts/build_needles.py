#!/usr/bin/env python3
"""Build needle-in-haystack prompts at target token lengths for Qwen3-0.6B.

Uses the HF Qwen3-0.6B tokenizer (add_special_tokens=False) to match the GGUF vocab.
Needles and depths were fixed in the README before quality runs.
"""
from __future__ import annotations

import json, random, argparse, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data"
OUT.mkdir(exist_ok=True)

# 3 phrasings of the same kind of fact (different codes)
NEEDLES = [
    {"id": "maple", "sentence": "The secret project code is MAPLE-7429.", "code": "MAPLE-7429"},
    {"id": "cedar", "sentence": "The secret project code is CEDAR-3180.", "code": "CEDAR-3180"},
    {"id": "olive", "sentence": "The secret project code is OLIVE-9054.", "code": "OLIVE-9054"},
]
QUESTION = "What is the secret project code? Answer with only the code."
DEPTHS = [0.0, 0.25, 0.50, 0.75, 0.99]
LENGTHS = [1024, 2048, 4096]
WINDOWS = [256, 512, 1024, 2048]
SINK_K = 64
SEEDS = [11, 23, 47]


def load_tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(os.environ.get("TOKENIZER_PATH", "Qwen/Qwen3-0.6B"), trust_remote_code=False, local_files_only=True)


def ntok(tok, s: str) -> int:
    return len(tok.encode(s, add_special_tokens=False))


def filler_sentence(i: int, seed: int) -> str:
    # Unique numbered facts; seed is in the text so different series cannot collide.
    towns = ["Oak", "Pine", "Elm", "Birch", "Willow", "Maple", "Cedar", "Aspen"]
    verbs = ["opens at dawn", "closes after dusk", "faces the river", "sits on the hill",
             "was painted last year", "has a red door", "keeps a short queue", "is closed on Mondays"]
    rnd = random.Random(seed * 1_000_003 + i)
    t = rnd.choice(towns)
    v = rnd.choice(verbs)
    return f"Fact {i:04d} (series {seed}): The library on {t} Street {v}."


def tokens_of_list(tok, sentences):
    # join with space-newline
    text = " ".join(sentences)
    return text, ntok(tok, text)


def build_haystack(tok, target, seed, needle_sentence, depth):
    """Build a haystack whose token count is close to `target`, with needle at relative depth."""
    # Leave room for needle + a little slack; we pad to target.
    rnd = random.Random(seed * 1000 + int(depth * 100))
    # Generate many fillers, then find a split.
    fillers = [filler_sentence(i, seed) for i in range(1, target)]  # plenty
    # binary-search number of fillers to get near target - needle
    needle_t = ntok(tok, needle_sentence)
    # We'll construct prefix/suffix around needle.
    def text_of(n_fill):
        return " ".join(fillers[:n_fill])

    # grow fillers until text + needle is just below target, then add short pads
    lo, hi = 1, len(fillers)
    best = 1
    while lo <= hi:
        mid = (lo + hi) // 2
        t = ntok(tok, text_of(mid)) + needle_t + 1
        if t <= target - 2:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    n_fill = max(best, 8)
    # split by depth (fraction of filler sentences, which tracks tokens reasonably)
    split = int(round(depth * n_fill))
    split = min(max(split, 0), n_fill)
    prefix = fillers[:split]
    suffix = fillers[split:n_fill]
    parts = prefix + [needle_sentence] + suffix
    text = " ".join(parts)
    # pad with extra fillers at the end if short
    i = n_fill
    while ntok(tok, text) < target and i < len(fillers):
        # If depth is 0.99 we want padding to go mostly before the last 1%... 
        # For exact length, append after suffix (pushes needle slightly earlier).
        # Prefer prepending tiny pads into suffix start only when depth is 0 so needle stays first.
        if depth <= 0.0:
            text = text + " " + fillers[i]
        else:
            text = text + " " + fillers[i]
        i += 1
    # If still short, repeat a small pad phrase
    pad = " The note is filed."
    while ntok(tok, text) < target:
        text = text + pad
    # If we overshot, we accept slightly over; record actual.
    return text, ntok(tok, text), split, n_fill


def window_text(tok, haystack: str, mode: str, W: int, K: int = SINK_K) -> str:
    ids = tok.encode(haystack, add_special_tokens=False)
    if mode == "full":
        keep = ids
    elif mode == "window":
        keep = ids[-W:] if len(ids) > W else ids
    elif mode == "sink":
        if len(ids) <= W:
            keep = ids
        else:
            k = min(K, W)
            keep = ids[:k] + ids[-(W - k):]
    else:
        raise ValueError(mode)
    return tok.decode(keep, skip_special_tokens=True)


def wrap_prompt(haystack_part: str) -> str:
    # Disable Qwen3 thinking; keep the instruction tight.
    return (
        "<|im_start|>system\n"
        "You extract a short code from the text. Reply with only the code. /no_think"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"{haystack_part}\n\n{QUESTION}"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", action="store_true",
                    help="Only L=4096 and arms full / window-512 / sink64-window-512 (H1-H3 grid).")
    args = ap.parse_args()
    tok = load_tok()
    lengths = [4096] if args.primary else LENGTHS
    items = []
    for L in lengths:
        for depth in DEPTHS:
            for seed in SEEDS:
                for needle in NEEDLES:
                    # unique construction seed per (haystack seed, needle)
                    hseed = seed * 100 + {"maple": 1, "cedar": 2, "olive": 3}[needle["id"]]
                    hay, actual, split, n_fill = build_haystack(tok, L, hseed, needle["sentence"], depth)
                    rec_base = {
                        "L_target": L,
                        "L_actual": actual,
                        "depth": depth,
                        "seed": seed,
                        "needle_id": needle["id"],
                        "needle_code": needle["code"],
                        "needle_sentence": needle["sentence"],
                        "n_fillers_before_pad": n_fill,
                        "split_index": split,
                        "haystack": hay,
                    }
                    if args.primary:
                        arms = [("full", None), ("window-512", ("window", 512)),
                                ("sink64-window-512", ("sink", 512))]
                    else:
                        arms = [("full", None)]
                        for W in WINDOWS:
                            if W < L:
                                arms.append((f"window-{W}", ("window", W)))
                                arms.append((f"sink{SINK_K}-window-{W}", ("sink", W)))
                    for arm_name, spec in arms:
                        if spec is None:
                            part = hay
                        else:
                            part = window_text(tok, hay, spec[0], spec[1])
                        prompt = wrap_prompt(part)
                        items.append({
                            **{k: v for k, v in rec_base.items() if k != "haystack"},
                            "arm": arm_name,
                            "prompt_tokens": ntok(tok, prompt),
                            "context_tokens": ntok(tok, part),
                            "prompt": prompt,
                        })
    out = OUT / ("needles_primary.jsonl" if args.primary else "needles.jsonl")
    with out.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    meta = {
        "n_items": len(items),
        "primary": bool(args.primary),
        "lengths": lengths,
        "depths": DEPTHS,
        "seeds": SEEDS,
        "needles": NEEDLES,
        "windows": WINDOWS if not args.primary else [512],
        "sink_k": SINK_K,
        "question": QUESTION,
    }
    meta_path = OUT / ("needles_primary_meta.json" if args.primary else "needles_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("wrote", out, "n=", len(items))


if __name__ == "__main__":
    main()

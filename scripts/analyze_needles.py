#!/usr/bin/env python3
"""Score primary needle results and apply pre-registered H1-H3 rules."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "needles_primary.jsonl"
OUT = ROOT / "results" / "needles_summary.json"
SEED = 20261110
N_BOOT = 10_000
ARMS = ["full", "window-512", "sink64-window-512"]
DEPTHS = [0.0, 0.25, 0.50, 0.75, 0.99]


def boot_diff(a: np.ndarray, b: np.ndarray, rng):
    """paired mean(a)-mean(b) in percentage points, same indices."""
    n = len(a)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    diffs = (a[idx].mean(axis=1) - b[idx].mean(axis=1)) * 100
    point = (a.mean() - b.mean()) * 100
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return float(point), float(lo), float(hi)


def key_of(r):
    return (r["seed"], r["needle_id"])


def main():
    rows = [json.loads(l) for l in SRC.read_text().splitlines() if l.strip()]
    # keep last record if any resume dups
    uniq = {}
    for r in rows:
        uniq[(r["arm"], r["depth"], r["seed"], r["needle_id"], r["L_target"])] = r
    rows = list(uniq.values())
    if any(r.get("error") for r in rows):
        raise ValueError("Results contain error rows; exclude failed runs before analysis")
    # accuracy table
    cells = {}
    for r in rows:
        cells.setdefault((r["arm"], r["depth"]), []).append(r)
    table = []
    for arm in ARMS:
        for d in DEPTHS:
            group = cells.get((arm, d), [])
            n = len(group)
            hits = sum(int(r["hit"]) for r in group)
            # unique prompt check
            table.append({
                "arm": arm, "depth": d, "n": n, "hits": hits,
                "acc": (hits / n) if n else None,
                "unique_outputs": len({r["output"] for r in group}),
                "mean_wall_s": float(np.mean([r["wall_s"] for r in group])) if group else None,
                "mean_prompt_ms": float(np.mean([(r.get("timings") or {}).get("prompt_ms") or 0 for r in group])) if group else None,
            })

    def vec(arm, depth):
        group = sorted(cells.get((arm, depth), []), key=key_of)
        return np.array([int(r["hit"]) for r in group], dtype=float), [key_of(r) for r in group]

    rng = np.random.default_rng(SEED)
    full0, k0 = vec("full", 0.0)
    win0, k0w = vec("window-512", 0.0)
    sink0, k0s = vec("sink64-window-512", 0.0)
    assert k0 == k0w == k0s, "pairing mismatch at depth 0"

    # H1: full - window at depth 0, L=4096 W=512, margin 40 pp
    h1_diff, h1_lo, h1_hi = boot_diff(full0, win0, rng)
    if h1_lo > 40:
        h1 = "PROVEN"
    elif h1_hi < 40:
        h1 = "DISPROVEN"
    else:
        h1 = "INCONCLUSIVE"

    # H2 part A: sink - window at depth 0 >= 40 pp
    # H2 part B: at depth 0.50, |sink - window| CI width inside 20 pp (the two differ by less than 20 pp)
    rng = np.random.default_rng(SEED + 1)
    h2a_diff, h2a_lo, h2a_hi = boot_diff(sink0, win0, rng)
    full50, k50 = vec("full", 0.50)
    win50, k50w = vec("window-512", 0.50)
    sink50, k50s = vec("sink64-window-512", 0.50)
    part_a = h2a_lo > 40
    part_a_status = "hold" if part_a else ("disproven-ish" if h2a_hi < 40 else "inconclusive")
    if k50w and k50s and k50w == k50s:
        rng = np.random.default_rng(SEED + 2)
        mid_diff, mid_lo, mid_hi = boot_diff(sink50, win50, rng)
        # "differ by less than 20 pp": CI for (sink-window) lies inside (-20, 20)
        part_b = (mid_lo > -20) and (mid_hi < 20)
    else:
        mid_diff = mid_lo = mid_hi = None
        part_b = False
    if part_a and part_b:
        h2 = "PROVEN"
    elif (h2a_hi < 40) or (mid_lo is not None and (mid_hi <= -20 or mid_lo >= 20)):
        # a part clearly fails the stated margin
        h2 = "DISPROVEN" if (h2a_hi < 40) or (mid_lo is not None and not ((mid_lo > -20) and (mid_hi < 20)) and (mid_lo >= 20 or mid_hi <= -20)) else "INCONCLUSIVE"
        if (h2a_hi < 40) or (mid_lo is not None and (mid_lo >= 20 or mid_hi <= -20) and not ((mid_lo > -20) and (mid_hi < 20))):
            # if part B CI is entirely outside ±20, DISPROVEN; if it merely overflows, INCONCLUSIVE
            if h2a_hi < 40:
                h2 = "DISPROVEN"
            elif mid_lo is not None and (mid_lo >= 20 or mid_hi <= -20):
                h2 = "DISPROVEN"
            else:
                h2 = "INCONCLUSIVE"
    else:
        h2 = "INCONCLUSIVE"

    # H3: depth 0.99, |full - window| CI inside ±20 pp; DISPROVEN if (full-window) CI entirely above 20 pp
    full99, k99 = vec("full", 0.99)
    win99, k99w = vec("window-512", 0.99)
    rng = np.random.default_rng(SEED + 3)
    if k99 == k99w and len(k99) > 0:
        h3_diff, h3_lo, h3_hi = boot_diff(full99, win99, rng)
        if h3_lo > 20:
            h3 = "DISPROVEN"
        elif (h3_lo > -20) and (h3_hi < 20):
            h3 = "PROVEN"
        else:
            h3 = "INCONCLUSIVE"
    else:
        h3_diff = h3_lo = h3_hi = None
        h3 = "NOT_RUN"

    summary = {
        "n_rows": len(rows),
        "seed": SEED,
        "n_boot": N_BOOT,
        "table": table,
        "h1": {"status": h1, "diff_pp": h1_diff, "lo": h1_lo, "hi": h1_hi,
               "full_acc": float(full0.mean()) if len(full0) else None,
               "window_acc": float(win0.mean()) if len(win0) else None,
               "n": int(len(full0))},
        "h2": {"status": h2,
               "part_a_sink_minus_window_d0_pp": h2a_diff, "part_a_lo": h2a_lo, "part_a_hi": h2a_hi,
               "part_b_sink_minus_window_d50_pp": mid_diff, "part_b_lo": mid_lo, "part_b_hi": mid_hi,
               "sink_d0": float(sink0.mean()) if len(sink0) else None,
               "window_d0": float(win0.mean()) if len(win0) else None,
               "n": int(len(sink0))},
        "h3": {"status": h3, "diff_pp": h3_diff, "lo": h3_lo, "hi": h3_hi,
               "full_acc": float(full99.mean()) if len(full99) else None,
               "window_acc": float(win99.mean()) if len(win99) else None,
               "n": int(len(full99))},
    }
    OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("n_rows", "h1", "h2", "h3")}, indent=2))
    for row in table:
        acc = "NA" if row["acc"] is None else f"{row['hits']}/{row['n']} ({row['acc']*100:.0f}%)"
        print(f"{row['arm']:22} d={row['depth']:<4} {acc}")


if __name__ == "__main__":
    main()

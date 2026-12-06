#!/usr/bin/env python3
"""Charts for SWA-vs-full-KV: timing curve + needle accuracy."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "charts"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "axes.titlesize": 16, "axes.labelsize": 12,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "figure.dpi": 140,
    "savefig.dpi": 140, "axes.grid": True, "grid.alpha": 0.3,
})


def save(fig, name):
    p = OUT / name
    fig.tight_layout()
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p)


def fig_prefill():
    rows = json.loads((ROOT / "results" / "llama_bench_fullkv.json").read_text())
    pp = [r for r in rows if r["n_gen"] == 0 and r["n_prompt"] > 0]
    pp.sort(key=lambda r: r["n_prompt"])
    xs = [r["n_prompt"] for r in pp]
    ys = [r["avg_ts"] for r in pp]
    yerr = [r["stddev_ts"] for r in pp]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.errorbar(xs, ys, yerr=yerr, fmt="-o", color="#1d3557", capsize=4, linewidth=2)
    ax.set_xlabel("Prompt length (tokens)")
    ax.set_ylabel("Prefill throughput (tokens/s)")
    ax.set_title("Full-KV prefill on Qwen3-0.6B Q8, 2 CPU threads")
    fig.text(0.01, 0.01,
             "llama-bench b12230, flash-attn on, 5 repetitions. Error bars are the sample standard deviation. "
             "This is full attention, not kernel SWA.",
             fontsize=8)
    save(fig, "prefill_throughput.png")


def fig_needles():
    s = json.loads((ROOT / "results" / "needles_summary.json").read_text())
    depths = [0.0, 0.25, 0.50, 0.75, 0.99]
    arms = ["full", "window-512", "sink64-window-512"]
    labels = {"full": "Full KV", "window-512": "Last 512 tokens", "sink64-window-512": "64-token sink + last 448"}
    colors = {"full": "#1d3557", "window-512": "#c1121f", "sink64-window-512": "#2a9d8f"}
    by = {(r["arm"], r["depth"]): r for r in s["table"]}
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    x = np.arange(len(depths))
    w = 0.25
    for i, arm in enumerate(arms):
        vals, ns = [], []
        for d in depths:
            r = by.get((arm, d))
            vals.append(100 * r["acc"] if r and r["acc"] is not None else 0)
            ns.append(r["n"] if r else 0)
        ax.bar(x + (i-1)*w, vals, w, label=labels[arm], color=colors[arm])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(d*100)}%" for d in depths])
    ax.set_ylabel("Exact-code accuracy (%)")
    ax.set_xlabel("Needle depth in a ~4,096-token haystack")
    ax.set_ylim(0, 115)
    ax.set_title("A 64-token sink finds the fact at the start. The middle is still gone.")
    ax.legend()
    n = by.get(("full", 0.0), {}).get("n", "?")
    fig.text(0.01, 0.01,
             f"Qwen3-0.6B Q8, greedy, thinking off, L≈4096, W=512, K=64. n={n} unique (seed × needle) items per bar. "
             "Accuracy is exact match of the project code.",
             fontsize=8)
    save(fig, "needle_accuracy.png")


def _table(headers, cells, title, filename, subtitle="", figsize=None):
    n_rows = len(cells)
    if figsize is None:
        figsize = (max(11, 0.9*len(headers)+4), 0.45*(n_rows+3)+1.3)
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")
    ax.set_title(title, fontsize=16, pad=12)
    tab = ax.table(cellText=cells, colLabels=headers, loc="center", cellLoc="center")
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    tab.scale(1, 1.35)
    for (r, c), cell in tab.get_celld().items():
        if r == 0:
            cell.set_facecolor("#1d3557")
            cell.set_text_props(color="white", weight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f1faee")
    if subtitle:
        fig.text(0.01, 0.02, subtitle, fontsize=8)
    save(fig, filename)


def table_needles():
    s = json.loads((ROOT / "results" / "needles_summary.json").read_text())
    depths = [0.0, 0.25, 0.50, 0.75, 0.99]
    arms = ["full", "window-512", "sink64-window-512"]
    labels = {"full": "Full KV", "window-512": "Window-512", "sink64-window-512": "Sink-64 + window-512"}
    by = {(r["arm"], r["depth"]): r for r in s["table"]}
    headers = ["Arm"] + [f"Depth {int(d*100)}%" for d in depths]
    cells = []
    for arm in arms:
        row = [labels[arm]]
        for d in depths:
            r = by[(arm, d)]
            row.append(f"{r['hits']}/{r['n']}  ({100*r['acc']:.0f}%)")
        cells.append(row)
    h1, h2, h3 = s["h1"], s["h2"], s["h3"]
    _table(headers, cells, "Needle-in-haystack accuracy on Qwen3-0.6B",
           "table_needles.png",
           "Qwen3-0.6B Q8, greedy, thinking off. n=9 unique (seed × needle) items per cell. "
           "Depth 75% is still outside a 512-token window on a 4,096-token haystack. "
           "95% paired bootstrap, 10,000 draws, seed 20261110.")

    vheaders = ["Claim", "Verdict", "Detail"]
    vcells = [
        ["H1  Start is lost without a prefix",
         h1["status"],
         f"L=4096, W=512, depth 0%: full − window = {h1['diff_pp']:.0f} pp [{h1['lo']:.0f}, {h1['hi']:.0f}]  ({int(h1['full_acc']*9)}/9 vs {int(h1['window_acc']*9)}/9)"],
        ["H2  Sink recovers the start, not the middle",
         h2["status"],
         (f"depth 0%: sink − window = {h2['part_a_sink_minus_window_d0_pp']:.0f} pp [{h2['part_a_lo']:.0f}, {h2['part_a_hi']:.0f}];  "
          f"depth 50%: {h2['part_b_sink_minus_window_d50_pp']:.0f} pp [{h2['part_b_lo']:.0f}, {h2['part_b_hi']:.0f}]")],
        ["H3  Inside the window, quality holds",
         h3["status"],
         f"depth 99%: full − window = {h3['diff_pp']:.0f} pp [{h3['lo']:.0f}, {h3['hi']:.0f}]  ({int(h3['full_acc']*9)}/9 vs {int(h3['window_acc']*9)}/9)"],
    ]
    _table(vheaders, vcells, "Pre-registered verdicts",
           "table_verdicts.png",
           "Rules were written in README.md on 2026-11-10 at 16:43 IST, before the quality runs. "
           "This is prompt-construction windowing, not kernel sliding-window attention. "
           "Where every item in a pair is unanimous, the 95% bootstrap interval collapses to a point.",
           figsize=(14.5, 4.2))


def table_timing():
    rows = json.loads((ROOT / "results" / "llama_bench_fullkv.json").read_text())
    pp = [r for r in rows if r["n_gen"] == 0 and r["n_prompt"] > 0]
    pp.sort(key=lambda r: r["n_prompt"])
    tg = [r for r in rows if r["n_prompt"] == 0 and r["n_gen"] > 0]
    headers = ["Prompt tokens", "Prefill tok/s (mean)", "Std. dev.", "Five repeats (tok/s)"]
    cells = []
    for r in pp:
        samples = ", ".join(f"{x:.1f}" for x in r["samples_ts"])
        cells.append([str(r["n_prompt"]), f"{r['avg_ts']:.1f}", f"{r['stddev_ts']:.1f}", samples])
    if tg:
        r = tg[0]
        samples = ", ".join(f"{x:.1f}" for x in r["samples_ts"])
        cells.append([f"decode only, {r['n_gen']} tokens (empty prefix)",
                      f"{r['avg_ts']:.1f}", f"{r['stddev_ts']:.1f}", samples])
    # KV memory formula
    # 28 layers * 8 kv heads * 128 dim * 2 (K,V) * 2 bytes (f16) = 114688 B/token
    bpt = 28 * 8 * 128 * 2 * 2
    cells.append([f"KV cache formula (f16)", f"{bpt} bytes/token",
                  f"{bpt/1024:.1f} KiB/token",
                  f"{bpt*4096/1024/1024:.1f} MiB at 4,096 tokens"])
    _table(headers, cells, "Full-KV cost on Qwen3-0.6B Q8, 2 CPU threads",
           "table_timing.png",
           "llama-bench b12230, 5 repetitions, flash-attn on. The 2,048-token prefill and empty-prefix decode each have one slow outlier, reported in the repeats. Memory is the analytical KV size, not an RSS measurement.")


if __name__ == "__main__":
    fig_prefill()
    table_timing()
    if (ROOT / "results" / "needles_summary.json").exists():
        fig_needles()
        table_needles()
        # verdicts table written inside table_needles()
    print("done")

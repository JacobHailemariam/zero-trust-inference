"""Draw the README figures from files in results/. Every number comes from those files.

Writes a light and a dark SVG for each figure into docs/img/.
Run: python experiments/readme_figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "img"

THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7",
                  axis="#c2c2c2", s1="#257de0", s2="#f47230", s3="#00b894"),
    "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030",
                 axis="#474747", s1="#338ced", s2="#e76624", s3="#00a888"),
}
BAR_H = 0.34


def _style(ax, fig, t):
    fig.patch.set_facecolor(t["surface"])
    ax.set_facecolor(t["surface"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(t["axis"])
    ax.tick_params(colors=t["ink2"], length=0, labelsize=10)
    ax.xaxis.grid(True, color=t["grid"], linewidth=1)
    ax.set_axisbelow(True)


def _title(fig, t, title, subtitle):
    fig.text(0.02, 0.93, title, color=t["ink"], fontsize=13, fontweight="semibold")
    fig.text(0.02, 0.85, subtitle, color=t["ink2"], fontsize=10)


def baseline_outcomes(t, mode):
    s = json.loads((ROOT / "results/phase2/baseline_summary.json").read_text())
    rows = [("Greedy (T = 0)", s["greedy"]), ("Sampled (T = 0.7)", s["sampled"])]
    parts = [("correct", "Correct", "s1"), ("wrong_number", "Wrong number", "s2"),
             ("bad_format", "Bad format", "s3")]
    fig, ax = plt.subplots(figsize=(8, 3.0))
    _style(ax, fig, t)
    for y, (_, r) in enumerate(rows):
        left = 0
        for key, label, slot in parts:
            n = r["outcomes"].get(key, 0)
            ax.barh(y, n - 1.2, left=left, height=BAR_H, color=t[slot],
                    label=label if y == 0 else None)  # 1.2-unit surface gap between segments
            left += n
        ax.text(left + 3, y, f"{r['success_rate']:.0%} correct", va="center",
                color=t["ink"], fontsize=10)
    ax.set_yticks(range(len(rows)), [name for name, _ in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 235)
    ax.set_xticks([0, 50, 100, 150, 200])
    ax.set_xlabel("Test problems (200 held-out a + b sums)", color=t["ink2"], fontsize=10)
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.38), ncol=3, frameon=False,
                    fontsize=10, handlelength=1.0, handleheight=1.0)
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])
    _title(fig, t, "Untrained Qwen2.5-0.5B on the arithmetic task",
           "Strict reward: only an exact 'ANSWER: <n>' line counts")
    fig.subplots_adjust(left=0.2, right=0.97, top=0.75, bottom=0.36)
    fig.savefig(OUT / f"baseline_{mode}.svg", facecolor=t["surface"])
    plt.close(fig)


def kv_cache_speed(t, mode):
    s = json.loads((ROOT / "results/phase1/summary.json").read_text())["timings"]
    rows = [("With KV cache", s["greedy_cached_s"]), ("Without KV cache", s["greedy_uncached_s"])]
    fig, ax = plt.subplots(figsize=(8, 2.4))
    _style(ax, fig, t)
    for y, (_, sec) in enumerate(rows):
        ax.barh(y, sec, height=BAR_H, color=t["s1"])
        ax.text(sec + 0.8, y, f"{sec:.1f} s", va="center", color=t["ink"], fontsize=10)
    ax.set_yticks(range(len(rows)), [name for name, _ in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 68)
    ax.set_xlabel("Seconds (8 prompts x 32 greedy tokens, CPU fp32)", color=t["ink2"], fontsize=10)
    speedup = s["greedy_uncached_s"] / s["greedy_cached_s"]
    _title(fig, t, f"The KV cache makes decoding {speedup:.1f}x faster",
           "Same tokens either way: cached and uncached greedy outputs match exactly")
    fig.subplots_adjust(left=0.2, right=0.97, top=0.70, bottom=0.25)
    fig.savefig(OUT / f"kv_cache_{mode}.svg", facecolor=t["surface"])
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans", "sans-serif"]
    plt.rcParams["svg.fonttype"] = "path"
    for mode, t in THEMES.items():
        baseline_outcomes(t, mode)
        kv_cache_speed(t, mode)
    print("wrote", sorted(p.name for p in OUT.glob("*.svg")))


if __name__ == "__main__":
    main()

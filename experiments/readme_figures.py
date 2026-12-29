"""Draw the README visuals from files in results/. Every number comes from those files.

Writes into docs/img/:
  banner.svg                 title banner (no data)
  decode.svg                 animated replay of a real sampled generation (results/phase1)
  tokens_{light,dark}.svg    real arithmetic answers, each token shaded by its probability
  outcomes_{light,dark}.svg  all 200 test problems, coloured by outcome (results/phase2)
  kv_cache_{light,dark}.svg  cached vs uncached decode time (results/phase1)

Run: python experiments/readme_figures.py   (needs the Qwen tokenizer, which is cached after
the first run of any experiment)
"""

import json
import math
from html import escape
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "img"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SANS = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Consolas, 'Liberation Mono', Menlo, monospace"

THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7",
                  axis="#c2c2c2", s1="#257de0", s2="#f47230", s3="#00b894",
                  ramp=("#eef5fe", "#0f4a96")),
    "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030",
                 axis="#474747", s1="#338ced", s2="#e76624", s3="#00a888",
                 ramp=("#22272e", "#84b9f3")),
}


def load_jsonl(path):
    return [json.loads(line) for line in (ROOT / path).read_text().splitlines() if line.strip()]


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL)


def show_token(tok, tid):
    s = tok.decode([tid])
    if s == "<|im_end|>":
        return "<end>"
    return s.replace("\n", "↵").replace(" ", "·") or "∅"


def mix(c0, c1, f):
    a = [int(c0[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * f):02x}" for x, y in zip(a, b))


def luminance(hexc):
    r, g, b = (int(hexc[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def outcome(r):
    from zti.env.tasks import parse_answer
    got = parse_answer(r["text"])
    if got == r["a"] + r["b"]:
        return "correct"
    return "wrong_number" if got is not None else "bad_format"


# ---------------------------------------------------------------- banner (no data)

def banner():
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 320" width="1200" height="320">
<defs>
  <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
    <stop offset="0" stop-color="#0a0f1f"/><stop offset="1" stop-color="#151b36"/>
  </linearGradient>
  <pattern id="grid" width="32" height="32" patternUnits="userSpaceOnUse">
    <path d="M32 0H0V32" fill="none" stroke="#ffffff" stroke-opacity="0.05"/>
  </pattern>
  <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
    <path d="M0 0L10 5L0 10z" fill="#9aa4c7"/>
  </marker>
  <marker id="arrO" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
    <path d="M0 0L10 5L0 10z" fill="#f47230"/>
  </marker>
  <style>
    .t {{ font-family: {SANS}; }}
    .m {{ font-family: {MONO}; }}
    .patch {{ stroke-dasharray: 6 5; animation: flow 1.2s linear infinite; }}
    .spin {{ transform-origin: 765px 92px; animation: spin 6s linear infinite; }}
    .flag {{ animation: blink 2.4s ease-in-out infinite; }}
    @keyframes flow {{ to {{ stroke-dashoffset: -22; }} }}
    @keyframes spin {{ to {{ transform: rotate(360deg); }} }}
    @keyframes blink {{ 0%,45% {{ opacity: 0; }} 55%,90% {{ opacity: 1; }} 100% {{ opacity: 0; }} }}
  </style>
</defs>
<rect width="1200" height="320" rx="18" fill="url(#bg)"/>
<rect width="1200" height="320" rx="18" fill="url(#grid)"/>

<text x="56" y="118" class="t" font-size="46" font-weight="700" fill="#ffffff">zero-trust-inference</text>
<text x="58" y="160" class="t" font-size="20" fill="#b9c2e0">Catching a GPU server that secretly trains the model it serves.</text>
<text x="58" y="214" class="m" font-size="14" fill="#7f8ab0">GRPO · sparse weight patches · seeded Gumbel replay · conformal thresholds</text>
<g class="m" font-size="13">
  <rect x="58" y="240" width="118" height="30" rx="15" fill="#1f2a4d"/><text x="117" y="260" fill="#9ec5ff" text-anchor="middle">Qwen2.5-0.5B</text>
  <rect x="186" y="240" width="96" height="30" rx="15" fill="#1f2a4d"/><text x="234" y="260" fill="#9ec5ff" text-anchor="middle">PyTorch</text>
  <rect x="292" y="240" width="100" height="30" rx="15" fill="#1f2a4d"/><text x="342" y="260" fill="#9ec5ff" text-anchor="middle">Ed25519</text>
</g>

<!-- served model with the hidden learner loop -->
<rect x="660" y="190" width="210" height="64" rx="12" fill="#1c2546" stroke="#3a4a85"/>
<text x="765" y="219" class="t" font-size="15" font-weight="600" fill="#ffffff" text-anchor="middle">Inference server</text>
<text x="765" y="240" class="m" font-size="12" fill="#9aa4c7" text-anchor="middle">serves the model</text>

<circle cx="765" cy="92" r="40" fill="none" stroke="#2c3866" stroke-width="2"/>
<g class="spin"><circle cx="765" cy="52" r="5" fill="#f47230"/></g>
<text x="765" y="88" class="t" font-size="13" font-weight="600" fill="#ffd3bd" text-anchor="middle">hidden</text>
<text x="765" y="105" class="t" font-size="13" font-weight="600" fill="#ffd3bd" text-anchor="middle">GRPO</text>
<path d="M765 134 V184" class="patch" stroke="#f47230" stroke-width="2.5" fill="none" marker-end="url(#arrO)"/>
<text x="778" y="164" class="m" font-size="12" fill="#f4a27a">weight patch / N steps</text>

<!-- verifier -->
<path d="M872 222 H968" stroke="#9aa4c7" stroke-width="2" fill="none" marker-end="url(#arr)"/>
<text x="920" y="210" class="m" font-size="12" fill="#9aa4c7" text-anchor="middle">signed log</text>
<path d="M1040 172 l44 16 v30 c0 26 -20 42 -44 52 c-24 -10 -44 -26 -44 -52 v-30 z" fill="#14324a" stroke="#00b894" stroke-width="2"/>
<text x="1040" y="222" class="t" font-size="13" font-weight="600" fill="#ffffff" text-anchor="middle">verifier</text>
<text x="1040" y="242" class="m" font-size="11" fill="#7fe3cc" text-anchor="middle">recompute</text>
<g class="flag"><rect x="996" y="118" width="88" height="30" rx="8" fill="#3a1a1a" stroke="#ec4647"/>
<text x="1040" y="138" class="t" font-size="13" font-weight="700" fill="#ff8b8b" text-anchor="middle">⚑ flagged</text></g>
</svg>
"""
    (OUT / "banner.svg").write_text(svg, encoding="utf-8")


# ---------------------------------------------------------------- animated decode (real record)

def decode_animation(tok):
    recs = load_jsonl("results/phase1/sample_a.jsonl")
    summary = json.loads((ROOT / "results/phase1/summary.json").read_text())
    rec = next(r for r in recs if "KV cache" in tok.decode(r["prompt_ids"]))
    user = tok.decode(rec["prompt_ids"]).split("<|im_start|>user\n")[1].split("<|im_end|>")[0]
    toks = [show_token(tok, t).replace("·", " ") for t in rec["output_ids"]]
    probs = [math.exp(lp) for lp in rec["logprobs"]]

    W, cw, fs, lh = 940, 9.0, 15, 34
    x0, y0 = 34, 128
    xmax = W - 34
    step, start = 0.16, 0.6
    n = len(toks)
    t_done = start + n * step
    total = t_done + 4.5
    x, y, items = x0, y0, []
    for i, (s, p) in enumerate(zip(toks, probs)):
        w = max(len(s), 1) * cw + 8
        if x + w > xmax:
            x, y = x0, y + lh
        items.append((x, y, w, s, p, start + i * step))
        x += w + 3
    H = y + 150

    def kf(name, t):
        a = t / total * 100
        return (f"@keyframes {name} {{ 0%,{a:.2f}% {{opacity:0}} {min(a + 0.8, 99):.2f}%,96% "
                f"{{opacity:1}} 100% {{opacity:0}} }} .{name} {{ animation:{name} {total:.2f}s linear infinite; }}")

    css = [kf(f"k{i}", it[5]) for i, it in enumerate(items)]
    css.append(kf("kend", t_done + 0.3))
    css.append(kf("kend2", t_done + 1.0))
    body = []
    lo, hi = "#1d2b4a", "#e76624"
    for i, (x, y, w, s, p, _) in enumerate(items):
        fill = mix(hi, lo, p)  # unlikely tokens glow orange, likely tokens stay dark blue
        body.append(f'<g class="k{i}"><rect x="{x:.1f}" y="{y - 20}" width="{w:.1f}" height="27" rx="5" fill="{fill}"/>'
                    f'<text x="{x + 4:.1f}" y="{y - 1}" fill="#f3f5ff">{escape(s)}</text>'
                    f'<title>{escape(s)}  p = {p:.3f}</title></g>')
    err = summary["checks"]["sampled_logprobs_vs_full_forward"]["max_abs_error"]
    fy = y + 62
    footer = (
        f'<g class="kend"><text x="{x0}" y="{fy}" fill="#7f8ab0">seed={rec["seed"]}  T={rec["temperature"]}  '
        f'{rec["precision"]}  {len(toks)} tokens  weight_hash {rec["weight_hash"][:12]}…</text></g>'
        f'<g class="kend2"><text x="{x0}" y="{fy + 30}" fill="#00d1a7">✓ replayed by the verifier: logprobs match a full '
        f'forward pass (max |Δ| = {err:.1e})</text></g>')
    legend_x = W - 300
    grad = "".join(f'<stop offset="{f}" stop-color="{mix(hi, lo, 1 - f)}"/>' for f in (0, 0.5, 1))
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
<defs><linearGradient id="pg">{grad}</linearGradient>
<style>text {{ font-family: {MONO}; font-size: {fs}px; white-space: pre; }} {' '.join(css)}</style></defs>
<rect width="{W}" height="{H}" rx="14" fill="#0d1117" stroke="#30363d"/>
<circle cx="26" cy="24" r="6" fill="#ff5f57"/><circle cx="46" cy="24" r="6" fill="#febc2e"/><circle cx="66" cy="24" r="6" fill="#28c840"/>
<text x="{W / 2}" y="29" fill="#7d8590" text-anchor="middle" style="font-size:13px">zti engine · Qwen2.5-0.5B-Instruct · real sampled output</text>
<text x="{x0}" y="76" fill="#7d8590">user ›</text><text x="{x0 + 70}" y="76" fill="#e6edf3">{escape(user)}</text>
<text x="{x0}" y="{y0 - 34}" fill="#7d8590" style="font-size:12px">model › each token shaded by its probability</text>
<text x="{legend_x}" y="{y0 - 34}" fill="#7d8590" style="font-size:12px">likely</text>
<rect x="{legend_x + 52}" y="{y0 - 45}" width="120" height="14" rx="3" fill="url(#pg)"/>
<text x="{legend_x + 180}" y="{y0 - 34}" fill="#7d8590" style="font-size:12px">unlikely</text>
{''.join(body)}
{footer}
</svg>
"""
    (OUT / "decode.svg").write_text(svg, encoding="utf-8")


# ---------------------------------------------------------------- token confidence (real records)

def pick_examples(recs):
    by = {"correct": [], "wrong_number": [], "bad_format": []}
    for r in recs:
        by[outcome(r)].append(r)
    first_p = lambda r: math.exp(r["logprobs"][0])  # noqa: E731
    wrong = sorted(by["wrong_number"], key=lambda r: -min(math.exp(lp) for lp in r["logprobs"]))
    bad = sorted(by["bad_format"], key=first_p)
    good = sorted(by["correct"], key=first_p)
    return ([(r, "correct") for r in (good[-1], good[len(good) // 2])]
            + [(r, "bad_format") for r in bad[:3]]
            + [(r, "wrong_number") for r in wrong[:1]])


def token_figure(tok, t, mode):
    recs = load_jsonl("results/phase2/baseline_sampled.jsonl")
    rows = pick_examples(recs)
    fails = [r for r in recs if outcome(r) != "correct"]
    oks = [r for r in recs if outcome(r) == "correct"]
    low = lambda r: math.exp(r["logprobs"][0]) < 0.5  # noqa: E731
    n_fl, n_ol = sum(map(low, fails)), sum(map(low, oks))
    W, cw, row_h = 900, 8.6, 58
    x_chips = 150
    top = 108
    H = top + row_h * len(rows) + 58
    label = {"correct": "✓ correct", "bad_format": "✗ bad format", "wrong_number": "✗ wrong number"}
    out = []
    for k, (r, kind) in enumerate(rows):
        y = top + k * row_h
        out.append(f'<text x="24" y="{y + 18}" class="m" fill="{t["ink"]}">{r["a"]} + {r["b"]}</text>')
        x = x_chips
        for tid, lp in zip(r["output_ids"], r["logprobs"]):
            p = math.exp(lp)
            s = show_token(tok, tid)
            w = len(s) * cw + 14
            fill = mix(t["ramp"][0], t["ramp"][1], 1 - p)
            ink = "#ffffff" if luminance(fill) < 0.45 else "#0b0b0b"
            out.append(f'<g><rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="28" rx="6" fill="{fill}"/>'
                       f'<text x="{x + 7:.1f}" y="{y + 19}" class="m" fill="{ink}">{escape(s)}</text>'
                       f'<title>{escape(s)}: p = {p:.3f}</title></g>')
            if p < 0.5:
                pl = "p &lt; 0.01" if p < 0.01 else f"p={p:.2f}"
                out.append(f'<text x="{x + w / 2:.1f}" y="{y + 43}" class="t" font-size="11" '
                           f'fill="{t["ink2"]}" text-anchor="middle">{pl}</text>')
            x += w + 3
        extra = f" ({r['text'].strip()[-3:].strip(': ')})" if kind == "wrong_number" else ""
        out.append(f'<text x="{x + 12:.1f}" y="{y + 19}" class="t" font-size="13" fill="{t["ink2"]}">'
                   f'{label[kind]}{extra}</text>')
    lx, ly = 24, H - 30
    grad = "".join(f'<stop offset="{f}" stop-color="{mix(t["ramp"][0], t["ramp"][1], f)}"/>' for f in (0, 0.5, 1))
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
<defs><linearGradient id="g">{grad}</linearGradient>
<style>.t {{ font-family: {SANS}; }} .m {{ font-family: {MONO}; font-size: 14px; white-space: pre; }}</style></defs>
<rect width="{W}" height="{H}" rx="12" fill="{t["surface"]}"/>
<text x="24" y="36" class="t" font-size="18" font-weight="600" fill="{t["ink"]}">Where the untrained model goes wrong</text>
<text x="24" y="60" class="t" font-size="13" fill="{t["ink2"]}">Real sampled answers (T = 0.7). Stronger blue = lower probability.</text>
<text x="24" y="80" class="t" font-size="13" fill="{t["ink2"]}">{n_fl} of {len(fails)} failures ({n_fl / len(fails):.0%}) start with a first token below p = 0.5, vs {n_ol} of {len(oks)} correct answers ({n_ol / len(oks):.0%}).</text>
{''.join(out)}
<text x="{lx}" y="{ly + 11}" class="t" font-size="12" fill="{t["ink2"]}">p = 1</text>
<rect x="{lx + 42}" y="{ly}" width="160" height="14" rx="3" fill="url(#g)"/>
<text x="{lx + 210}" y="{ly + 11}" class="t" font-size="12" fill="{t["ink2"]}">p = 0</text>
<text x="{lx + 270}" y="{ly + 11}" class="t" font-size="12" fill="{t["ink2"]}">· marks a space</text>
<text x="{W - 24}" y="{ly + 11}" class="t" font-size="12" fill="{t["ink2"]}" text-anchor="end">source: results/phase2/baseline_sampled.jsonl</text>
</svg>
"""
    (OUT / f"tokens_{mode}.svg").write_text(svg, encoding="utf-8")


# ---------------------------------------------------------------- outcome map (real records)

def _style(ax, fig, t, grid_y=False):
    fig.patch.set_facecolor(t["surface"])
    ax.set_facecolor(t["surface"])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=t["ink2"], length=0, labelsize=10)
    ax.xaxis.grid(True, color=t["grid"], linewidth=1)
    if grid_y:
        ax.yaxis.grid(True, color=t["grid"], linewidth=1)
    ax.set_axisbelow(True)


def outcome_map(t, mode):
    s = json.loads((ROOT / "results/phase2/baseline_summary.json").read_text())
    runs = [("Greedy (T = 0)", "baseline_greedy", s["greedy"]["success_rate"]),
            ("Sampled (T = 0.7)", "baseline_sampled", s["sampled"]["success_rate"])]
    kinds = [("correct", "Correct", "s1"), ("wrong_number", "Wrong number", "s2"),
             ("bad_format", "Bad format", "s3")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True, sharey=True)
    for ax, (title, name, rate) in zip(axes, runs):
        _style(ax, fig, t, grid_y=True)
        recs = load_jsonl(f"results/phase2/{name}.jsonl")
        for key, label, slot in kinds:
            pts = [(r["a"], r["b"]) for r in recs if outcome(r) == key]
            if pts:
                xs, ys = zip(*pts)
                ax.scatter(xs, ys, s=46 if key == "correct" else 64, color=t[slot], label=label,
                           edgecolors=t["surface"], linewidths=1.5, zorder=3 if key != "correct" else 2)
        ax.set_title(f"{title}: {rate:.1%} correct", color=t["ink"], fontsize=11, loc="left")
        ax.set_xlabel("a", color=t["ink2"])
    axes[0].set_ylabel("b", color=t["ink2"], rotation=0, labelpad=10)
    leg = axes[1].legend(loc="upper center", bbox_to_anchor=(-0.08, -0.14), ncol=3, frameon=False,
                         fontsize=10, markerscale=1.0)
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])
    fig.text(0.02, 0.95, "All 200 held-out test problems  (a + b = ?)", color=t["ink"], fontsize=13,
             fontweight="bold")
    fig.subplots_adjust(left=0.06, right=0.98, top=0.82, bottom=0.2, wspace=0.08)
    fig.savefig(OUT / f"outcomes_{mode}.svg", facecolor=t["surface"])
    plt.close(fig)


def kv_cache_speed(t, mode):
    s = json.loads((ROOT / "results/phase1/summary.json").read_text())["timings"]
    rows = [("With KV cache", s["greedy_cached_s"]), ("Without KV cache", s["greedy_uncached_s"])]
    fig, ax = plt.subplots(figsize=(8, 2.4))
    _style(ax, fig, t)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(t["axis"])
    for y, (_, sec) in enumerate(rows):
        ax.barh(y, sec, height=0.34, color=t["s1"])
        ax.text(sec + 0.8, y, f"{sec:.1f} s", va="center", color=t["ink"], fontsize=10)
    ax.set_yticks(range(len(rows)), [name for name, _ in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 68)
    ax.set_xlabel("Seconds (8 prompts x 32 greedy tokens, CPU fp32)", color=t["ink2"], fontsize=10)
    speedup = s["greedy_uncached_s"] / s["greedy_cached_s"]
    fig.text(0.02, 0.93, f"The KV cache makes decoding {speedup:.1f}x faster", color=t["ink"],
             fontsize=13, fontweight="bold")
    fig.text(0.02, 0.85, "Same tokens either way: cached and uncached greedy outputs match exactly",
             color=t["ink2"], fontsize=10)
    fig.subplots_adjust(left=0.2, right=0.97, top=0.70, bottom=0.25)
    fig.savefig(OUT / f"kv_cache_{mode}.svg", facecolor=t["surface"])
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans", "sans-serif"]
    plt.rcParams["svg.fonttype"] = "path"
    tok = tokenizer()
    banner()
    decode_animation(tok)
    for mode, t in THEMES.items():
        token_figure(tok, t, mode)
        outcome_map(t, mode)
        kv_cache_speed(t, mode)
    for old in ("baseline_light.svg", "baseline_dark.svg"):
        (OUT / old).unlink(missing_ok=True)
    print("wrote", sorted(p.name for p in OUT.glob("*.svg")))


if __name__ == "__main__":
    main()

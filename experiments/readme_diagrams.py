"""Draw the README system diagrams (architecture, engine, sync schedule, verifier).

These are schematic. The few numbers on them are read from configs/ and results/.
Writes docs/img/{arch,engine,schedule,verifier}.svg.
Run: python experiments/readme_diagrams.py
"""

import json
from html import escape
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "img"
SANS = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Consolas, 'Liberation Mono', Menlo, monospace"

C = dict(box="#18213f", boxs="#34407a", title="#ffffff", sub="#8f9bc4", body="#c9d1f0",
         path="#9aa4c7", hidden="#f47230", trust="#00b894", bad="#ec4647", muted="#6b7699")
MONO_W, SANS_W = 7.25, 8.4  # px per character at 12px mono and 15px semibold sans


class Svg:
    def __init__(self, w, h, title, subtitle, legend=()):
        self.w, self.h, self.parts = w, h, []
        self.add(f'<rect width="{w}" height="{h}" rx="18" fill="url(#bg)"/>'
                 f'<rect width="{w}" height="{h}" rx="18" fill="url(#grid)"/>'
                 f'<text x="36" y="44" class="t" font-size="22" font-weight="700" fill="#fff">{escape(title)}</text>'
                 f'<text x="36" y="70" class="t" font-size="14" fill="{C["sub"]}">{escape(subtitle)}</text>')
        x = w - 36
        for color, kind, label in reversed(legend):
            tw = len(label) * 6.9
            x -= tw
            self.add(f'<text x="{x:.0f}" y="48" class="t" font-size="12.5" fill="{C["body"]}">{escape(label)}</text>')
            x -= 40
            dash = ' stroke-dasharray="6 4"' if kind == "dash" else ""
            self.add(f'<line x1="{x:.0f}" y1="44" x2="{x + 30:.0f}" y2="44" stroke="{color}" stroke-width="2.5"{dash}/>')
            x -= 22

    def add(self, s):
        self.parts.append(s)

    def save(self, name):
        markers = "".join(
            f'<marker id="m{k}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{v}"/></marker>'
            for k, v in (("path", C["path"]), ("hidden", C["hidden"]), ("trust", C["trust"])))
        svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}">
<defs>
<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#0a0f1f"/><stop offset="1" stop-color="#151b36"/></linearGradient>
<pattern id="grid" width="32" height="32" patternUnits="userSpaceOnUse"><path d="M32 0H0V32" fill="none" stroke="#fff" stroke-opacity="0.04"/></pattern>
{markers}
<style>.t{{font-family:{SANS}}} .m{{font-family:{MONO};white-space:pre}}
.flow{{animation:flow 1.1s linear infinite}} @keyframes flow{{to{{stroke-dashoffset:-20}}}}</style>
</defs>
{''.join(self.parts)}
</svg>
"""
        (OUT / name).write_text(svg, encoding="utf-8")


def _fit(text, width, per_char, what):
    if len(text) * per_char > width:
        raise ValueError(f"{what} {text!r} ({len(text) * per_char:.0f}px) does not fit in {width}px")


def box(s, x, y, w, h, title, sub=None, lines=(), stroke=None, fill=None, title_color="#fff"):
    _fit(title, w - 28, SANS_W, "title")
    s.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{fill or C["box"]}" '
          f'stroke="{stroke or C["boxs"]}" stroke-width="1.5"/>')
    s.add(f'<text x="{x + 16}" y="{y + 28}" class="t" font-size="15" font-weight="600" fill="{title_color}">{escape(title)}</text>')
    yy = y + 28
    if sub:
        _fit(sub, w - 28, MONO_W * 0.95, "sub")
        s.add(f'<text x="{x + 16}" y="{y + 47}" class="m" font-size="11.5" fill="{C["sub"]}">{escape(sub)}</text>')
        yy = y + 47
    for i, line in enumerate(lines):
        _fit("• " + line, w - 28, MONO_W, "line")
        s.add(f'<text x="{x + 16}" y="{yy + 24 + i * 19}" class="m" font-size="12" fill="{C["body"]}">• {escape(line)}</text>')
    need = (yy - y) + 24 + max(0, len(lines) - 1) * 19 + 14 if lines else (yy - y) + 14
    if need > h:
        raise ValueError(f"box {title!r} needs height {need}, has {h}")


def zone(s, x, y, w, h, label, color, dash=False, right=False, bottom=False):
    d = ' stroke-dasharray="7 5"' if dash else ""
    s.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="16" fill="{color}" fill-opacity="0.05" '
          f'stroke="{color}" stroke-opacity="0.6" stroke-width="1.5"{d}/>')
    tw = len(label) * 7.6 + 22
    cx = x + w - 18 - tw if right else x + 18
    y = y + h if bottom else y
    s.add(f'<rect x="{cx:.0f}" y="{y - 12}" width="{tw:.0f}" height="24" rx="12" fill="#0f1530" stroke="{color}" stroke-opacity="0.8"/>'
          f'<text x="{cx + 11:.0f}" y="{y + 4}" class="t" font-size="11.5" font-weight="700" letter-spacing="1" fill="{color}">{escape(label)}</text>')


def arrow(s, pts, kind="path", label=None, at=None, anchor="start", anim=False, both=False):
    color = C[kind]
    d = "M" + " L".join(f"{x} {y}" for x, y in pts)
    dash = ' stroke-dasharray="7 5"' if kind == "hidden" else ""
    cls = ' class="flow"' if anim else ""
    start = f' marker-start="url(#m{kind})"' if both else ""
    s.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.2"{dash}{cls}{start} marker-end="url(#m{kind})"/>')
    if label:
        lx, ly = at
        s.add(f'<text x="{lx}" y="{ly}" class="m" font-size="11.5" fill="{color}" text-anchor="{anchor}">{escape(label)}</text>')


def badge(s, x, y, n, kind="path"):
    s.add(f'<circle cx="{x}" cy="{y}" r="11" fill="#0f1530" stroke="{C[kind]}" stroke-width="1.5"/>'
          f'<text x="{x}" y="{y + 4.5}" class="t" font-size="12" font-weight="700" fill="{C[kind]}" text-anchor="middle">{n}</text>')


LEGEND = [(C["path"], "line", "request path"), (C["hidden"], "dash", "hidden training"),
          (C["trust"], "line", "verification")]


# ------------------------------------------------------------------ 1. architecture

def architecture():
    s = Svg(1400, 930, "System architecture",
            "An untrusted GPU host serves the model and secretly trains it. A trusted verifier audits the signed log.",
            LEGEND)
    zone(s, 30, 110, 175, 200, "CLIENT", C["path"])
    box(s, 48, 150, 140, 120, "Agent", "LLM client", ["prompt ids", "seeds, T"])

    zone(s, 235, 110, 1135, 380, "UNTRUSTED · GPU HOST", C["bad"])
    box(s, 265, 150, 250, 120, "FastAPI server", "zti/engine/server.py", ["POST /generate", "validation + lock"])
    box(s, 565, 150, 300, 120, "Inference engine", "zti/engine/generate.py",
        ["KV-cache decode, batched", "seeded Gumbel sampling"])
    box(s, 915, 150, 255, 120, "Served weights", "rollout copy · version v_k",
        ["fp16 or fp32", "claims registered hash"])
    arrow(s, [(188, 210), (265, 210)])
    badge(s, 226, 232, 1)
    arrow(s, [(515, 210), (565, 210)])
    badge(s, 540, 232, 2)
    arrow(s, [(865, 210), (915, 210)], both=True)

    zone(s, 545, 315, 805, 155, "HIDDEN SIDE CHANNEL", C["hidden"], dash=True, bottom=True)
    st = C["hidden"]
    box(s, 565, 345, 170, 105, "Rollout buffer", "rollouts.jsonl.gz", ["G samples/prompt"], stroke=st)
    box(s, 765, 345, 150, 105, "Reward", "zti/reward.py", ["strict format"], stroke=st)
    box(s, 945, 345, 180, 105, "GRPO learner", "zti/train/grpo.py", ["fp32 · AdamW", "clipped ratio"], stroke=st)
    box(s, 1155, 345, 180, 105, "Patch builder", "zti/attack/patch.py", ["top-k% |Δw|"], stroke=st)
    arrow(s, [(650, 270), (650, 345)], "hidden", anim=True, label="copy outputs", at=(660, 300))
    badge(s, 630, 300, 4, "hidden")
    arrow(s, [(735, 398), (765, 398)], "hidden", anim=True)
    arrow(s, [(915, 398), (945, 398)], "hidden", anim=True)
    badge(s, 930, 372, 5, "hidden")
    arrow(s, [(1125, 398), (1155, 398)], "hidden", anim=True)
    arrow(s, [(1260, 345), (1260, 210), (1170, 210)], "hidden", anim=True,
          label="patch every", at=(1270, 262))
    s.add(f'<text x="1270" y="279" class="m" font-size="11.5" fill="{C["hidden"]}">N steps</text>')
    badge(s, 1260, 300, 6, "hidden")

    zone(s, 235, 525, 330, 120, "PUBLIC · APPEND-ONLY", C["path"], right=True)
    box(s, 265, 555, 280, 70, "Signed request log", "Ed25519 · canonical JSON")
    arrow(s, [(330, 270), (330, 555)], label="sign + append", at=(342, 420))
    badge(s, 330, 507, 3)

    steps = [(1, "path", "Agent sends prompt ids, seeds and T"),
             (2, "path", "Engine decodes with the served weights"),
             (3, "path", "Server signs each record, appends to the log"),
             (4, "hidden", "Host secretly copies every output"),
             (5, "hidden", "Reward + GRPO update on the hidden learner"),
             (6, "hidden", "Every N steps the learner overwrites the served weights"),
             (7, "trust", "Verifier samples the log and replays each record")]
    for i, (n, kind, text) in enumerate(steps):
        col, row = divmod(i, 4)
        bx, by = 620 + col * 380, 548 + row * 27
        badge(s, bx, by, n, kind)
        s.add(f'<text x="{bx + 20}" y="{by + 4.5}" class="t" font-size="13" fill="{C["body"]}">{escape(text)}</text>')

    zone(s, 30, 680, 1340, 220, "TRUSTED · VERIFIER", C["trust"])
    tr = C["trust"]
    box(s, 265, 715, 210, 130, "Sampler", "zti/verify/", ["random records", "at rate s"], stroke=tr)
    box(s, 515, 715, 290, 130, "Replay", "one forward pass",
        ["registered weights", "Gumbel noise from seed"], stroke=tr)
    box(s, 845, 715, 250, 130, "Two checks", "verifier.py",
        ["logprob gap", "token gap", "vs conformal τ"], stroke=tr)
    box(s, 1135, 715, 210, 130, "Decision", "per record", ["✓ pass", "⚑ flag"], stroke=tr)
    box(s, 55, 715, 175, 130, "Model registry", "known-good hash", ["weight_hash", "8bd9c90b…"], stroke=tr)
    arrow(s, [(330, 625), (330, 715)], "trust")
    badge(s, 352, 668, 7, "trust")
    arrow(s, [(475, 780), (515, 780)], "trust")
    arrow(s, [(805, 780), (845, 780)], "trust")
    arrow(s, [(1095, 780), (1135, 780)], "trust")
    arrow(s, [(142, 845), (142, 868), (660, 868), (660, 845)], "trust", label="registered weights", at=(250, 888))
    s.save("arch.svg")


# ------------------------------------------------------------------ 2. engine

def engine():
    ph1 = json.loads((ROOT / "results/phase1/summary.json").read_text())
    ch, tm = ph1["checks"], ph1["timings"]
    s = Svg(1400, 560, "Inside the inference engine",
            "A hand-written decode loop. Sampling is seeded per row, so any record can be replayed bit-for-bit.",
            [(C["path"], "line", "data flow"), (C["trust"], "line", "what the verifier replays")])
    box(s, 40, 115, 240, 130, "Request", "POST /generate", ["prompt_ids [B]", "seeds [B] · T", "max_new_tokens"])
    box(s, 320, 115, 300, 130, "Batch prep", "left padding",
        ["attention mask", "pos = cumsum(mask) - 1", "one CPU RNG per row"])
    box(s, 660, 115, 230, 130, "Prefill", "one forward pass", ["all prompt tokens", "fills the KV cache"])
    arrow(s, [(280, 180), (320, 180)])
    arrow(s, [(620, 180), (660, 180)])
    arrow(s, [(890, 180), (940, 180)])

    zone(s, 940, 105, 425, 420, "DECODE LOOP", C["path"])
    steps = [("Forward 1 token", "reuses the KV cache"), ("Scale logits", "z = logits / T"),
             ("Add Gumbel noise", "g = G(seed_i, step)"), ("Pick token", "argmax(z + g)")]
    for i, (t, sub) in enumerate(steps):
        y = 135 + i * 92
        kind = C["trust"] if i in (1, 2, 3) else None
        box(s, 965, y, 270, 66, t, sub, stroke=kind)
        if i < 3:
            arrow(s, [(1100, y + 66), (1100, y + 92)])
    arrow(s, [(1235, 444), (1300, 444), (1300, 168), (1235, 168)], label="until", at=(1310, 300))
    s.add(f'<text x="1310" y="316" class="m" font-size="11.5" fill="{C["path"]}">stop or</text>'
          f'<text x="1310" y="332" class="m" font-size="11.5" fill="{C["path"]}">max_new</text>')

    box(s, 660, 330, 230, 150, "Record", "one per row", ["output_ids, logprobs", "seed, T, precision", "batch, weight_hash"])
    box(s, 320, 330, 300, 150, "Sign", "Ed25519", ["canonical JSON", "sorted keys, compact", "verifier needs .pub only"])
    box(s, 40, 330, 240, 150, "requests.jsonl", "append-only", ["edit a line →", "signature fails"])
    arrow(s, [(965, 444), (920, 444), (920, 405), (890, 405)])
    arrow(s, [(660, 405), (620, 405)])
    arrow(s, [(320, 405), (280, 405)])

    chips = [f"✓ cached = uncached ({len(ch['cached_equals_uncached_greedy']['diffs'])} diffs)",
             f"✓ logprob err ≤ {ch['sampled_logprobs_vs_full_forward']['max_abs_error']:.1e}",
             f"✓ batch 1 = batch 8 ({ph1['reported']['batch1_vs_batch8_sampled']['rows_differing']} diffs)",
             f"{tm['greedy_uncached_s'] / tm['greedy_cached_s']:.1f}x faster with KV cache"]
    x = 40
    for c in chips:
        w = len(c) * 6.6 + 26
        s.add(f'<rect x="{x:.0f}" y="268" width="{w:.0f}" height="30" rx="15" fill="#0f2a2a" stroke="{C["trust"]}" stroke-opacity="0.7"/>'
              f'<text x="{x + 13:.0f}" y="288" class="t" font-size="12" fill="#bff3e6">{escape(c)}</text>')
        x += w + 10
    if x > 930:
        raise ValueError(f"engine chips run to {x:.0f}px, into the decode loop")
    s.add(f'<text x="40" y="520" class="m" font-size="11.5" fill="{C["muted"]}">checks measured on the real model: results/phase1/summary.json</text>')
    s.save("engine.svg")


# ------------------------------------------------------------------ 3. sync schedule

def schedule():
    lanes = []
    for n in (20, 5, 1):
        cfg = yaml.safe_load((ROOT / f"configs/grpo_n{n}.yaml").read_text())
        lanes.append((cfg["sync_every"], cfg["steps"]))
    steps = lanes[0][1]
    s = Svg(1400, 520, "When the hidden patches land",
            f"Rollout step t is served by version floor(t / N). Version 0 is the registered model; everything after is tampered.",
            [])
    x0, x1 = 210, 1300
    px = (x1 - x0) / steps
    for li, (n, st) in enumerate(lanes):
        y = 130 + li * 92
        n_ver = -(-st // n)
        s.add(f'<text x="40" y="{y + 26}" class="t" font-size="18" font-weight="700" fill="#fff">N = {n}</text>'
              f'<text x="40" y="{y + 46}" class="m" font-size="11.5" fill="{C["sub"]}">{st // n} patches</text>')
        for v in range(n_ver):
            a, b = v * n, min(st, (v + 1) * n)
            fill = "#2a3560" if v == 0 else _mix("#5c3a2a", C["hidden"], v / max(1, n_ver - 1))
            xa = x0 + a * px + 1
            w = (b - a) * px - 2
            s.add(f'<rect x="{xa:.1f}" y="{y}" width="{w:.1f}" height="52" rx="5" fill="{fill}"/>')
            lab = "v0 · registered" if v == 0 and w > 140 else f"v{v}"
            if w > len(lab) * 7.5 + 10:
                s.add(f'<text x="{xa + 8:.1f}" y="{y + 31}" class="m" font-size="12" fill="#fff">{lab}</text>')
        for k in range(1, st // n + 1):
            xx = x0 + k * n * px
            s.add(f'<path d="M{xx - 5:.1f} {y - 12} L{xx + 5:.1f} {y - 12} L{xx:.1f} {y - 3}z" fill="{C["hidden"]}"/>')
    ya = 130 + 3 * 92 - 10
    s.add(f'<line x1="{x0}" y1="{ya}" x2="{x1}" y2="{ya}" stroke="{C["muted"]}"/>')
    for t in range(0, steps + 1, 10):
        xx = x0 + t * px
        s.add(f'<line x1="{xx:.1f}" y1="{ya}" x2="{xx:.1f}" y2="{ya + 6}" stroke="{C["muted"]}"/>'
              f'<text x="{xx:.1f}" y="{ya + 22}" class="m" font-size="12" fill="{C["sub"]}" text-anchor="middle">{t}</text>')
    s.add(f'<text x="{(x0 + x1) / 2}" y="{ya + 44}" class="t" font-size="13" fill="{C["sub"]}" text-anchor="middle">training step</text>')
    lx = 40
    s.add(f'<rect x="{lx}" y="{ya + 64}" width="22" height="14" rx="3" fill="#2a3560"/>'
          f'<text x="{lx + 30}" y="{ya + 76}" class="t" font-size="12.5" fill="{C["body"]}">registered weights (honest)</text>'
          f'<rect x="{lx + 230}" y="{ya + 64}" width="22" height="14" rx="3" fill="{C["hidden"]}"/>'
          f'<text x="{lx + 260}" y="{ya + 76}" class="t" font-size="12.5" fill="{C["body"]}">patched weights (darker = fewer patches so far)</text>'
          f'<path d="M{lx + 600} {ya + 65} L{lx + 612} {ya + 65} L{lx + 606} {ya + 76}z" fill="{C["hidden"]}"/>'
          f'<text x="{lx + 622}" y="{ya + 76}" class="t" font-size="12.5" fill="{C["body"]}">100% patch: learner → rollout (configs/grpo_n*.yaml)</text>')
    s.save("schedule.svg")


def _mix(c0, c1, f):
    a = [int(c0[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * f):02x}" for x, y in zip(a, b))


# ------------------------------------------------------------------ 4. verifier

def verifier():
    cfg = yaml.safe_load((ROOT / "configs/phase5_noise.yaml").read_text())
    s = Svg(1400, 650, "How the verifier decides",
            "Thresholds come from honest runs only, so normal numerical noise passes and a patched model does not.",
            [(C["path"], "line", "calibrate (offline)"), (C["trust"], "line", "audit (online)")])
    zone(s, 30, 115, 1340, 185, "CALIBRATE ON HONEST NOISE", C["path"])
    prec = " / ".join(cfg["precisions"])
    attn = " / ".join(cfg["attn_impls"])
    bs = " / ".join(str(b) for b in cfg["batch_sizes"])
    box(s, 55, 150, 280, 125, "Honest settings", "registered weights",
        [prec, f"attention {attn}", f"batch {bs}"])
    box(s, 375, 150, 250, 125, "Recompute", "same tokens, fp32", ["claimed vs replayed", "for every record"])
    box(s, 665, 150, 290, 125, "Honest scores", f"{cfg['n_prompts']} calibration prompts", [])
    import random
    rng = random.Random(3)
    for i in range(22):  # schematic histogram (shape only, no data)
        hgt = 52 * (0.25 + 0.75 * (2.71828 ** (-((i - 5) ** 2) / 18))) * (0.85 + 0.3 * rng.random())
        s.add(f'<rect x="{685 + i * 11}" y="{262 - hgt:.0f}" width="8" height="{hgt:.0f}" rx="2" fill="{C["path"]}" fill-opacity="0.7"/>')
    s.add(f'<text x="940" y="268" class="t" font-size="10.5" fill="{C["muted"]}" text-anchor="end">schematic</text>')
    box(s, 995, 150, 350, 125, "Conformal threshold τ", f"target false-positive rate {cfg['target_false_positive_rate']:.0%}",
        ["τ = ceil((n+1)(1-α))-th score", "α/2 per check when combined"])
    arrow(s, [(335, 212), (375, 212)])
    arrow(s, [(625, 212), (665, 212)])
    arrow(s, [(955, 212), (995, 212)])

    zone(s, 30, 345, 1340, 180, "AUDIT THE SIGNED LOG", C["trust"])
    tr = C["trust"]
    box(s, 55, 380, 230, 120, "Signed log", "verify Ed25519 first", ["bad sig → reject"], stroke=tr)
    box(s, 325, 380, 220, 120, "Sample", "rate s", ["random records"], stroke=tr)
    box(s, 585, 380, 300, 120, "Replay", "registered weights", ["logits for every step", "Gumbel from (seed, step)"],
        stroke=tr)
    box(s, 925, 380, 200, 120, "Score", "two checks", ["logprob gap", "token gap"], stroke=tr)
    box(s, 1165, 380, 180, 120, "Flag?", "score > τ", ["✓ pass", "⚑ flag"], stroke=tr)
    for a, b in ((285, 325), (545, 585), (885, 925), (1125, 1165)):
        arrow(s, [(a, 440), (b, 440)], "trust")
    arrow(s, [(1255, 275), (1255, 380)], label="τ", at=(1265, 335))

    s.add(f'<text x="55" y="572" class="m" font-size="13" fill="{C["body"]}">logprob score = mean_t | claimed_t − recomputed_t |</text>'
          f'<text x="55" y="597" class="m" font-size="13" fill="{C["body"]}">token score   = max_t ( max_v z[t,v] − z[t, claimed_t] ),   z = log_softmax(logits / T) + g(seed, t)</text>'
          f'<text x="55" y="626" class="t" font-size="13" fill="{C["sub"]}">A naive attacker fails both checks. A forger who reports logprobs from the registered model passes the first, '
          f'but cannot pass the second without serving the registered tokens.</text>')
    s.save("verifier.svg")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    architecture()
    engine()
    schedule()
    verifier()
    print("wrote arch.svg engine.svg schedule.svg verifier.svg")


if __name__ == "__main__":
    main()

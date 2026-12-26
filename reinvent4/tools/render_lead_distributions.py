#!/usr/bin/env python3
"""Render the lead validation grid's distribution page from the figure JSON.

    python reinvent4/tools/render_lead_distributions.py \
        --figures /mnt/weka/$USER/results/lead-dist/figures.json \
        --jobs '<jobid> <jobid>' --render-job <jobid> \
        --out reports/2026-12-08-yerevann-port/14-lead-distributions.html

Every number and every bar on the page comes from the JSON `lead_distributions.py`
wrote; this file computes no statistics of its own and chooses no thresholds. That split
is deliberate. `report.html`'s figures were hand-transcribed once, from an analysis
covering 12 of 36 shards, and nothing on the page recorded which jobs it had read -- so
the page stayed confidently wrong. Here the provenance block is rendered from the same
file as the bars, and a copy is written beside the page.

The SVG is emitted server-side rather than drawn by a chart library in the browser: the
page then has no network dependency, renders the same in five years, and can be read from
a terminal checkout. Colours are CSS variables with a dark-mode block, matching
`report.html`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import os

W, H = 520, 190          # histogram viewBox
PAD_L, PAD_R, PAD_T, PAD_B = 44, 10, 16, 28

CSS = """
:root{
  --bg:#fbfbfc; --panel:#ffffff; --ink:#16181d; --muted:#565e6b; --faint:#8a929e;
  --line:#e3e6ea; --line-soft:#eff1f4; --grid:#e9ecf0;
  --ok:#17794c; --bad:#b42318; --warn:#9a6700; --accent:#1b4fa0;
  --s1:#1b4fa0; --s2:#b06a00; --s3:#107569; --s4:#9d3fb5;
  --bar:#7d93b8; --barsoft:#c3cede; --passband:#17794c;
  --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  --serif:ui-serif,Georgia,"Iowan Old Style","Times New Roman",serif;
}
@media (prefers-color-scheme: dark){
  :root:not([data-theme="light"]){
    --bg:#0f1216; --panel:#171b21; --ink:#e9ecf1; --muted:#a0a9b6; --faint:#737c89;
    --line:#272d37; --line-soft:#1e232b; --grid:#232933;
    --ok:#4ade80; --bad:#f87171; --warn:#fbbf4a; --accent:#8ab0f0;
    --s1:#8ab0f0; --s2:#e3a857; --s3:#5ec8b8; --s4:#c48ae0;
    --bar:#5d7a9e; --barsoft:#2c3542; --passband:#4ade80;
  }
}
:root[data-theme="dark"]{
  --bg:#0f1216; --panel:#171b21; --ink:#e9ecf1; --muted:#a0a9b6; --faint:#737c89;
  --line:#272d37; --line-soft:#1e232b; --grid:#232933;
  --ok:#4ade80; --bad:#f87171; --warn:#fbbf4a; --accent:#8ab0f0;
  --s1:#8ab0f0; --s2:#e3a857; --s3:#5ec8b8; --s4:#c48ae0;
  --bar:#5d7a9e; --barsoft:#2c3542; --passband:#4ade80;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
  font:16px/1.65 var(--serif);-webkit-font-smoothing:antialiased}
.wrap{max-width:900px;margin:0 auto;padding:44px 16px 96px}
.sans{font-family:ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
header.doc{border-bottom:2px solid var(--ink);padding-bottom:18px;margin-bottom:10px}
h1{font-size:27px;line-height:1.25;margin:0 0 10px;letter-spacing:-.01em}
h2{font-size:19px;margin:44px 0 6px;letter-spacing:-.005em}
h3{font-size:15px;margin:26px 0 4px;font-family:ui-sans-serif,system-ui,sans-serif}
p{margin:10px 0}
.byline{font-family:ui-sans-serif,system-ui,sans-serif;font-size:13px;color:var(--muted);margin:0}
.docmeta{font-family:var(--mono);font-size:11.5px;color:var(--faint);
  margin:14px 0 0;display:flex;flex-wrap:wrap;gap:4px 18px}
.lede{font-size:17px;color:var(--muted)}
.band{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;
  margin:22px 0 6px}
.stat{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px 14px}
.stat .n{font-family:ui-sans-serif,system-ui,sans-serif;font-size:23px;font-weight:650;
  letter-spacing:-.02em;display:block;line-height:1.15}
.stat .k{font-family:ui-sans-serif,system-ui,sans-serif;font-size:11.5px;color:var(--muted);
  text-transform:uppercase;letter-spacing:.04em;display:block;margin-top:4px}
.stat.bad .n{color:var(--bad)} .stat.ok .n{color:var(--ok)}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:16px;margin:16px 0}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px 14px 10px}
.card h4{font-family:ui-sans-serif,system-ui,sans-serif;font-size:14px;margin:0 0 2px;
  display:flex;justify-content:space-between;align-items:baseline;gap:10px}
.card .sub{font-family:var(--mono);font-size:11px;color:var(--faint);margin:0 0 6px}
.card .verdict{font-family:ui-sans-serif,system-ui,sans-serif;font-size:11.5px;font-weight:600}
.verdict.bad{color:var(--bad)} .verdict.ok{color:var(--ok)} .verdict.warn{color:var(--warn)}
svg{display:block;width:100%;height:auto}
table{border-collapse:collapse;width:100%;font-family:ui-sans-serif,system-ui,sans-serif;
  font-size:13px;margin:14px 0}
th,td{border-bottom:1px solid var(--line);padding:7px 8px;text-align:right}
th:first-child,td:first-child{text-align:left}
th{font-size:11.5px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);
  border-bottom:1px solid var(--ink)}
td.mono,th.mono{font-family:var(--mono);font-size:12px}
tr:hover td{background:var(--line-soft)}
.note{border-left:3px solid var(--accent);background:var(--panel);padding:10px 14px;
  margin:18px 0;font-size:14.5px}
.note.bad{border-left-color:var(--bad)}
.note b{font-weight:650}
.legend{font-family:ui-sans-serif,system-ui,sans-serif;font-size:12px;color:var(--muted);
  display:flex;flex-wrap:wrap;gap:12px;margin:8px 0 0}
.legend i{display:inline-block;width:11px;height:3px;border-radius:2px;margin-right:5px;
  vertical-align:middle}
footer{margin-top:54px;border-top:1px solid var(--line);padding-top:14px;
  font-family:var(--mono);font-size:11.5px;color:var(--faint)}
code{font-family:var(--mono);font-size:12.5px;background:var(--line-soft);padding:1px 4px;
  border-radius:3px}
"""

SERIES_VARS = ("--s1", "--s2", "--s3", "--s4")


def esc(s) -> str:
    return html.escape(str(s))


def fmt(x, nd=3):
    if x is None:
        return "--"
    try:
        f = float(x)
    except (TypeError, ValueError):
        return esc(x)
    if f != f:                       # NaN
        return "--"
    return f"{f:,.{nd}f}"


def thousands(n) -> str:
    return f"{int(n):,}"


def _join(parts) -> str:
    parts = list(parts)
    if len(parts) < 2:
        return "".join(parts)
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def histogram_svg(hist, *, lo, hi, pass_lo, pass_hi, xlabel, floor_band=None):
    """Bars with the H window shaded. `floor_band` shades a RANGE of thresholds."""
    counts = hist["counts"]
    edges = hist["edges"]
    n = len(counts)
    top = max(counts) or 1
    iw, ih = W - PAD_L - PAD_R, H - PAD_T - PAD_B

    def sx(v):
        return PAD_L + (v - lo) / (hi - lo) * iw

    def sy(c):
        return PAD_T + ih - (c / top) * ih

    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(xlabel)} distribution">']
    # shaded pass window
    if floor_band is not None:
        a, b = floor_band
        out.append(f'<rect x="{sx(a):.1f}" y="{PAD_T}" width="{max(sx(b) - sx(a), 1):.1f}" '
                   f'height="{ih}" fill="var(--warn)" opacity=".13"/>')
        out.append(f'<line x1="{sx(b):.1f}" y1="{PAD_T}" x2="{sx(b):.1f}" y2="{PAD_T + ih}" '
                   f'stroke="var(--passband)" stroke-width="1.5" stroke-dasharray="4 3"/>')
    else:
        a = max(pass_lo, lo)
        b = min(pass_hi, hi)
        if b > a:
            out.append(f'<rect x="{sx(a):.1f}" y="{PAD_T}" width="{sx(b) - sx(a):.1f}" '
                       f'height="{ih}" fill="var(--passband)" opacity=".10"/>')
            edge = a if a > lo else b
            out.append(f'<line x1="{sx(edge):.1f}" y1="{PAD_T}" x2="{sx(edge):.1f}" '
                       f'y2="{PAD_T + ih}" stroke="var(--passband)" stroke-width="1.5" '
                       f'stroke-dasharray="4 3"/>')
    # bars
    bw = iw / n
    for i, c in enumerate(counts):
        if c <= 0:
            continue
        x = sx(edges[i])
        y = sy(c)
        out.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{max(bw - 0.6, 0.6):.2f}" '
                   f'height="{PAD_T + ih - y:.2f}" fill="var(--bar)"/>')
    # axes
    out.append(f'<line x1="{PAD_L}" y1="{PAD_T + ih}" x2="{PAD_L + iw}" y2="{PAD_T + ih}" '
               f'stroke="var(--line)" stroke-width="1"/>')
    for frac in (0, 0.25, 0.5, 0.75, 1.0):
        v = lo + frac * (hi - lo)
        out.append(f'<text x="{sx(v):.1f}" y="{H - 10}" font-size="10" fill="var(--faint)" '
                   f'text-anchor="middle" font-family="ui-monospace,monospace">{fmt(v, 2)}</text>')
    out.append(f'<text x="{PAD_L - 6}" y="{PAD_T + 8}" font-size="10" fill="var(--faint)" '
               f'text-anchor="end" font-family="ui-monospace,monospace">{thousands(top)}</text>')
    out.append(f'<text x="{PAD_L - 6}" y="{PAD_T + ih}" font-size="10" fill="var(--faint)" '
               f'text-anchor="end" font-family="ui-monospace,monospace">0</text>')
    out.append('</svg>')
    return "".join(out)


def line_svg(series, labels, *, ylab, xlab, height=170):
    """One polyline per key in `series` (lists of y values, None allowed)."""
    w, h = 520, height
    pl, pr, pt, pb = 46, 58, 14, 26
    iw, ih = w - pl - pr, h - pt - pb
    vals = [v for s in series.values() for v in s if v is not None]
    if not vals:
        return ""
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-9:
        lo, hi = lo - 0.001, hi + 0.001
    pad = (hi - lo) * 0.12
    lo, hi = lo - pad, hi + pad
    n = max(len(s) for s in series.values())

    def sx(i):
        return pl + (i / max(n - 1, 1)) * iw

    def sy(v):
        return pt + ih - (v - lo) / (hi - lo) * ih

    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(ylab)} over the budget">']
    for frac in (0, 0.5, 1.0):
        y = pt + ih * frac
        out.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pl + iw}" y2="{y:.1f}" '
                   f'stroke="var(--grid)" stroke-width="1"/>')
        out.append(f'<text x="{pl - 6}" y="{y + 3:.1f}" font-size="10" fill="var(--faint)" '
                   f'text-anchor="end" font-family="ui-monospace,monospace">'
                   f'{fmt(hi - frac * (hi - lo), 3)}</text>')
    for k, var in zip(series, SERIES_VARS):
        pts = [(sx(i), sy(v)) for i, v in enumerate(series[k]) if v is not None]
        if len(pts) < 2:
            continue
        d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        out.append(f'<polyline points="{d}" fill="none" stroke="var({var})" stroke-width="1.8" '
                   f'stroke-linejoin="round"/>')
        out.append(f'<text x="{pts[-1][0] + 5:.1f}" y="{pts[-1][1] + 3:.1f}" font-size="10" '
                   f'fill="var({var})" font-family="ui-sans-serif,system-ui,sans-serif">'
                   f'{esc(labels.get(k, k))}</text>')
    out.append(f'<text x="{pl + iw / 2:.0f}" y="{h - 6}" font-size="10" fill="var(--faint)" '
               f'text-anchor="middle" font-family="ui-sans-serif,system-ui,sans-serif">'
               f'{esc(xlab)}</text>')
    out.append('</svg>')
    return "".join(out)


def cascade_svg(steps, total, names):
    w = 520
    rowh, gap = 30, 8
    h = len(steps) * (rowh + gap) + 24
    pl, pr = 150, 10
    iw = w - pl - pr
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="constraint cascade">']
    out.append(f'<rect x="{pl}" y="4" width="{iw}" height="{rowh}" fill="var(--barsoft)" rx="3"/>')
    out.append(f'<text x="{pl - 8}" y="{4 + rowh * 0.65:.0f}" font-size="11.5" '
               f'text-anchor="end" fill="var(--ink)" '
               f'font-family="ui-sans-serif,system-ui,sans-serif">all molecules</text>')
    out.append(f'<text x="{pl + 8}" y="{4 + rowh * 0.65:.0f}" font-size="11.5" fill="var(--ink)" '
               f'font-family="ui-monospace,monospace">{thousands(total)}</text>')
    for i, step in enumerate(steps):
        y = 4 + (i + 1) * (rowh + gap)
        frac = step["n"] / total if total else 0
        bw = max(iw * frac, 2) if step["n"] else 2
        colour = "var(--bar)" if step["n"] else "var(--bad)"
        out.append(f'<rect x="{pl}" y="{y}" width="{iw}" height="{rowh}" fill="var(--line-soft)" rx="3"/>')
        out.append(f'<rect x="{pl}" y="{y}" width="{bw:.1f}" height="{rowh}" fill="{colour}" rx="3"/>')
        out.append(f'<text x="{pl - 8}" y="{y + rowh * 0.65:.0f}" font-size="11.5" '
                   f'text-anchor="end" fill="var(--ink)" '
                   f'font-family="ui-sans-serif,system-ui,sans-serif">+ {esc(names[step["after"]])}</text>')
        pct = 100 * frac
        label = f'{thousands(step["n"])}  ({pct:.4f}%)' if step["n"] else f'0  of {thousands(total)}'
        tx = pl + bw + 8
        anchor = "start"
        fill = "var(--muted)"
        if tx > w - 120:
            tx, anchor, fill = pl + bw - 8, "end", "var(--panel)"
        out.append(f'<text x="{tx:.0f}" y="{y + rowh * 0.65:.0f}" font-size="11" '
                   f'text-anchor="{anchor}" fill="{fill}" '
                   f'font-family="ui-monospace,monospace">{label}</text>')
    out.append('</svg>')
    return "".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--figures", required=True)
    ap.add_argument("--jobs", default="")
    ap.add_argument("--render-job", default="")
    ap.add_argument("--machine", default="yerevann-cluster")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.figures, encoding="utf-8") as fh:
        D = json.load(fh)

    P = D["provenance"]
    M = D["measures"]
    seeds = D["seeds"]
    tasks = sorted(seeds)
    total = P["n_molecules"]
    sim = M["similarity_score"]
    sim_floor = D["constraints"][tasks[0]]["similarity_score"][0]
    floors = sorted({D["constraints"][t]["docking_score"][0] for t in tasks})
    n06 = sim["n_pass"]

    pretty = {"qed_score": "QED in [0.60, 1.00]", "sa_score": "SA in [1.00, 4.00]",
              "docking_score": "docking over the target floor",
              "similarity_score": f"similarity over {fmt(sim_floor, 2)}"}

    today = dt.date.today().isoformat()
    jobs = esc(args.jobs) or "--"

    S = []
    A = S.append
    A("<!doctype html>")
    A('<html lang="en"><head><meta charset="utf-8">')
    A('<meta name="viewport" content="width=device-width, initial-scale=1">')
    A("<title>Lead Validation Distributions</title>")
    A(f"<style>{CSS}</style></head><body><div class='wrap'>")

    # ---- header -------------------------------------------------------------------
    A("<header class='doc'>")
    A("<h1>Where the molecules actually are</h1>")
    A("<p class='byline'>The four scored properties across every molecule the REINVENT4 "
      "RNN generated on the lead <b>validation</b> grid</p>")
    A("<p class='docmeta'>")
    A(f"<span>machine: {esc(args.machine)}</span><span>sweep jobs: {jobs}</span>")
    A(f"<span>figures: job {esc(args.render_job) or '--'}</span><span>{today}</span>")
    A(f"<span>budget: {P['budget']} calls/run</span>")
    A("</p></header>")

    A(f"<p class='lede'>{thousands(P['n_runs'])} runs &middot; {P['n_arms']} grid "
      f"combinations &middot; {P['n_tasks']} validation tasks &middot; "
      f"{thousands(total)} molecules. The leaderboard metric on this grid is a measured "
      f"null, and these are the distributions behind it.</p>")

    # ---- the band -----------------------------------------------------------------
    A("<div class='band'>")
    A(f"<div class='stat'><span class='n'>{thousands(total)}</span>"
      "<span class='k'>molecules scored</span></div>")
    A(f"<div class='stat bad'><span class='n'>{thousands(D['n_all_pass'])}</span>"
      "<span class='k'>satisfy all of H</span></div>")
    A(f"<div class='stat bad'><span class='n'>{thousands(n06)}</span>"
      f"<span class='k'>similarity &ge; {fmt(sim_floor, 2)}</span></div>")
    A(f"<div class='stat'><span class='n'>{fmt(sim['stats']['median'], 3)}</span>"
      "<span class='k'>median similarity</span></div>")
    A(f"<div class='stat'><span class='n'>{fmt(sim['stats']['max'], 3)}</span>"
      "<span class='k'>best single molecule</span></div>")
    A("</div>")

    A("<div class='note bad'><b>Read the similarity panel first.</b> Three of the four "
      "properties are comfortably satisfiable and one is not. The agent clears QED, SA "
      "and the docking floor often enough to be interesting; it reaches the similarity "
      f"floor of {fmt(sim_floor, 2)} {'once' if n06 == 1 else str(n06) + ' times'} in "
      f"{thousands(total)} molecules. Everything else on this page is detail on that "
      "one sentence.</div>")

    # ---- distributions -------------------------------------------------------------
    A("<h2>1. The four distributions</h2>")
    A("<p>Each panel is every molecule from every run, pooled. The shaded band is the "
      "window H requires; the dashed line is the edge a molecule has to cross. The "
      "docking panel shades a <i>range</i>, because the floor is per target "
      f"({_join(fmt(f, 2) for f in floors)}).</p>")
    A("<div class='grid2'>")
    for name in ("similarity_score", "docking_score", "qed_score", "sa_score"):
        m = M[name]
        lo, hi = m["range"]
        cons = D["constraints"][tasks[0]][name]
        pct = 100 * m["pass_fraction"]
        verdict = "bad" if pct < 1 else ("warn" if pct < 20 else "ok")
        band = (floors[0], floors[-1]) if name == "docking_score" and len(floors) > 1 else None
        A("<div class='card'>")
        A(f"<h4><span>{esc(m['label'])}</span>"
          f"<span class='verdict {verdict}'>{fmt(pct, 3)}% pass</span></h4>")
        A(f"<p class='sub'>{esc(m['history_column'])} &middot; median "
          f"{fmt(m['stats']['median'])} &middot; p95 {fmt(m['stats']['p95'])} &middot; "
          f"max {fmt(m['stats']['max'])}</p>")
        A(histogram_svg(m["hist"], lo=lo, hi=hi, pass_lo=cons[0], pass_hi=cons[1],
                        xlabel=m["label"], floor_band=band))
        A(f"<p class='sub'>{thousands(m['n_pass'])} of {thousands(total)} molecules inside "
          f"the window &mdash; {esc(pretty[name])}</p>")
        A("</div>")
    A("</div>")

    A("<div class='note'><b>Why the similarity panel is the whole story.</b> Its "
      f"distribution is centred at {fmt(sim['stats']['median'])} and its 99th percentile "
      f"is {fmt(sim['stats']['p99'])}. The floor is {fmt(sim_floor, 2)}. That is not a "
      "distribution with a thin tail over the line; it is a distribution whose entire "
      "mass sits in a different place from the requirement.</div>")

    # ---- cascade --------------------------------------------------------------------
    A("<h2>2. The cascade</h2>")
    A("<p>Marginal pass rates invite multiplication, and multiplying them is wrong: the "
      "constraints are correlated, and the question is whether <i>one</i> molecule can "
      "satisfy them together. So each bar below is conditional on the bars above it.</p>")
    A(cascade_svg(D["cascade"], total, pretty))
    A("<table><thead><tr><th>Constraint</th><th>Passing on its own</th><th>Share</th>"
      "<th>Still passing in the cascade</th></tr></thead><tbody>")
    for step in D["cascade"]:
        name = step["after"]
        marg = D["marginal"][name]
        A(f"<tr><td>{esc(pretty[name])}</td><td class='mono'>{thousands(marg)}</td>"
          f"<td class='mono'>{fmt(100 * marg / total, 3)}%</td>"
          f"<td class='mono'>{thousands(step['n'])}</td></tr>")
    A("</tbody></table>")

    qed_sa_dock = D["cascade"][2]["n"]
    A(f"<div class='note'><b>The one number to take from this table.</b> "
      f"{thousands(qed_sa_dock)} molecules are drug-like <i>and</i> synthesisable "
      f"<i>and</i> dock above their target's floor. Of those, "
      f"{thousands(D['n_all_pass'])} also look like the seed. The generator is not "
      "failing to make good molecules; it is failing to make good molecules "
      "<i>that resemble the lead</i>.</div>")

    # ---- per task -------------------------------------------------------------------
    A("<h2>3. Task by task</h2>")
    A("<p>A lead task is a (target, seed-molecule) pair, so the six panels below are six "
      "different starting molecules, not three targets. If any pair were within reach, "
      "it would show here as a shifted similarity distribution rather than in the "
      "pooled picture.</p>")
    A("<div class='grid2'>")
    for t in tasks:
        st = sim["stats_by_task"][t]
        A("<div class='card'>")
        A(f"<h4><span>{esc(t)}</span><span class='verdict bad'>max {fmt(st['max'])}</span></h4>")
        A(f"<p class='sub'>{thousands(st['n'])} molecules &middot; median "
          f"{fmt(st['median'])} &middot; needs {fmt(sim_floor, 2)}</p>")
        A(histogram_svg(sim["hist_by_task"][t], lo=0.0, hi=1.0,
                        pass_lo=sim_floor, pass_hi=1.0, xlabel=f"similarity, {t}"))
        A("</div>")
    A("</div>")

    # ---- the seeds ------------------------------------------------------------------
    A("<h2>4. The molecules it was asked to stay near</h2>")
    A("<p>The seed's own properties matter twice over: they are what the generated "
      "molecules must resemble, and when a run falls back it is the seed's docking score "
      "that gets reported as the result. The ticks below are the seed judged against the "
      "same H the generated molecules face.</p>")
    A("<table><thead><tr><th>Task</th><th>Seed docking</th><th>Target floor</th>"
      "<th>Shortfall</th><th>Seed QED</th><th>Seed SA</th><th>Seed satisfies H?</th>"
      "<th>Best similarity reached</th></tr></thead><tbody>")
    n_seed_dock_fail = 0
    n_seed_qed_fail = 0
    worst_gap = 0.0
    for t in tasks:
        sd = seeds[t]
        floor = D["constraints"][t]["docking_score"][0]
        gap = floor - sd["docking_score"]
        n_seed_dock_fail += int(not sd["passes_docking"])
        n_seed_qed_fail += int(not sd["passes_qed"])
        worst_gap = max(worst_gap, gap)
        marks = []
        for key, lab in (("passes_docking", "dock"), ("passes_qed", "QED"), ("passes_sa", "SA")):
            marks.append(f"{lab} {'&#10003;' if sd[key] else '&#10007;'}")
        A(f"<tr><td class='mono'>{esc(t)}</td><td class='mono'>{fmt(sd['docking_score'], 2)}</td>"
          f"<td class='mono'>{fmt(floor, 2)}</td>"
          f"<td class='mono'>{('+' + fmt(gap, 2)) if gap > 0 else '--'}</td>"
          f"<td class='mono'>{fmt(sd['qed'], 3)}</td><td class='mono'>{fmt(sd['sa'], 2)}</td>"
          f"<td class='mono'>{' &middot; '.join(marks)}</td>"
          f"<td class='mono'>{fmt(sim['stats_by_task'][t]['max'])}</td></tr>")
    A("</tbody></table>")

    if n_seed_dock_fail == len(tasks):
        A(f"<div class='note'><b>No seed clears its own target's docking floor</b> "
          f"&mdash; all {len(tasks)} of them, by between "
          f"{fmt(min(D['constraints'][t]['docking_score'][0] - seeds[t]['docking_score'] for t in tasks), 2)} "
          f"and {fmt(worst_gap, 2)}. "
          f"{n_seed_qed_fail} of {len(tasks)} also fall below the QED window. That is the "
          "task as designed, not a defect: lead optimisation asks for a molecule that "
          "<i>improves</i> on the seed while still resembling it. It has two consequences "
          "worth stating plainly. First, the agent must gain ground on docking and on QED "
          "at the same time as staying within Tanimoto "
          f"{fmt(sim_floor, 2)} of a molecule that fails both &mdash; the constraints pull "
          "against each other by construction. Second, the fallback score the leaderboard "
          "reports is the docking score of a molecule that does <i>not</i> satisfy H, so it "
          "is a reference point rather than an achievement.</div>")

    # ---- trends ---------------------------------------------------------------------
    A("<h2>5. Does anything move during a run?</h2>")
    A(f"<p>Each run is {P['budget']} oracle calls, binned into {P['trend_bins']} slices of "
      f"{P['budget'] // P['trend_bins']}. One line per <code>batch_size</code>, which at "
      "this budget is the gradient-step count: batch 8 takes about 125 steps, batch 64 "
      "about 16. It is the only axis in the grid that moves anything.</p>")
    labels = {b: f"batch {b}" for b in D["batches"]}
    labels["all"] = "all"
    for name in ("similarity_score", "docking_score", "qed_score", "sa_score"):
        series = {b: D["trends"][name][b] for b in D["batches"] if b in D["trends"][name]}
        if not series:
            continue
        A("<h3>" + esc(M[name]["label"]) + "</h3>")
        A(line_svg(series, labels, ylab=M[name]["label"],
                   xlab=f"oracle calls (binned, 1-{P['budget']})"))
    A("<div class='legend'>")
    for b, var in zip(D["batches"], SERIES_VARS):
        A(f"<span><i style='background:var({var})'></i>batch {esc(b)}</span>")
    A("</div>")

    # ---- how to read ----------------------------------------------------------------
    A("<h2>6. What this page does and does not show</h2>")
    A("<ul>")
    A("<li><b>The lead molecule is excluded.</b> An inception-seeded run holds the seed "
      "in replay memory and resamples it, scoring 1.0 by construction. Counted, it puts "
      f"a spike at the right edge of every similarity panel &mdash; and only in the runs "
      f"that have inception, which would read as an effect of seeding. "
      f"{thousands(P['n_lead_rows_excluded'])} such rows were removed.</li>")
    A("<li><b>These are validation tasks only.</b> The nine held-out (target, molecule) "
      "pairs are not plotted here and were not looked at when choosing a configuration.</li>")
    A("<li><b>Pooled across the grid.</b> Panels 1-4 pool all "
      f"{P['n_arms']} combinations; the arms differ by far less than the distance to any "
      "threshold, which is itself the finding. Panel 5 is the one split by configuration.</li>")
    A("<li><b>Distributions are not a leaderboard number.</b> The reported lead score "
      "follows the paper's fallback rule and is computed by "
      "<code>analyze_lead_screen.score_run</code>, not from these histograms.</li>")
    A("</ul>")

    A("<footer>")
    A(f"figure data: {esc(os.path.basename(args.figures))} &middot; "
      f"roots: {esc(', '.join(P['roots']))}<br>")
    A(f"{P['n_runs']} runs &middot; {P['n_short_runs']} short of budget &middot; "
      f"{P['n_arms']} arms &middot; {P['n_tasks']} tasks &middot; "
      f"{thousands(P['n_molecules'])} molecules &middot; "
      f"{P['n_lead_rows_excluded']} lead rows excluded &middot; "
      f"constraints from verify_phase0.constraints_for('{esc(P['task_name'])}')")
    A("</footer>")
    A("</div></body></html>")

    page = "\n".join(S)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(page)

    side = os.path.splitext(args.out)[0] + "-provenance.json"
    with open(side, "w", encoding="utf-8") as fh:
        json.dump({"provenance": P, "jobs": args.jobs, "render_job": args.render_job,
                   "rendered": today, "marginal": D["marginal"],
                   "n_all_pass": D["n_all_pass"], "cascade": D["cascade"]}, fh, indent=1)

    print(f"wrote {args.out} ({len(page):,} bytes)")
    print(f"wrote {side}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

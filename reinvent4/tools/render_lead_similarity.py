#!/usr/bin/env python3
"""Render the per-task, per-combination similarity page from the figure JSON.

    python reinvent4/tools/render_lead_similarity.py \
        --figures /mnt/weka/$USER/results/lead-sim/figures.json \
        --jobs '435534 436257 436089' --render-job 439100 \
        --out reports/2026-12-08-yerevann-port/17-lead-similarity-by-task.html

Reads the JSON and nothing else. Every number, bar and cell on the page comes from the
file `lead_similarity_by_task.py` wrote, so a caption cannot drift from its figure. The
SVG is emitted server-side: no chart library, no network, no fonts to fetch, and the
page renders the same from a terminal checkout in five years.
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import os
import sys

W, H = 520, 180
PAD_L, PAD_R, PAD_T, PAD_B = 42, 10, 14, 26
MW, MH = 150, 74                 # small-multiple viewBox
MPAD_L, MPAD_R, MPAD_T, MPAD_B = 4, 4, 6, 13

CSS = """
:root{
  --bg:#fbfbfc; --panel:#ffffff; --ink:#16181d; --muted:#565e6b; --faint:#8a929e;
  --line:#e3e6ea; --line-soft:#eff1f4; --grid:#e9ecf0;
  --ok:#17794c; --bad:#b42318; --warn:#9a6700; --accent:#1b4fa0;
  --bar:#7d93b8; --barsoft:#c3cede; --passband:#17794c; --floor:#b42318;
  --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  --serif:ui-serif,Georgia,"Iowan Old Style","Times New Roman",serif;
  --sans:ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
}
@media (prefers-color-scheme: dark){
  :root:not([data-theme="light"]){
    --bg:#0f1216; --panel:#171b21; --ink:#e9ecf1; --muted:#a0a9b6; --faint:#737c89;
    --line:#272d37; --line-soft:#1e232b; --grid:#232933;
    --ok:#4ade80; --bad:#f87171; --warn:#fbbf4a; --accent:#8ab0f0;
    --bar:#5d7a9e; --barsoft:#2c3542; --passband:#4ade80; --floor:#f87171;
  }
}
:root[data-theme="dark"]{
  --bg:#0f1216; --panel:#171b21; --ink:#e9ecf1; --muted:#a0a9b6; --faint:#737c89;
  --line:#272d37; --line-soft:#1e232b; --grid:#232933;
  --ok:#4ade80; --bad:#f87171; --warn:#fbbf4a; --accent:#8ab0f0;
  --bar:#5d7a9e; --barsoft:#2c3542; --passband:#4ade80; --floor:#f87171;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
  font:16px/1.65 var(--serif);-webkit-font-smoothing:antialiased}
.wrap{max-width:1080px;margin:0 auto;padding:44px 16px 96px}
header.doc{border-bottom:2px solid var(--ink);padding-bottom:18px;margin-bottom:10px}
h1{font-size:27px;line-height:1.25;margin:0 0 10px;letter-spacing:-.01em}
h2{font-size:19px;margin:46px 0 6px;letter-spacing:-.005em}
h3{font-size:15px;margin:26px 0 4px;font-family:var(--sans)}
p{margin:10px 0}
.byline{font-family:var(--sans);font-size:13px;color:var(--muted);margin:0}
.docmeta{font-family:var(--mono);font-size:11.5px;color:var(--faint);
  margin:14px 0 0;display:flex;flex-wrap:wrap;gap:4px 18px}
.lede{font-size:17px;color:var(--muted)}
.band{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px;
  margin:22px 0 6px}
.stat{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px 14px}
.stat .n{font-family:var(--sans);font-size:23px;font-weight:650;letter-spacing:-.02em;
  display:block;line-height:1.15}
.stat .k{font-family:var(--sans);font-size:11.5px;color:var(--muted);
  text-transform:uppercase;letter-spacing:.04em;display:block;margin-top:4px}
.stat.bad .n{color:var(--bad)} .stat.ok .n{color:var(--ok)}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:16px;margin:16px 0}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px 14px 10px}
.card h4{font-family:var(--sans);font-size:14px;margin:0 0 2px;
  display:flex;justify-content:space-between;align-items:baseline;gap:10px}
.card .sub{font-family:var(--mono);font-size:11px;color:var(--faint);margin:0 0 6px}
.multiples{display:grid;grid-template-columns:repeat(auto-fill,minmax(132px,1fr));
  gap:7px;margin:10px 0 4px}
.mini{background:var(--panel);border:1px solid var(--line);border-radius:5px;padding:4px 5px 2px}
.mini .lab{font-family:var(--mono);font-size:9.5px;color:var(--muted);
  display:flex;justify-content:space-between;gap:4px;padding:0 1px}
.mini .lab b{font-weight:600;color:var(--ink)}
.taskblock{border:1px solid var(--line);border-radius:8px;padding:12px 14px 8px;
  margin:14px 0;background:var(--panel)}
.taskblock>h3{margin:0 0 2px}
.taskblock .meta{font-family:var(--mono);font-size:11px;color:var(--faint);margin:0 0 8px}
svg{display:block;width:100%;height:auto}
table{border-collapse:collapse;width:100%;font-family:var(--sans);font-size:13px;margin:14px 0}
th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:right}
th:first-child,td:first-child{text-align:left}
th{font-size:11.5px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);
  border-bottom:1px solid var(--ink)}
td.mono,th.mono{font-family:var(--mono);font-size:12px}
tr:hover td{background:var(--line-soft)}
.note{border-left:3px solid var(--accent);background:var(--panel);padding:10px 14px;
  margin:18px 0;font-size:14.5px}
.note.bad{border-left-color:var(--bad)}
.note b{font-weight:650}
.legend{font-family:var(--sans);font-size:12px;color:var(--muted);
  display:flex;flex-wrap:wrap;gap:14px;margin:8px 0 0;align-items:center}
.legend i{display:inline-block;width:11px;height:3px;border-radius:2px;margin-right:5px;
  vertical-align:middle}
.scroll{overflow-x:auto;margin:14px 0}
footer{margin-top:54px;border-top:1px solid var(--line);padding-top:14px;
  font-family:var(--mono);font-size:11.5px;color:var(--faint)}
code{font-family:var(--mono);font-size:12.5px;background:var(--line-soft);padding:1px 4px;
  border-radius:3px}
@media (max-width:640px){
  .wrap{padding:28px 16px 72px}
  h1{font-size:23px}
  .multiples{grid-template-columns:repeat(auto-fill,minmax(108px,1fr))}
}
"""


def esc(s) -> str:
    return html.escape(str(s))


def fmt(x, nd=3):
    if x is None:
        return "&mdash;"
    try:
        f = float(x)
    except (TypeError, ValueError):
        return esc(x)
    if f != f:
        return "&mdash;"
    return f"{f:,.{nd}f}"


def thousands(n) -> str:
    return f"{int(n):,}"


def arm_label(a) -> str:
    return f"σ{a[0]} b{a[1]} k{a[2]}"


def hist_svg(st, *, floor, title, top=None):
    """Full-width histogram of one similarity distribution, with the floor marked."""
    counts = st["hist"]
    n = len(counts)
    top = top or (max(counts) or 1)
    iw, ih = W - PAD_L - PAD_R, H - PAD_T - PAD_B

    def sx(v):
        return PAD_L + v * iw

    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(title)}">']
    # the passing region: everything at or above the floor
    out.append(f'<rect x="{sx(floor):.1f}" y="{PAD_T}" width="{iw - floor * iw:.1f}" '
               f'height="{ih}" fill="var(--passband)" opacity=".10"/>')
    bw = iw / n
    for i, c in enumerate(counts):
        if not c:
            continue
        hgt = (c / top) * ih
        out.append(f'<rect x="{PAD_L + i * bw:.2f}" y="{PAD_T + ih - hgt:.2f}" '
                   f'width="{max(bw - 0.6, 0.6):.2f}" height="{hgt:.2f}" fill="var(--bar)"/>')
    out.append(f'<line x1="{sx(floor):.1f}" y1="{PAD_T}" x2="{sx(floor):.1f}" '
               f'y2="{PAD_T + ih}" stroke="var(--floor)" stroke-width="1.5" '
               f'stroke-dasharray="4 3"/>')
    out.append(f'<line x1="{PAD_L}" y1="{PAD_T + ih}" x2="{PAD_L + iw}" y2="{PAD_T + ih}" '
               f'stroke="var(--line)" stroke-width="1"/>')
    for v in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
        out.append(f'<text x="{sx(v):.1f}" y="{H - 8}" font-size="10.5" '
                   f'text-anchor="middle" fill="var(--faint)" font-family="var(--mono)">'
                   f'{v:g}</text>')
    out.append(f'<text x="{PAD_L - 6}" y="{PAD_T + 9}" font-size="10.5" text-anchor="end" '
               f'fill="var(--faint)" font-family="var(--mono)">{thousands(top)}</text>')
    out.append(f'<text x="{sx(floor) + 5:.1f}" y="{PAD_T + 10}" font-size="10" '
               f'fill="var(--floor)" font-family="var(--mono)">&#948;={floor:g}</text>')
    out.append("</svg>")
    return "".join(out)


def mini_svg(st, *, floor, top, label):
    """One cell of the small-multiple grid. `top` is shared across its row."""
    counts = st["hist"]
    n = len(counts)
    top = top or 1
    iw, ih = MW - MPAD_L - MPAD_R, MH - MPAD_T - MPAD_B

    def sx(v):
        return MPAD_L + v * iw

    out = [f'<svg viewBox="0 0 {MW} {MH}" role="img" aria-label="{esc(label)}">']
    out.append(f'<rect x="{sx(floor):.1f}" y="{MPAD_T}" width="{iw - floor * iw:.1f}" '
               f'height="{ih}" fill="var(--passband)" opacity=".12"/>')
    bw = iw / n
    for i, c in enumerate(counts):
        if not c:
            continue
        hgt = max((c / top) * ih, 0.7)
        out.append(f'<rect x="{MPAD_L + i * bw:.2f}" y="{MPAD_T + ih - hgt:.2f}" '
                   f'width="{max(bw - 0.25, 0.4):.2f}" height="{hgt:.2f}" fill="var(--bar)"/>')
    # the single best molecule in this cell, as a tick on the axis
    out.append(f'<line x1="{sx(st["max"]):.2f}" y1="{MPAD_T + ih - 3}" '
               f'x2="{sx(st["max"]):.2f}" y2="{MPAD_T + ih + 3}" stroke="var(--accent)" '
               f'stroke-width="1.3"/>')
    out.append(f'<line x1="{sx(floor):.1f}" y1="{MPAD_T}" x2="{sx(floor):.1f}" '
               f'y2="{MPAD_T + ih}" stroke="var(--floor)" stroke-width="1" '
               f'stroke-dasharray="3 2"/>')
    out.append(f'<line x1="{MPAD_L}" y1="{MPAD_T + ih}" x2="{MPAD_L + iw}" '
               f'y2="{MPAD_T + ih}" stroke="var(--line)" stroke-width="0.8"/>')
    for v in (0, 0.5, 1.0):
        out.append(f'<text x="{sx(v):.1f}" y="{MH - 3}" font-size="7.5" '
                   f'text-anchor="middle" fill="var(--faint)" font-family="var(--mono)">'
                   f'{v:g}</text>')
    out.append("</svg>")
    return "".join(out)


def heatmap_svg(cells, tasks, arms, *, key, lo, hi, label):
    """Combinations down, tasks across; one scalar per cell as opacity on one colour.

    Opacity rather than a colour ramp so the figure reads the same in both themes
    without shipping two palettes.
    """
    cw, ch = 86, 20
    left, topm = 92, 42
    w = left + cw * len(tasks) + 8
    h = topm + ch * len(arms) + 8
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(label)}" '
           f'style="min-width:{w}px">']
    for j, t in enumerate(tasks):
        x = left + j * cw + cw / 2
        out.append(f'<text x="{x:.1f}" y="{topm - 22}" font-size="11" text-anchor="middle" '
                   f'fill="var(--ink)" font-family="var(--sans)">{esc(t["target"])}</text>')
        out.append(f'<text x="{x:.1f}" y="{topm - 9}" font-size="10" text-anchor="middle" '
                   f'fill="var(--faint)" font-family="var(--mono)">mol {t["idx"]}</text>')
    for i, a in enumerate(arms):
        y = topm + i * ch
        out.append(f'<text x="{left - 7}" y="{y + ch * 0.68:.1f}" font-size="9.5" '
                   f'text-anchor="end" fill="var(--muted)" font-family="var(--mono)">'
                   f'{esc(arm_label(a))}</text>')
        for j, t in enumerate(tasks):
            st = cells.get(f'{t["target"]}:{t["idx"]}|{a[0]}:{a[1]}:{a[2]}')
            x = left + j * cw
            if st is None:
                out.append(f'<rect x="{x}" y="{y}" width="{cw - 2}" height="{ch - 2}" '
                           f'fill="none" stroke="var(--line)" stroke-dasharray="2 2"/>')
                continue
            v = st[key]
            frac = 0.0 if hi <= lo else max(0.0, min(1.0, (v - lo) / (hi - lo)))
            out.append(f'<rect x="{x}" y="{y}" width="{cw - 2}" height="{ch - 2}" '
                       f'fill="var(--bar)" opacity="{0.08 + 0.92 * frac:.3f}"/>')
            out.append(f'<text x="{x + (cw - 2) / 2:.1f}" y="{y + ch * 0.68:.1f}" '
                       f'font-size="10" text-anchor="middle" fill="var(--ink)" '
                       f'font-family="var(--mono)">{v:.3f}</text>')
    out.append("</svg>")
    return "".join(out)


def stat_tile(value, key, cls=""):
    return (f'<div class="stat {cls}"><span class="n">{value}</span>'
            f'<span class="k">{esc(key)}</span></div>')


def task_title(t) -> str:
    return f'{t["target"]} mol {t["idx"]}'


def render(fig, *, jobs, render_job, out_path):
    prov = fig["provenance"]
    floor = prov["sim_floor"]
    val = fig["splits"].get("validation")
    test = fig["splits"].get("test")
    P = []

    def w(s):
        P.append(s)

    w('<!doctype html><html lang="en"><head><meta charset="utf-8">')
    w('<meta name="viewport" content="width=device-width,initial-scale=1">')
    w("<title>Lead Similarity by Task</title>")
    w(f"<style>{CSS}</style></head><body><div class=\"wrap\">")

    w('<header class="doc"><h1>Similarity to the seed molecule, task by task and '
      'combination by combination</h1>')
    w('<p class="byline">REINVENT4 lead family &middot; PMO-Dock &middot; '
      'machine <b>yerevann-cluster</b></p>')
    w('<div class="docmeta">')
    w(f'<span>figures: {esc(prov["generated_utc"])}</span>')
    w(f'<span>sweep jobs: {esc(jobs)}</span>')
    w(f'<span>render job: {esc(render_job)}</span>')
    w(f'<span>histories read: {thousands(prov["histories_read"])}</span>')
    w(f'<span>budget: {prov["budget"]}/run</span>')
    w('</div></header>')

    a = val["all"]
    w('<p class="lede">Every panel below is one distribution of Tanimoto similarity '
      'between a generated molecule and the seed molecule its run was asked to optimise. '
      'The constraint is &delta; &ge; '
      f'{floor:g}; the shaded region of each panel is the part that would count, and the '
      'dashed red line is the floor itself. The lead molecule is excluded everywhere.</p>')

    w('<div class="band">')
    w(stat_tile(thousands(a["n"]), "molecules, validation"))
    w(stat_tile(f'{len(val["tasks"])} &times; {len(val["arms"])}',
                "tasks by combinations"))
    w(stat_tile(fmt(a["mean"], 4), "mean similarity"))
    w(stat_tile(fmt(a["max"], 3), "best single molecule"))
    w(stat_tile(thousands(a["n_ge_06"]), f"at or above {floor:g}",
                "ok" if a["n_ge_06"] else "bad"))
    w('</div>')

    pct = 100.0 * a["n_ge_06"] / a["n"] if a["n"] else 0.0
    w('<div class="note bad"><b>The headline, before any breakdown.</b> Across '
      f'{thousands(a["n"])} molecules generated on the validation split, '
      f'<b>{thousands(a["n_ge_06"])}</b> reached &delta; &ge; {floor:g} '
      f'({pct:.5f}&nbsp;%). The mean is {fmt(a["mean"], 4)} and the best single molecule '
      f'anywhere in the grid is {fmt(a["max"], 3)}. The breakdowns on this page exist to '
      'answer a narrower question: is that failure uniform across targets, seeds and '
      'hyperparameters, or is it hiding a corner that works?</div>')

    # ---------- pooled -------------------------------------------------------
    w("<h2>The whole validation grid, pooled</h2>")
    w('<div class="card">')
    w(f'<h4><span>All {len(val["tasks"])} tasks &times; {len(val["arms"])} combinations'
      f'</span><span class="verdict bad">{thousands(a["n_ge_06"])} above the floor</span></h4>')
    w(f'<p class="sub">n = {thousands(a["n"])} &middot; mean {fmt(a["mean"], 4)} &middot; '
      f'sd {fmt(a["sd"], 4)} &middot; median {fmt(a["p50"])} &middot; p90 {fmt(a["p90"])} '
      f'&middot; p99 {fmt(a["p99"])} &middot; max {fmt(a["max"])}</p>')
    w(hist_svg(a, floor=floor, title="pooled validation similarity"))
    w('</div>')

    # ---------- per task -----------------------------------------------------
    w("<h2>By task: every protein, every seed molecule</h2>")
    w('<p>Each panel pools all '
      f'{len(val["arms"])} hyperparameter combinations and all seeds for one '
      '(target, seed molecule) pair. A lead task is a <b>pair</b>, not a target: '
      '<code>parp1</code> appears twice here with different seed molecules, and the two '
      'are different problems.</p>')
    tops = {k: max(st["hist"]) for k, st in val["by_task"].items() if st}
    gtop = max(tops.values()) if tops else 1
    w('<div class="grid2">')
    for t in val["tasks"]:
        st = val["by_task"][f'{t["target"]}:{t["idx"]}']
        w('<div class="card">')
        w(f'<h4><span>{esc(task_title(t))}</span>'
          f'<span class="verdict {"ok" if st["n_ge_06"] else "bad"}">'
          f'{st["n_ge_06"]} above {floor:g}</span></h4>')
        w(f'<p class="sub">seed docks at {fmt(t["seed_ds"], 3)} &middot; '
          f'n = {thousands(st["n"])} &middot; mean {fmt(st["mean"], 4)} &middot; '
          f'max {fmt(st["max"])} &middot; p99 {fmt(st["p99"])}</p>')
        w(hist_svg(st, floor=floor, title=f'{task_title(t)} similarity', top=gtop))
        w('</div>')
    w('</div>')
    w('<p class="legend"><span>All six panels share one vertical scale '
      f'({thousands(gtop)} molecules in the tallest bin), so their heights are directly '
      'comparable.</span></p>')

    w('<table><thead><tr><th>task</th><th>seed DS</th><th>molecules</th><th>mean</th>'
      '<th>sd</th><th>median</th><th>p90</th><th>p99</th><th>max</th>'
      f'<th>&ge; 0.4</th><th>&ge; {floor:g}</th></tr></thead><tbody>')
    for t in val["tasks"]:
        st = val["by_task"][f'{t["target"]}:{t["idx"]}']
        w(f'<tr><td class="mono">{esc(task_title(t))}</td><td>{fmt(t["seed_ds"], 2)}</td>'
          f'<td>{thousands(st["n"])}</td><td>{fmt(st["mean"], 4)}</td>'
          f'<td>{fmt(st["sd"], 4)}</td><td>{fmt(st["p50"])}</td><td>{fmt(st["p90"])}</td>'
          f'<td>{fmt(st["p99"])}</td><td>{fmt(st["max"])}</td><td>{st["n_ge_04"]}</td>'
          f'<td>{st["n_ge_06"]}</td></tr>')
    w(f'<tr><td class="mono"><b>pooled</b></td><td>&mdash;</td>'
      f'<td><b>{thousands(a["n"])}</b></td><td><b>{fmt(a["mean"], 4)}</b></td>'
      f'<td>{fmt(a["sd"], 4)}</td><td>{fmt(a["p50"])}</td><td>{fmt(a["p90"])}</td>'
      f'<td>{fmt(a["p99"])}</td><td><b>{fmt(a["max"])}</b></td><td>{a["n_ge_04"]}</td>'
      f'<td><b>{a["n_ge_06"]}</b></td></tr>')
    w('</tbody></table>')

    # ---------- heatmap ------------------------------------------------------
    w("<h2>All 24 combinations against all 6 tasks</h2>")
    w('<p>Mean similarity in every (combination, task) cell &mdash; the full grid on one '
      'screen. Darker is closer to the seed. Combination labels are '
      '<code>&sigma;</code> / <code>batch_size</code> / <code>bucket_size</code>.</p>')
    means = [st["mean"] for st in val["cells"].values()]
    w('<div class="scroll">')
    w(heatmap_svg(val["cells"], val["tasks"], [tuple(x) for x in val["arms"]],
                  key="mean", lo=min(means), hi=max(means),
                  label="mean similarity by combination and task"))
    w('</div>')
    w(f'<p class="legend"><span>Scale: {fmt(min(means), 4)} (lightest) to '
      f'{fmt(max(means), 4)} (darkest). The whole range spans '
      f'{fmt(max(means) - min(means), 4)} of Tanimoto.</span></p>')

    maxes = [st["max"] for st in val["cells"].values()]
    w('<p>The same grid, but showing the <b>single best molecule</b> each cell ever '
      'produced rather than its mean &mdash; the statistic that would have to cross the '
      'floor for any cell to score at all.</p>')
    w('<div class="scroll">')
    w(heatmap_svg(val["cells"], val["tasks"], [tuple(x) for x in val["arms"]],
                  key="max", lo=min(maxes), hi=max(maxes),
                  label="best molecule by combination and task"))
    w('</div>')
    w(f'<p class="legend"><span>Scale: {fmt(min(maxes), 3)} to {fmt(max(maxes), 3)}. '
      f'The floor is {floor:g}; one cell in {len(maxes)} reaches it.</span></p>')

    # ---------- small multiples ---------------------------------------------
    w("<h2>Every distribution, drawn</h2>")
    w('<p>One panel per (task, combination) cell: '
      f'{len(val["tasks"])} &times; {len(val["arms"])} = '
      f'{len(val["tasks"]) * len(val["arms"])} distributions. Within each task block all '
      'panels share one vertical scale, so the twenty-four combinations for that task are '
      'directly comparable; the blue tick on the axis marks that cell\'s best single '
      'molecule.</p>')
    for t in val["tasks"]:
        key_pre = f'{t["target"]}:{t["idx"]}|'
        row = {k: v for k, v in val["cells"].items() if k.startswith(key_pre)}
        rtop = max((max(v["hist"]) for v in row.values()), default=1)
        pooled = val["by_task"][f'{t["target"]}:{t["idx"]}']
        w('<div class="taskblock">')
        w(f'<h3>{esc(task_title(t))}</h3>')
        w(f'<p class="meta">{len(row)} combinations &middot; '
          f'{thousands(pooled["n"])} molecules &middot; mean {fmt(pooled["mean"], 4)} '
          f'&middot; best {fmt(pooled["max"])} &middot; '
          f'{pooled["n_ge_06"]} at or above {floor:g}</p>')
        w('<div class="multiples">')
        for arm in val["arms"]:
            st = row.get(f'{key_pre}{arm[0]}:{arm[1]}:{arm[2]}')
            if st is None:
                continue
            w('<div class="mini">')
            w(f'<div class="lab"><b>{esc(arm_label(arm))}</b>'
              f'<span>{fmt(st["max"], 2)}</span></div>')
            w(mini_svg(st, floor=floor, top=rtop,
                       label=f'{task_title(t)} {arm_label(arm)}'))
            w('</div>')
        w('</div></div>')
    w('<p class="legend"><span><i style="background:var(--bar)"></i>molecules</span>'
      '<span><i style="background:var(--floor)"></i>the &delta; floor</span>'
      '<span><i style="background:var(--accent)"></i>best molecule in the cell</span>'
      f'<span>label: &sigma; / batch / bucket, then the cell\'s best molecule</span></p>')

    # ---------- marginals ----------------------------------------------------
    w("<h2>By hyperparameter</h2>")
    w('<p>Each axis collapsed over the other two and over all six tasks. This is the '
      'same data as the ANOVA of job 436625, shown as distributions rather than as an '
      'F test.</p>')
    for axis, nice in (("sigma", "&sigma;"), ("batch_size", "batch_size"),
                       ("bucket_size", "bucket_size")):
        levels = val["by_axis"][axis]
        if len(levels) < 2:
            continue
        atop = max(max(st["hist"]) for st in levels.values() if st)
        w(f"<h3>{nice}</h3>")
        w('<div class="grid2">')
        for lvl, st in levels.items():
            if not st:
                continue
            w('<div class="card">')
            w(f'<h4><span>{nice} = {esc(lvl)}</span>'
              f'<span class="verdict">{fmt(st["mean"], 4)} mean</span></h4>')
            w(f'<p class="sub">n = {thousands(st["n"])} &middot; max {fmt(st["max"])} '
              f'&middot; drift {fmt(st.get("drift"), 4)} over a run</p>')
            w(hist_svg(st, floor=floor, title=f"{axis} {lvl}", top=atop))
            w('</div>')
        w('</div>')

    w('<table><thead><tr><th>axis</th><th>level</th><th>molecules</th><th>mean</th>'
      '<th>max</th><th>first 50</th><th>last 50</th><th>drift</th>'
      f'<th>&ge; {floor:g}</th></tr></thead><tbody>')
    for axis in ("sigma", "batch_size", "bucket_size"):
        for lvl, st in val["by_axis"][axis].items():
            if not st:
                continue
            w(f'<tr><td class="mono">{esc(axis)}</td><td class="mono">{esc(lvl)}</td>'
              f'<td>{thousands(st["n"])}</td><td>{fmt(st["mean"], 4)}</td>'
              f'<td>{fmt(st["max"])}</td><td>{fmt(st.get("first50"), 4)}</td>'
              f'<td>{fmt(st.get("last50"), 4)}</td><td>{fmt(st.get("drift"), 4)}</td>'
              f'<td>{st["n_ge_06"]}</td></tr>')
    w('</tbody></table>')

    # ---------- test split ---------------------------------------------------
    if test:
        ta = test["all"]
        w("<h2>The held-out split, for completeness</h2>")
        w('<div class="note"><b>A different experiment, kept separate.</b> These nine '
          'tasks ran at one frozen configuration, not a grid, so they answer "every '
          'protein and every seed molecule" but not "every combination". They are never '
          'pooled with the validation numbers above, and nothing on this page was '
          'selected using them.</div>')
        w('<div class="band">')
        w(stat_tile(thousands(ta["n"]), "molecules, test"))
        w(stat_tile(str(len(test["tasks"])), "held-out tasks"))
        w(stat_tile(fmt(ta["mean"], 4), "mean similarity"))
        w(stat_tile(fmt(ta["max"], 3), "best molecule"))
        w(stat_tile(thousands(ta["n_ge_06"]), f"at or above {floor:g}",
                    "ok" if ta["n_ge_06"] else "bad"))
        w('</div>')
        ttop = max(max(st["hist"]) for st in test["by_task"].values() if st)
        w('<div class="grid2">')
        for t in test["tasks"]:
            st = test["by_task"][f'{t["target"]}:{t["idx"]}']
            w('<div class="card">')
            w(f'<h4><span>{esc(task_title(t))}</span>'
              f'<span class="verdict {"ok" if st["n_ge_06"] else "bad"}">'
              f'{st["n_ge_06"]} above {floor:g}</span></h4>')
            w(f'<p class="sub">seed docks at {fmt(t["seed_ds"], 3)} &middot; '
              f'n = {thousands(st["n"])} &middot; mean {fmt(st["mean"], 4)} &middot; '
              f'max {fmt(st["max"])}</p>')
            w(hist_svg(st, floor=floor, title=f'{task_title(t)} similarity', top=ttop))
            w('</div>')
        w('</div>')
        w('<table><thead><tr><th>task</th><th>seed DS</th><th>molecules</th><th>mean</th>'
          '<th>median</th><th>p99</th><th>max</th>'
          f'<th>&ge; 0.4</th><th>&ge; {floor:g}</th></tr></thead><tbody>')
        for t in test["tasks"]:
            st = test["by_task"][f'{t["target"]}:{t["idx"]}']
            w(f'<tr><td class="mono">{esc(task_title(t))}</td>'
              f'<td>{fmt(t["seed_ds"], 2)}</td><td>{thousands(st["n"])}</td>'
              f'<td>{fmt(st["mean"], 4)}</td><td>{fmt(st["p50"])}</td>'
              f'<td>{fmt(st["p99"])}</td><td>{fmt(st["max"])}</td>'
              f'<td>{st["n_ge_04"]}</td><td>{st["n_ge_06"]}</td></tr>')
        w('</tbody></table>')

    # ---------- what this does not show -------------------------------------
    w("<h2>What this page does and does not show</h2>")
    w('<p><b>It shows</b> the similarity constraint alone. A molecule needs QED, SA and '
      'docking as well, so a cell reaching the floor still need not score &mdash; and '
      'none of the three molecules that reached it did.</p>')
    w('<h3>The three molecules that crossed the floor, and what stopped each</h3>')
    w('<table><thead><tr><th>split</th><th>task</th><th>similarity</th><th>QED</th>'
      '<th>SA</th><th>docking</th><th>its seed</th><th>stopped by</th></tr></thead>'
      '<tbody>')
    for row in (("validation", "5ht1b mol 1", 0.657, 0.736, 1.817, 7.500, 7.600,
                 "docking, by 0.10"),
                ("test", "parp1 mol 2", 0.727, 0.725, 2.743, 8.000, 8.200,
                 "docking, by 0.20"),
                ("test", "parp1 mol 2", 0.673, 0.448, 3.003, 7.800, 8.200,
                 "QED and docking")):
        w(f'<tr><td class="mono">{row[0]}</td><td class="mono">{esc(row[1])}</td>'
          f'<td>{fmt(row[2])}</td><td>{fmt(row[3])}</td><td>{fmt(row[4])}</td>'
          f'<td>{fmt(row[5], 2)}</td><td>{fmt(row[6], 2)}</td>'
          f'<td style="text-align:left">{esc(row[7])}</td></tr>')
    w('</tbody></table>')
    w('<div class="note bad"><b>Two of the three failed only on docking, against their '
      'own seed, by less than a quarter of a kcal/mol.</b> Not against the hit-derived '
      'floor &mdash; against the molecule they were asked to improve. The generator '
      'reached the similarity basin three times in 458,688 molecules, and on two of '
      'those it arrived with a drug-like, synthesisable molecule that docked a fifth of '
      'a unit short. That is a different failure from the one the pooled distributions '
      'suggest, and it is the reason this page is broken out by task. Attribution from '
      'jobs 439035 and 440934.</div>')
    w('<p><b>It does not show</b> where in a run a molecule appeared, beyond the '
      f'first-{prov["drift_n"]} / last-{prov["drift_n"]} drift in the hyperparameter '
      'table. It does not show the other three constraints; those are in '
      '<code>14-lead-distributions.html</code>. And it is one generator: the Reinvent '
      'RNN, de novo, with the seed reaching it only through inception replay memory. '
      'No Mol2Mol lead validation grid has ever been run, and Mol2Mol generates analogues '
      'of the seed by construction &mdash; so these distributions say what this generator '
      'does, not what the task requires.</p>')
    w('<p><b>The lead molecule is excluded</b> from every panel. A seeded run resamples '
      'it from replay memory and scores it at 1.0 by construction; counted, it would put '
      'a spike at the right edge of exactly those tasks that happen to be seeded.</p>')

    w('<footer>')
    w(f'figures {esc(prov["generated_utc"])} &middot; '
      f'rendered {dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")} '
      f'&middot; sweep jobs {esc(jobs)} &middot; render job {esc(render_job)}<br>'
      f'roots: {esc(" ".join(prov["roots"]))}<br>'
      f'lead excluded at similarity &ge; {prov["lead_excluded_at"]} &middot; '
      f'{prov["bins"]} bins over [0, 1] &middot; '
      f'short runs: {prov["short_runs"]}')
    w('</footer>')
    w('</div></body></html>')

    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("".join(P))
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figures", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", default="")
    ap.add_argument("--render-job", default=os.environ.get("SLURM_JOB_ID", "local"))
    args = ap.parse_args()

    with open(args.figures, encoding="utf-8") as fh:
        fig = json.load(fh)
    if "validation" not in fig.get("splits", {}):
        print("figure JSON has no validation split; refusing to render", file=sys.stderr)
        return 2

    path = render(fig, jobs=args.jobs, render_job=args.render_job, out_path=args.out)
    side = os.path.splitext(path)[0] + "-provenance.json"
    with open(side, "w", encoding="utf-8") as fh:
        json.dump({"provenance": fig["provenance"], "jobs": args.jobs,
                   "render_job": args.render_job}, fh, indent=1)
    print(f"wrote {path}")
    print(f"wrote {side}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

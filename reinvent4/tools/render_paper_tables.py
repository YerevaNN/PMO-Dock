#!/usr/bin/env python3
"""Render Figures 2, 3 and 4 as HTML and Markdown, with this project's row appended.

    python reinvent4/tools/render_paper_tables.py \
        --paper benchmark/paper_figure_rows.json \
        --ours  /mnt/weka/$USER/results/paper-tables/<job>/rows.json \
        --out-html page.html --out-md page.md

Two inputs, two different kinds of number, and the page says which is which on every
table: the four published rows were transcribed by eye from the paper's figures
(`benchmark/paper_figure_rows.json` carries that provenance), while the REINVENT4 row is
computed by `paper_tables.py` from this project's own runs on `yerevann-cluster`.

THE CHECKSUM IS EXECUTED, NOT CLAIMED. Every published row's three category averages are
recomputed here from that row's own cells and compared with the printed average. A
transcription slip in a cell moves its category mean, so this catches most of them; it is
reported in the page rather than kept in a comment. It cannot catch a slip that leaves
the mean unchanged, and it says nothing about whether the paper is right.

It refuses a column mismatch outright. A figure whose two row sources disagree about
which tasks the columns are would line numbers up under the wrong headings, which is the
one failure mode of a table like this that a reader cannot see.
"""

from __future__ import annotations

import argparse
import datetime
import html
import json
import os
import statistics
import sys

FIGURES = ("figure2", "figure3", "figure4")
TITLES = {
    "figure2": "Figure 2 — validation, leave-one-out hyperparameter selection",
    "figure3": "Figure 3 — test task leaderboard",
    "figure4": "Figure 4 — validation, per-task best hyperparameters",
}
# Hit is a fraction in [0,1] and wants three decimals to separate 0.019 from 0.026;
# lead and spec are kcal/mol and the paper prints two.
DECIMALS = {"Hit": 3, "Lead": 2, "Spec": 2}


def category_of(column: str) -> str:
    return column.split(" ", 1)[0]


def fmt(column: str, value) -> str:
    if value is None:
        return "—"
    return f"{value:.{DECIMALS[category_of(column)]}f}"


def recompute_averages(row: dict, columns: list) -> dict:
    """{category: (printed, recomputed)} from the row's own per-task cells."""
    out = {}
    for cat in ("Hit", "Lead", "Spec"):
        cells = [row[c] for c in columns
                 if category_of(c) == cat and not c.endswith("Avg") and c in row]
        if not cells or f"{cat} Avg" not in row:
            continue
        out[cat] = (row[f"{cat} Avg"], statistics.mean(cells))
    return out


def best_in_column(rows: dict, column: str):
    """The highest value in a column. Every metric here is higher-is-better."""
    vals = [r[column] for r in rows.values() if r.get(column) is not None]
    return max(vals) if vals else None


def rank_in_column(rows: dict, column: str, who: str) -> tuple:
    """(rank, n) for one row in one column, 1 = best. Higher is better everywhere."""
    vals = sorted((r[column] for r in rows.values() if r.get(column) is not None),
                  reverse=True)
    return 1 + vals.index(rows[who][column]), len(vals)


def md_to_html(text: str) -> str:
    """`**bold**` and `` `code` `` only. The notes are written once, in Markdown.

    Writing them twice, once per output format, is how the page and the file come to
    say different things.
    """
    out = html.escape(text)
    for mark, tag in (("**", "b"), ("`", "code")):
        parts = out.split(mark)
        out = "".join(
            p if i % 2 == 0 else f"<{tag}>{p}</{tag}>" for i, p in enumerate(parts)
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--paper", required=True)
    ap.add_argument("--ours", required=True)
    ap.add_argument("--out-html", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--machine", default="yerevann-cluster")
    args = ap.parse_args()

    with open(args.paper, encoding="utf-8") as fh:
        paper = json.load(fh)
    with open(args.ours, encoding="utf-8") as fh:
        ours = json.load(fh)

    method = ours.get("method", "REINVENT4")
    problems = []
    checksums = {}

    for figure in FIGURES:
        columns = paper["columns"][figure]
        missing = [c for c in columns if c not in ours["paper_rows"][figure]]
        extra = [c for c in ours["paper_rows"][figure] if c not in columns]
        if missing or extra:
            problems.append(
                f"{figure}: our row and the paper's columns do not match. "
                f"missing {missing}; unexpected {extra}"
            )
        for name, row in paper[figure].items():
            bad = [c for c in columns if c not in row]
            if bad:
                problems.append(f"{figure}: published row {name!r} lacks {bad}")
        checksums[figure] = {
            name: recompute_averages(row, columns) for name, row in paper[figure].items()
        }

    if problems:
        print("REFUSING:", file=sys.stderr)
        for p in problems:
            print(f"  {p}", file=sys.stderr)
        return 2

    worst = 0.0
    for fig in checksums.values():
        for per_cat in fig.values():
            for printed, got in per_cat.values():
                worst = max(worst, abs(printed - got))

    stamp = datetime.date.today().isoformat()
    jobs = ours.get("jobs", "")

    # ---- markdown --------------------------------------------------------------------
    md = [
        f"# PMO-Dock Figures 2, 3 and 4 with a {method} row",
        "",
        f"**Machine:** `{args.machine}`. **Rendered:** {stamp}.",
        "",
        f"Rows 1-4 are transcribed from {paper['_provenance']['source']} "
        f"({paper['_provenance']['how']}).",
        f"The **{method}** row is computed from this project's own runs"
        + (f" (jobs {jobs})." if jobs else "."),
        "",
        "Hit is a fraction of the oracle-call budget; lead and spec are kcal/mol. "
        "Higher is better everywhere. **Bold** marks the best value in a column.",
        "",
        f"Transcription checksum: every published row's category averages recomputed "
        f"from its own cells; largest disagreement with the printed average "
        f"**{worst:.4f}**.",
        "",
    ]

    body = []
    placings = []
    for figure in FIGURES:
        columns = paper["columns"][figure]
        rows = dict(paper[figure])
        rows[method] = {c: ours["paper_rows"][figure][c] for c in columns}
        best = {c: best_in_column(rows, c) for c in columns}
        placings.append(
            f"**{TITLES[figure].split('—')[0].strip()}**, where {method} places among the "
            + str(len(rows)) + " rows: "
            + ", ".join(
                f"{cat.lower()} {rank_in_column(rows, cat + ' Avg', method)[0]}/"
                f"{rank_in_column(rows, cat + ' Avg', method)[1]}"
                for cat in ("Hit", "Lead", "Spec")
            )
            + "."
        )

        md += [f"## {TITLES[figure]}", "", f"> {paper['captions'][figure]}", ""]
        md.append("| Method | " + " | ".join(c.replace(" ", "<br>") for c in columns) + " |")
        md.append("|" + "---|" * (len(columns) + 1))
        for name, row in rows.items():
            cells = []
            for c in columns:
                s = fmt(c, row.get(c))
                if row.get(c) is not None and best[c] is not None and \
                        abs(row[c] - best[c]) < 1e-12:
                    s = f"**{s}**"
                cells.append(s)
            label = f"**{name}**" if name == method else name
            md.append(f"| {label} | " + " | ".join(cells) + " |")
        md.append("")

        rowhtml = []
        for name, row in rows.items():
            tds = []
            for c in columns:
                klass = ["num", f"cat-{category_of(c).lower()}"]
                if c.endswith("Avg"):
                    klass.append("avg")
                if row.get(c) is not None and best[c] is not None and \
                        abs(row[c] - best[c]) < 1e-12:
                    klass.append("best")
                tds.append(f'<td class="{" ".join(klass)}">{fmt(c, row.get(c))}</td>')
            cls = ' class="ours"' if name == method else ""
            rowhtml.append(f"<tr{cls}><th>{html.escape(name)}</th>" + "".join(tds) + "</tr>")
        head = "".join(
            f'<th class="cat-{category_of(c).lower()}{" avg" if c.endswith("Avg") else ""}">'
            + html.escape(c).replace(" ", "<br>") + "</th>"
            for c in columns
        )
        body.append(
            f"<h2>{html.escape(TITLES[figure])}</h2>"
            f"<p class=caption>{html.escape(paper['captions'][figure])}</p>"
            f'<div class=scroll><table><thead><tr><th class=rowhead>Method</th>{head}</tr>'
            f"</thead><tbody>{''.join(rowhtml)}</tbody></table></div>"
        )

    # ---- notes ------------------------------------------------------------------------
    # Written once, in Markdown, and converted for the page. Two hand-maintained copies
    # is how a page and the file beside it come to say different things.
    notes = list(placings)
    for category in ("hit", "lead", "spec"):
        block = ours["categories"][category]
        f3 = block["figure3"]
        cfg = f3["selected_config"]
        tie = f" -- a {f3['n_tied']}-way tie" if f3["n_tied"] > 1 else ""
        notes.append(
            f"**{category}**: {block['n_configs']} configurations x "
            f"{len(block['validation_tasks'])} validation tasks x {len(block['seeds'])} "
            f"seeds, budget {block['budget']}. Figure 3 configuration "
            f"`sigma={cfg[0]}, batch_size={cfg[1]}, bucket_size={cfg[2]}`, selected on a "
            f"validation mean of {f3['selection_mean']:.4f}{tie}. "
            f"Metric: {block['metric']}."
        )
    if "fallback_test" in ours["categories"]["lead"]:
        fb = ours["categories"]["lead"]["fallback_test"]
        n_fb = sum(v[0] for v in fb.values())
        n_run = sum(v[1] for v in fb.values())
        notes.append(
            f"**Lead, read this before the lead columns**: {n_fb} of {n_run} held-out "
            f"{method} runs reported their seed molecule's own docking score, because no "
            f"generated molecule satisfied the constraint set. Where that count equals the "
            f"run count the lead row is a property of the seed molecules, not of the "
            f"generator, and it is not a measurement of lead optimisation. The published "
            f"rows carry the same artefact in places -- Genetic GFN and Saturn both report "
            f"4.50 on Lead 5ht1b seed0, which is that molecule's own docking score, and "
            f"both report 8.50 on Lead fa7 seed2, which is that one's."
        )
    notes.append(
        f"**Transcription checksum**: every published row's three category averages were "
        f"recomputed from that row's own per-task cells. Largest disagreement with the "
        f"printed average: **{worst:.4f}**."
    )
    notes.append(paper["_provenance"]["caution"])

    md += ["## Notes", ""]
    md += [f"- {n}" for n in notes]
    md.append("")

    page = f"""<!doctype html>
<html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>PMO-Dock figures with a {html.escape(method)} row</title>
<style>
:root {{ --bg:#fff; --fg:#14171a; --mut:#5b6670; --line:#dfe4e8;
         --hit:#eef4fb; --lead:#eef7f0; --spec:#fdf2ea; --ours:#fff8dd; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme=light]) {{
  --bg:#12161a; --fg:#e6eaee; --mut:#9aa6b1; --line:#2a323a;
  --hit:#17222e; --lead:#16271c; --spec:#2b1f14; --ours:#2e2a14; }} }}
* {{ box-sizing:border-box }}
body {{ margin:0; padding:24px 16px 64px; background:var(--bg); color:var(--fg);
  font:15px/1.55 ui-sans-serif,-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif; }}
.wrap {{ max-width:1200px; margin:0 auto }}
h1 {{ font-size:1.5rem; margin:0 0 .3em }}
h2 {{ font-size:1.12rem; margin:2.2em 0 .2em }}
p.caption {{ color:var(--mut); margin:.2em 0 .9em; font-size:.9rem }}
p.lede {{ color:var(--mut) }}
.scroll {{ overflow-x:auto; border:1px solid var(--line); border-radius:8px }}
table {{ border-collapse:collapse; width:100%; font-variant-numeric:tabular-nums }}
th,td {{ padding:7px 9px; text-align:right; border-bottom:1px solid var(--line);
  white-space:nowrap; font-size:.86rem }}
thead th {{ font-size:.72rem; font-weight:600; color:var(--mut); vertical-align:bottom;
  line-height:1.25; position:sticky; top:0; background:var(--bg) }}
th.rowhead {{ text-align:left }}
tbody th {{ text-align:left; font-weight:600 }}
td.cat-hit, th.cat-hit {{ background:var(--hit) }}
td.cat-lead, th.cat-lead {{ background:var(--lead) }}
td.cat-spec, th.cat-spec {{ background:var(--spec) }}
td.avg, th.avg {{ border-left:2px solid var(--line); font-weight:600 }}
td.best {{ font-weight:700; text-decoration:underline; text-underline-offset:3px }}
tr.ours th, tr.ours td {{ background:var(--ours); font-weight:600 }}
ul.notes {{ color:var(--mut); font-size:.9rem; padding-left:1.1em }}
ul.notes li {{ margin:.5em 0 }}
code {{ font-size:.85em; background:rgba(127,127,127,.14); padding:1px 4px; border-radius:4px }}
</style></head><body><div class=wrap>
<h1>PMO-Dock Figures 2, 3 and 4, with a {html.escape(method)} row</h1>
<p class=lede>Machine <code>{html.escape(args.machine)}</code> &middot; rendered {stamp}
{(" &middot; jobs " + html.escape(jobs)) if jobs else ""}.
Rows 1&ndash;4 are transcribed from {html.escape(paper['_provenance']['source'])};
the <b>{html.escape(method)}</b> row is computed from this project's own runs.
Hit is a fraction of the oracle-call budget, lead and spec are kcal/mol, higher is better
everywhere, and the best value in each column is underlined.</p>
{''.join(body)}
<h2>Notes</h2>
<ul class=notes>{''.join(f'<li>{md_to_html(n)}</li>' for n in notes)}</ul>
</div></body></html>
"""

    for path, text in ((args.out_html, page), (args.out_md, "\n".join(md))):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        print(f"wrote {path}")
    print(f"transcription checksum: largest |printed - recomputed| = {worst:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

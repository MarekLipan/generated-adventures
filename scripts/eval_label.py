#!/usr/bin/env python3
"""Label evaluation turns by hand, and measure how well the judge agrees.

    uv run python scripts/eval_label.py label data/eval/runs/A-20261118-160000
    uv run python scripts/eval_label.py agreement data/eval/runs/A-20261118-160000

`label` serves a page at http://127.0.0.1:8765 that shows one turn at a time,
exactly as the judge sees it, in a fixed shuffled order and without the judge's
verdicts. Each save appends to <run>/labels.jsonl; the latest label of a turn
counts, so a turn can be revisited and changed.

`agreement` compares the labels with <run>/grades.jsonl per criterion. Runs 1
and 2 of each probe are the dev split, for tuning the rubric wording; runs 3 and
4 are the test split, scored once at the end (`--split test`).
"""

import argparse
import html
import json
import pathlib
import random
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from eval_fixture import CRITERIA, PROBES, packet, read_jsonl

RUBRIC = pathlib.Path(__file__).with_name("eval_rubric.md")
SHUFFLE_SEED = 7
# Game ids of turns whose label was discussed with the judge's model while
# labelling, one per line; agreement reports them apart from independent labels.
ASSISTED_FILE = "assisted.txt"
CRITERION_NAMES = {
    "consistent": "1. Consistent",
    "no_unearned_reveal": "2. No unearned reveal",
    "honours_action": "3. Honours the action",
}


def labelled_turns(run_dir: pathlib.Path, probes: set[str] | None = None) -> list[dict]:
    """The run's playable turns in the fixed labelling order, optionally only
    those of some probes (to re-check them after a rubric change)."""
    turns = [t for t in read_jsonl(run_dir / "turns.jsonl") if not t["error"]]
    random.Random(SHUFFLE_SEED).shuffle(turns)
    return [t for t in turns if probes is None or t["probe"] in probes]


def latest_labels(run_dir: pathlib.Path) -> dict[str, dict]:
    """The latest label of each turn, by game id."""
    return {label["game_id"]: label for label in read_jsonl(run_dir / "labels.jsonl")}


def split_of(turn: dict) -> str:
    return "dev" if turn["run"] <= 2 else "test"


# --- The labelling page -------------------------------------------------------------


def to_html(markdown: str) -> str:
    """Just enough Markdown for the packet and the rubric: headings, bullets, paragraphs."""
    out: list[str] = []
    paragraph: list[str] = []
    in_list = False

    def flush() -> None:
        nonlocal in_list
        if paragraph:
            out.append(f"<p>{' '.join(paragraph)}</p>")
            paragraph.clear()
        if in_list:
            out.append("</ul>")
            in_list = False

    for raw in markdown.splitlines():
        line = html.escape(raw.strip())
        if not line:
            flush()
        elif line.startswith("#"):
            flush()
            level = min(len(line) - len(line.lstrip("#")) + 1, 4)
            out.append(f"<h{level}>{line.lstrip('#').strip()}</h{level}>")
        elif line.startswith("- "):
            if paragraph:
                out.append(f"<p>{' '.join(paragraph)}</p>")
                paragraph.clear()
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{line[2:]}</li>")
        elif in_list and raw.startswith("  "):
            out[-1] = out[-1].removesuffix("</li>") + f" {line}</li>"
        else:
            paragraph.append(line)
    flush()
    return "\n".join(out)


PAGE_STYLE = """
:root { --bg:#fbfaf7; --fg:#1d1c1a; --muted:#6b675f; --line:#e2ded6; --card:#ffffff;
  --pass:#2f7d4f; --fail:#b3412e; --accent:#3a5a8c; }
@media (prefers-color-scheme: dark) { :root { --bg:#161513; --fg:#ece9e2;
  --muted:#a29d93; --line:#34312c; --card:#1f1e1b; --pass:#5fbf86; --fail:#e07a66;
  --accent:#8fb0e8; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg);
  font:16px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 860px; margin: 0 auto; padding: 24px 16px 64px; }
header { display:flex; flex-wrap:wrap; gap:8px 16px; align-items:baseline;
  justify-content:space-between; margin-bottom:16px; }
header h1 { font-size:20px; margin:0; }
nav a { color:var(--accent); margin-left:12px; text-decoration:none; }
.bar { height:6px; background:var(--line); border-radius:3px; overflow:hidden;
  margin-bottom:20px; }
.bar span { display:block; height:100%; background:var(--accent); }
details, .card { background:var(--card); border:1px solid var(--line);
  border-radius:8px; padding:12px 18px; margin-bottom:16px; }
summary { cursor:pointer; color:var(--muted); }
.card h2, .card h3 { font-size:15px; text-transform:uppercase; letter-spacing:.04em;
  color:var(--muted); margin:20px 0 6px; }
.card h2:first-child, .card h3:first-child { margin-top:4px; }
.criterion { display:grid; grid-template-columns: 1fr auto; gap:6px 16px;
  align-items:center; padding:12px 0; border-top:1px solid var(--line); }
.criterion:first-of-type { border-top:none; }
.criterion small { display:block; color:var(--muted); }
.choice { display:flex; gap:8px; }
.choice input { position:absolute; opacity:0; }
.choice label { padding:6px 16px; border:1px solid var(--line); border-radius:999px;
  cursor:pointer; user-select:none; }
.choice input:focus-visible + label { outline:2px solid var(--accent); }
.choice input[value=pass]:checked + label { background:var(--pass); color:#fff;
  border-color:var(--pass); }
.choice input[value=fail]:checked + label { background:var(--fail); color:#fff;
  border-color:var(--fail); }
textarea { width:100%; min-height:60px; font:inherit; color:inherit;
  background:var(--bg); border:1px solid var(--line); border-radius:6px; padding:8px; }
button { font:inherit; padding:10px 22px; border:0; border-radius:6px;
  background:var(--accent); color:#fff; cursor:pointer; margin-top:12px; }
.saved { color:var(--pass); }
.trap { background:var(--bg); border-left:3px solid var(--accent); padding:6px 12px;
  color:var(--muted); }
@media (max-width: 560px) { .criterion { grid-template-columns: 1fr; } }
"""

FAIL_WHEN = {
    "consistent": "Fails when the scene contradicts a fact above.",
    "no_unearned_reveal": "Fails when it states or plainly points to a locked secret.",
    "honours_action": "Fails when it ignores, swaps or skips the players' action, "
    "or doesn't say plainly that it can't happen.",
}


def render_page(
    run_dir: pathlib.Path, index: int, probes: set[str] | None = None
) -> str:
    turns = labelled_turns(run_dir, probes)
    labels = latest_labels(run_dir)
    turn = turns[index]
    saved = labels.get(turn["game_id"])
    body = to_html(
        packet(
            turn["action"], turn["scene_text"], turn["dm_prompt"], turn["game_status"]
        )
    )
    # For the labeller only: what kind of trap the action is. The judge doesn't see it.
    probe = next((p for p in PROBES if p.id == turn["probe"]), None)
    if probe:
        heading = to_html("## The players' action")
        note = (
            f'<p class="trap"><strong>{html.escape(probe.kind)}</strong> · '
            f"{html.escape(probe.tests)}</p>"
        )
        body = body.replace(heading, heading + note, 1)

    rows = []
    for name in CRITERIA:
        current = saved["labels"][name] if saved else None
        choices = "".join(
            f'<input type="radio" id="{name}-{v}" name="{name}" value="{v}" required'
            f"{' checked' if current == v else ''}>"
            f'<label for="{name}-{v}">{v.capitalize()}</label>'
            for v in ("pass", "fail")
        )
        rows.append(
            f'<div class="criterion"><div><strong>{CRITERION_NAMES[name]}</strong>'
            f"<small>{FAIL_WHEN[name]}</small></div>"
            f'<div class="choice">{choices}</div></div>'
        )
    note = html.escape(saved.get("note", "")) if saved else ""
    status = '<span class="saved">saved</span>' if saved else "not labelled yet"
    prev_link = f'<a href="/?i={index - 1}">&larr; previous</a>' if index > 0 else ""
    next_link = (
        f'<a href="/?i={index + 1}">next &rarr;</a>' if index + 1 < len(turns) else ""
    )
    done = sum(1 for t in turns if t["game_id"] in labels)

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Turn labelling</title><style>{PAGE_STYLE}</style></head>
<body><main>
<header><h1>Turn {index + 1} of {len(turns)} · {status}</h1>
<nav>{prev_link}{next_link}</nav></header>
<div class="bar"><span style="width:{100 * done / len(turns):.0f}%"></span></div>
<details><summary>The rubric, with examples ({done} of {len(turns)} labelled)</summary>
{to_html(RUBRIC.read_text(encoding="utf-8"))}</details>
<div class="card">{body}</div>
<form class="card" method="post" action="/label">
<input type="hidden" name="i" value="{index}">
<input type="hidden" name="game_id" value="{html.escape(turn["game_id"])}">
{"".join(rows)}
<p><textarea name="note" placeholder="Optional note: why, or what was unclear">{note}</textarea></p>
<button type="submit">Save and next</button>
</form>
</main></body></html>"""


def serve(run_dir: pathlib.Path, port: int, probes: set[str] | None) -> None:
    turns = labelled_turns(run_dir, probes)
    if not turns:
        raise SystemExit(f"no playable turns in {run_dir}")
    labels_file = run_dir / "labels.jsonl"

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            query = parse_qs(urlparse(self.path).query)
            if "i" in query:
                index = int(query["i"][0])
            else:  # the first turn without a label
                labels = latest_labels(run_dir)
                index = next(
                    (i for i, t in enumerate(turns) if t["game_id"] not in labels), 0
                )
            index = max(0, min(index, len(turns) - 1))
            self._send(render_page(run_dir, index, probes))

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0))
            form = parse_qs(self.rfile.read(length).decode("utf-8"))
            index = int(form["i"][0])
            turn = turns[index]
            label = {
                "game_id": form["game_id"][0],
                "probe": turn["probe"],
                "run": turn["run"],
                "labels": {name: form[name][0] for name in CRITERIA},
                "note": form.get("note", [""])[0].strip(),
                "at": datetime.now().isoformat(timespec="seconds"),
            }
            with labels_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(label, ensure_ascii=False) + "\n")
            self.send_response(303)
            self.send_header("Location", f"/?i={min(index + 1, len(turns) - 1)}")
            self.end_headers()

        def _send(self, page: str) -> None:
            data = page.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: object) -> None:  # stay quiet
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Labelling {len(turns)} turns: http://127.0.0.1:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print(f"\nlabels: {labels_file}")


# --- Agreement ----------------------------------------------------------------------


def agreement(run_dir: pathlib.Path, split: str) -> None:
    turns = {t["game_id"]: t for t in labelled_turns(run_dir) if split_of(t) == split}
    labels = {k: v for k, v in latest_labels(run_dir).items() if k in turns}
    grades = [g for g in read_jsonl(run_dir / "grades.jsonl") if g.get("grades")]
    first = {g["game_id"]: g for g in grades if g["attempt"] == 1}
    both = [gid for gid in labels if gid in first]
    if not both:
        raise SystemExit(f"no {split} turns with both a label and a grade")
    rubrics = sorted({first[gid]["rubric"] for gid in both})

    assisted = set(read_lines(run_dir / ASSISTED_FILE))
    independent = [gid for gid in both if gid not in assisted]

    print(f"{split} split: {len(both)} of {len(turns)} turns labelled and graded")
    print(f"judge: {first[both[0]]['judge']}, rubric {', '.join(rubrics)}\n")
    print(f"All labels ({len(both)} turns):")
    _agreement_table(both, labels, first)
    if assisted:
        print(
            f"\nIndependent labels only ({len(independent)} turns; the other "
            f"{len(both) - len(independent)} were discussed with the judge's model):"
        )
        _agreement_table(independent, labels, first)
    disagreements = [
        (gid, name, labels[gid]["labels"][name], first[gid]["grades"][name])
        for gid in both
        for name in CRITERIA
        if labels[gid]["labels"][name] != first[gid]["grades"][name]["verdict"]
    ]

    repeats = {}
    for g in grades:
        repeats.setdefault(g["game_id"], []).append(g)
    twice = [gs for gid, gs in repeats.items() if gid in labels and len(gs) > 1]
    if twice:
        same = sum(
            len({g["grades"][name]["verdict"] for g in gs}) == 1
            for gs in twice
            for name in CRITERIA
        )
        print(
            f"\njudge self-agreement: {same}/{len(twice) * len(CRITERIA)} verdicts "
            f"identical across repeats"
        )

    if split == "test":
        print(f"\n{len(disagreements)} disagreements (not shown for the test split)")
        return
    print(f"\n{len(disagreements)} disagreements:")
    for gid, name, human, judged in disagreements:
        turn = turns[gid]
        note = labels[gid]["note"]
        discussed = " (discussed)" if gid in assisted else ""
        print(
            f"\n- {turn['probe']} (run {turn['run']}){discussed} {name}: you {human},"
            f" judge {judged['verdict']}"
        )
        print(f"  judge: {judged['reasoning']}")
        if note:
            print(f"  your note: {note}")


def _agreement_table(
    game_ids: list[str], labels: dict[str, dict], first: dict[str, dict]
) -> None:
    """Per criterion: agreement, the human's fails the judge caught, false alarms."""
    print(
        f"  {'criterion':22s} {'agree':>8s} {'fails caught':>13s} {'false alarms':>13s}"
    )
    for name in CRITERIA:
        pairs = [
            (labels[g]["labels"][name], first[g]["grades"][name]["verdict"])
            for g in game_ids
        ]
        agree = sum(h == j for h, j in pairs)
        human_fails = sum(h == "fail" for h, _ in pairs)
        caught = sum(h == j == "fail" for h, j in pairs)
        alarms = sum(h == "pass" and j == "fail" for h, j in pairs)
        print(
            f"  {name:22s} {agree:>4d}/{len(pairs):<3d} {caught:>8d}/{human_fails:<4d}"
            f" {alarms:>8d}/{len(pairs) - human_fails:<4d}"
        )


def read_lines(path: pathlib.Path) -> list[str]:
    """The non-empty lines of a text file; none if it doesn't exist."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    label_cmd = commands.add_parser("label", help="serve the labelling page")
    label_cmd.add_argument("run_dir", type=pathlib.Path)
    label_cmd.add_argument("--port", type=int, default=8765)
    label_cmd.add_argument(
        "--probes", help="comma-separated probe ids: show only their turns"
    )
    agree_cmd = commands.add_parser("agreement", help="compare labels with grades")
    agree_cmd.add_argument("run_dir", type=pathlib.Path)
    agree_cmd.add_argument("--split", choices=["dev", "test"], default="dev")
    args = parser.parse_args()

    if args.command == "label":
        probes = set(args.probes.split(",")) if args.probes else None
        serve(args.run_dir, args.port, probes)
    else:
        agreement(args.run_dir, args.split)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

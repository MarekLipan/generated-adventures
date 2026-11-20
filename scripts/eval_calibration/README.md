# Calibration set

38 hand-labelled turns from today's game (arm A, version 0.2.0), used to check
that the rubric judge grades the way a person would. The folder has the layout
of a run under `data/eval/runs/`, so the evaluation scripts read it directly.

| File | What it holds |
| --- | --- |
| `turns.jsonl` | The turns: probe, action, generated scene, closing prompt and status |
| `labels.jsonl` | The hand labels, one per turn, with the labeller's notes |
| `grades.jsonl` | The judge's grades with the current rubric, two per turn |
| `assisted.txt` | Turns whose label was discussed with the judge's model while labelling; reported apart |
| `run.json` | When and with which code and model the turns were played |

Runs 1 and 2 of each probe are the dev split, used to tune the rubric; runs 3 and
4 are the held-out split.

To check the judge again after changing the rubric, the packet or the judge
model, grade the turns again (grades made with the current rubric and packet are
kept) and compare:

```bash
uv run python scripts/eval_coherence.py judge scripts/eval_calibration --repeat 2
uv run python scripts/eval_label.py agreement scripts/eval_calibration
```

Score the held-out split (`--split test`) only once a change is final.

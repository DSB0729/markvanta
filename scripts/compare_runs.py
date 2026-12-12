"""
compare_runs.py - put several evaluation runs side by side.

Usage (project root):
    python scripts\\compare_runs.py                      # every saved run, oldest first
    python scripts\\compare_runs.py baseline bge_150     # only these labels, in this order

Reads outputs\\eval\\<label>.json (created by eval_retrieval.py --label <label>).
Shows hit@k and MRR per run, then the rank of the correct page for every question.
A '*' marks questions whose result changed between runs: those are what you should
read, because they tell you WHY one setup beat another.
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "outputs" / "eval"
QUESTIONS_FILE = ROOT / "tests" / "eval_questions.json"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def pct(summary: dict, key: str) -> str:
    return f"{summary[key]:.0%}" if key in summary else "-"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("labels", nargs="*")
    args = parser.parse_args()

    if args.labels:
        files = [EVAL_DIR / f"{label}.json" for label in args.labels]
        missing = [f.name for f in files if not f.exists()]
        if missing:
            raise SystemExit(f"Not found in outputs\\eval: {', '.join(missing)}")
    else:
        files = sorted(EVAL_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise SystemExit("No saved runs. Run eval_retrieval.py --label <name> first.")

    runs = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    info = {q["id"]: q for q in json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))["questions"]}

    # ---------- summary ----------
    print(f"{'run':<16}{'model':<22}{'hit@1':>7}{'hit@3':>7}{'hit@5':>7}{'MRR':>7}"
          f"{'correct top-1':>15}{'out-of-scope':>14}")
    print("-" * 95)
    for run in runs:
        s = run["summary"]
        correct_top1, oos = [], None
        for q in run["questions"]:
            meta = info.get(q["id"])
            if not meta or not q["top"]:
                continue
            if not meta["expected_pages"]:
                oos = q["top"][0]["score"]
            elif meta.get("answerable_from_text", True) and q["rank"] == 1:
                correct_top1.append(q["top"][0]["score"])
        median = f"{statistics.median(correct_top1):.2f}" if correct_top1 else "-"
        oos_text = f"{oos:.2f}" if oos is not None else "-"
        print(f"{run['label'][:15]:<16}{run['model'].split('/')[-1][:21]:<22}"
              f"{pct(s, 'hit@1'):>7}{pct(s, 'hit@3'):>7}{pct(s, 'hit@5'):>7}{s['mrr']:>7.2f}"
              f"{median:>15}{oos_text:>14}")
    print("\n'correct top-1' = median score when the right page ranked first.")
    print("'out-of-scope' = best score for the question that is NOT in the document.")

    # ---------- per question ----------
    labels = [r["label"][:12] for r in runs]
    print("\nRank of the correct page per question (1 = best, - = not in the top results)")
    print(f"{'id':>3}  {'category':<22}" + "".join(f"{label:>14}" for label in labels))
    print("-" * (27 + 14 * len(labels)))
    for qid in sorted(info):
        meta = info[qid]
        cells, ranks = [], []
        for run in runs:
            entry = next((q for q in run["questions"] if q["id"] == qid), None)
            if not meta["expected_pages"]:
                cells.append("n/a")
            elif entry is None:
                cells.append("?")
            else:
                ranks.append(entry["rank"])
                cells.append(str(entry["rank"]) if entry["rank"] else "-")
        changed = len(set(ranks)) > 1
        scored = meta["expected_pages"] and meta.get("answerable_from_text", True)
        flag = "*" if changed and scored else " "
        print(f"{qid:>3}{flag} {meta['category'][:21]:<22}" + "".join(f"{c:>14}" for c in cells))


if __name__ == "__main__":
    main()

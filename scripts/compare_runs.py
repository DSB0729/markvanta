"""
compare_runs.py - put several evaluation runs side by side.

Usage (project root):
    python scripts\\compare_runs.py                       # every saved run, oldest first
    python scripts\\compare_runs.py small_100 medium_150  # only these labels, in this order

Reads outputs\\eval\\<label>.json (created by eval_retrieval.py --label <label>).

Summary columns
    hit@3   share of questions with a correct PAGE in the top 3
    MRR     how high the first correct page ranks (1.0 = always first)
    ans@3   share of questions whose top-3 chunks contain the ANSWER TEXT
            ('-' for runs saved before answer checking existed: rerun them)
    weakest in-scope / strongest out-of-scope
            lowest top-1 score of a question that IS in the document, and highest
            top-1 score of one that is NOT. A 'not found' threshold needs the first
            to be clearly above the second.

Grid cells read  page-rank/answer-rank  (for example 3/- = right page ranked 3rd but
the answer text was not in the retrieved chunks). A '*' marks questions that changed
between runs: read those rows to learn WHY one setup beat another.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "outputs" / "eval"
QUESTIONS_FILE = ROOT / "tests" / "eval_questions.json"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def pct(summary: dict, key: str) -> str:
    return f"{summary[key]:.0%}" if key in summary else "-"


def threshold_numbers(run: dict, info: dict) -> tuple[str, str]:
    in_scope, out_scope = [], []
    for q in run["questions"]:
        meta = info.get(q["id"])
        if not meta or not q["top"]:
            continue
        if not meta["expected_pages"]:
            out_scope.append(q["top"][0]["score"])
        elif meta.get("answerable_from_text", True):
            in_scope.append(q["top"][0]["score"])
    low = f"{min(in_scope):.2f}" if in_scope else "-"
    high = f"{max(out_scope):.2f}" if out_scope else "-"
    return low, high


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
    print(f"{'run':<16}{'chunks':>7}{'hit@1':>7}{'hit@3':>7}{'MRR':>7}{'ans@3':>7}"
          f"{'weakest in-scope':>18}{'strongest out':>15}")
    print("-" * 84)
    for run in runs:
        s = run["summary"]
        low, high = threshold_numbers(run, info)
        print(f"{run['label'][:15]:<16}{run.get('chunks', '-'):>7}{pct(s, 'hit@1'):>7}{pct(s, 'hit@3'):>7}"
              f"{s['mrr']:>7.2f}{pct(s, 'answer@3'):>7}{low:>18}{high:>15}")
    print("\nModels: " + "; ".join(f"{r['label']} = {r['model'].split('/')[-1]}" for r in runs))

    # ---------- per question ----------
    labels = [r["label"][:12] for r in runs]
    print("\nPage rank / answer rank per question (1 = best, - = not found)")
    print(f"{'id':>3}  {'category':<24}" + "".join(f"{label:>14}" for label in labels))
    print("-" * (29 + 14 * len(labels)))
    for qid in sorted(info):
        meta = info[qid]
        if not meta["expected_pages"]:
            continue  # out-of-scope questions are covered by the threshold columns
        has_answer = bool(meta.get("answer_contains"))
        cells, signature = [], []
        for run in runs:
            entry = next((q for q in run["questions"] if q["id"] == qid), None)
            if entry is None:
                cells.append("?")
                continue
            if not entry.get("scored", True):
                cells.append("n/a")
                continue
            page = str(entry["rank"]) if entry["rank"] else "-"
            if not has_answer:
                ans = "n/a"
            elif "answer_rank" not in entry:
                ans = "?"
            else:
                ans = str(entry["answer_rank"]) if entry["answer_rank"] else "-"
            cells.append(f"{page}/{ans}")
            signature.append((entry["rank"], entry.get("answer_rank")))
        changed = len(set(signature)) > 1
        print(f"{qid:>3}{'*' if changed else ' '} {meta['category'][:22]:<24}"
              + "".join(f"{c:>14}" for c in cells))


if __name__ == "__main__":
    main()

"""
eval_retrieval.py - Day 5: measure how good retrieval is.

Usage (project root, venv active, Docker database running):
    python scripts\\eval_retrieval.py --label baseline
    python scripts\\eval_retrieval.py --label bge --top-k 5

For every question in tests\\eval_questions.json it:
    embeds the question -> fetches the top chunks -> checks whether a correct page is among them
It prints hit@1 / hit@3 / hit@5 and MRR, lists every miss with what came back instead,
and saves outputs\\eval\\<label>.json so you can compare runs before and after a change.

hit@k  = share of questions whose correct page is in the top k results
MRR    = average of 1/rank of the first correct result (1.0 is perfect)
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from app.db import repository  # noqa: E402
from app.db.database import get_connection  # noqa: E402
from app.services import embedder, retriever  # noqa: E402
from app.services.evaluation import rank_of_first_hit, summarize  # noqa: E402

DEFAULT_FILE = ROOT / "tests" / "eval_questions.json"
OUT_DIR = ROOT / "outputs" / "eval"


def preview(text: str, n: int = 70) -> str:
    return " / ".join(text.split("\n"))[:n]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default=str(DEFAULT_FILE))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--label", default="run", help="name for the saved report")
    parser.add_argument("--document-contains", default=None)
    args = parser.parse_args()

    data = json.loads(Path(args.file).read_text(encoding="utf-8"))
    questions = data["questions"]
    fragment = args.document_contains or data["document_contains"]

    with get_connection() as conn:
        matches = repository.find_documents_by_name(conn, fragment)
        if not matches:
            raise SystemExit(f"No document with '{fragment}' in its name. Run ingest_pdfs.py first.")
        document_id, doc_name = matches[0]
        print(f"Document {document_id}: {doc_name}")
        print(f"Model: {embedder.model_name()} | top_k: {args.top_k} | questions: {len(questions)}\n")

        vectors = embedder.embed_texts([q["question"] for q in questions])
        rows = []
        for q, vec in zip(questions, vectors):
            results = retriever.search(conn, vec, args.top_k, document_id)
            pages = [r.page_number for r in results]
            rows.append({
                "q": q,
                "results": results,
                "pages": pages,
                "rank": rank_of_first_hit(pages, q["expected_pages"]) if q["expected_pages"] else None,
            })

    # ---------- per-question table ----------
    print(f"{'id':>3}  {'category':<20}{'expected':<10}{'top pages (score)':<38}{'rank':>5}  result")
    print("-" * 92)
    for row in rows:
        q = row["q"]
        top = ", ".join(f"p{r.page_number} ({r.score:.2f})" for r in row["results"][:3])
        expected = ",".join(map(str, q["expected_pages"])) or "none"
        if not q["expected_pages"]:
            rank, verdict = "-", "out of scope"
        elif row["rank"]:
            rank, verdict = str(row["rank"]), "ok" if row["rank"] <= 3 else "ok (low)"
        else:
            rank, verdict = "-", "MISS"
        if q["expected_pages"] and not q.get("answerable_from_text", True):
            verdict += " *text lacks answer"
        print(f"{q['id']:>3}  {q['category'][:19]:<20}{expected:<10}{top:<38}{rank:>5}  {verdict}")

    # ---------- metrics ----------
    scored = [r for r in rows if r["q"]["expected_pages"] and r["q"].get("answerable_from_text", True)]
    ks = tuple(k for k in (1, 3, 5) if k <= args.top_k)
    summary = summarize([r["rank"] for r in scored], ks)
    print("\n" + "=" * 92)
    print(f"Scored questions: {summary['questions']} "
          f"(out-of-scope and diagram-only questions are excluded)")
    for k in ks:
        print(f"  hit@{k}: {summary[f'hit@{k}']:.0%}")
    print(f"  MRR:   {summary['mrr']:.2f}")

    # ---------- misses ----------
    misses = [r for r in scored if r["rank"] is None or r["rank"] > 3]
    if misses:
        print("\nProblem questions (not in the top 3):")
        for r in misses:
            q = r["q"]
            print(f"\n  #{q['id']} [{q['category']}] {q['question']}")
            print(f"     expected page(s): {q['expected_pages']}")
            for i, res in enumerate(r["results"][:3], start=1):
                print(f"     got {i}: p{res.page_number} score {res.score:.2f}  {preview(res.content)}")

    # ---------- out-of-scope check ----------
    oos = [r for r in rows if not r["q"]["expected_pages"]]
    good_top1 = [r["results"][0].score for r in scored if r["rank"] == 1]
    if oos:
        print("\nOut-of-scope questions (nothing should match well):")
        for r in oos:
            print(f"  #{r['q']['id']} '{r['q']['question']}' -> best score {r['results'][0].score:.2f} "
                  f"(page {r['results'][0].page_number})")
        if good_top1:
            print(f"  For comparison, correct top-1 hits scored {min(good_top1):.2f} to {max(good_top1):.2f} "
                  f"(median {statistics.median(good_top1):.2f}).")
            print("  A score threshold only works if out-of-scope scores sit clearly below this range.")

    # ---------- save ----------
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "label": args.label,
        "model": embedder.model_name(),
        "top_k": args.top_k,
        "document": doc_name,
        "summary": summary,
        "questions": [
            {
                "id": r["q"]["id"],
                "rank": r["rank"],
                "top": [{"page": x.page_number, "score": round(x.score, 4)} for x in r["results"]],
            }
            for r in rows
        ],
    }
    out = OUT_DIR / f"{args.label}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()

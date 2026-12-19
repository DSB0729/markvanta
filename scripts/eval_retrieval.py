"""
eval_retrieval.py - Day 5: measure how good retrieval is.

Usage (project root, venv active, Docker database running):
    python scripts\\eval_retrieval.py --label baseline
    python scripts\\eval_retrieval.py --label small --top-k 5

For every question in tests\\eval_questions.json it embeds the question, fetches the
top chunks and checks TWO things:
    page hit    : is a correct PAGE among the results?
    answer hit  : do the retrieved chunks actually CONTAIN the answer text?
The second matters because a chunk from the right page can still be the half
without the answer (pages split into several chunks).

hit@k    = share of questions with a correct page in the top k results
answer@k = share of questions whose top-k chunks together contain the answer text
MRR      = average of 1/rank of the first correct page (1.0 is perfect)

Saves outputs\\eval\\<label>.json so runs can be compared (compare_runs.py).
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
from app.services.evaluation import answer_rank, rank_of_first_hit, summarize  # noqa: E402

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
    parser.add_argument("--with-vision-questions", action="store_true",
                        help="also score questions whose answer is only in a diagram "
                             "(use after ingesting with --vision diagrams or all)")
    args = parser.parse_args()

    data = json.loads(Path(args.file).read_text(encoding="utf-8"))
    questions = data["questions"]

    def is_scored(q: dict) -> bool:
        return bool(q["expected_pages"]) and (q.get("answerable_from_text", True) or args.with_vision_questions)

    fragment = args.document_contains or data["document_contains"]

    with get_connection() as conn:
        matches = repository.find_documents_by_name(conn, fragment)
        if not matches:
            raise SystemExit(f"No document with '{fragment}' in its name. Run ingest_pdfs.py first.")
        document_id, doc_name = matches[0]
        n_chunks = conn.execute("SELECT COUNT(*) FROM chunks WHERE document_id = %s;",
                                (document_id,)).fetchone()[0]
        print(f"Document {document_id}: {doc_name} ({n_chunks} chunks)")
        print(f"Model: {embedder.model_name()} | top_k: {args.top_k} | questions: {len(questions)}\n")

        vectors = embedder.embed_texts([q["question"] for q in questions])
        rows = []
        for q, vec in zip(questions, vectors):
            results = retriever.search(conn, vec, args.top_k, document_id)
            pages = [r.page_number for r in results]
            expected = q["expected_pages"]
            required = q.get("answer_contains")
            rows.append({
                "q": q,
                "results": results,
                "rank": rank_of_first_hit(pages, expected) if expected else None,
                "ans_rank": answer_rank([r.content for r in results], required)
                if (required and is_scored(q)) else None,
            })

    # ---------- per-question table ----------
    print(f"{'id':>3}  {'category':<19}{'expect':<8}{'top pages (score)':<33}{'page':>5}{'ans':>5}  result")
    print("-" * 100)
    for row in rows:
        q = row["q"]
        top = ", ".join(f"p{r.page_number} ({r.score:.2f})" for r in row["results"][:3])
        expected = ",".join(map(str, q["expected_pages"])) or "none"
        if not q["expected_pages"]:
            page, ans, verdict = "-", "-", "out of scope"
        elif not is_scored(q):
            page, ans = (str(row["rank"]) if row["rank"] else "-"), "n/a"
            verdict = "*answer not in the text layer (needs vision)"
        else:
            page = str(row["rank"]) if row["rank"] else "-"
            ans = str(row["ans_rank"]) if row["ans_rank"] else "-"
            page_ok = row["rank"] is not None and row["rank"] <= 3
            ans_ok = row["ans_rank"] is not None and row["ans_rank"] <= 3
            if page_ok and ans_ok:
                verdict = "ok"
            elif page_ok:
                verdict = "PAGE OK, ANSWER NOT IN TOP 3"
            else:
                verdict = "MISS"
        print(f"{q['id']:>3}  {q['category'][:18]:<19}{expected:<8}{top:<33}{page:>5}{ans:>5}  {verdict}")

    # ---------- metrics ----------
    scored = [r for r in rows if is_scored(r["q"])]
    with_answer = [r for r in scored if r["q"].get("answer_contains")]
    ks = tuple(k for k in (1, 3, 5) if k <= args.top_k)
    page_summary = summarize([r["rank"] for r in scored], ks)
    answer_summary = summarize([r["ans_rank"] for r in with_answer], ks)
    print("\n" + "=" * 100)
    print(f"Page hits  ({page_summary['questions']} scored questions)   "
          + "   ".join(f"hit@{k}: {page_summary[f'hit@{k}']:.0%}" for k in ks)
          + f"   MRR: {page_summary['mrr']:.2f}")
    print(f"Answer hits ({answer_summary['questions']} questions with answer text)   "
          + "   ".join(f"answer@{k}: {answer_summary[f'hit@{k}']:.0%}" for k in ks))
    print("(out-of-scope questions are excluded"
          + ("" if args.with_vision_questions else "; so are diagram-only ones: use --with-vision-questions") + ")")

    # ---------- right page, wrong chunk ----------
    gaps = [r for r in with_answer
            if r["rank"] is not None and r["rank"] <= 3 and (r["ans_rank"] is None or r["ans_rank"] > 3)]
    if gaps:
        print("\nRight page found, but the ANSWER TEXT is not in the top 3 chunks:")
        for r in gaps:
            q = r["q"]
            print(f"  #{q['id']} {q['question']}")
            print(f"     needs: {q['answer_contains']}")
            for i, res in enumerate(r["results"][:3], start=1):
                print(f"     got {i}: p{res.page_number} score {res.score:.2f}  {preview(res.content)}")

    # ---------- page misses ----------
    misses = [r for r in scored if r["rank"] is None or r["rank"] > 3]
    if misses:
        print("\nPage misses (correct page not in the top 3):")
        for r in misses:
            q = r["q"]
            print(f"  #{q['id']} [{q['category']}] {q['question']}   expected {q['expected_pages']}")
            for i, res in enumerate(r["results"][:3], start=1):
                print(f"     got {i}: p{res.page_number} score {res.score:.2f}  {preview(res.content)}")

    # ---------- is a 'not found' threshold realistic? ----------
    oos = [r for r in rows if not r["q"]["expected_pages"]]
    in_scope_top1 = [r["results"][0].score for r in scored if r["results"]]
    summary = {**page_summary}
    summary.update({f"answer@{k}": answer_summary[f"hit@{k}"] for k in ks})
    summary["answer_questions"] = answer_summary["questions"]
    if oos and in_scope_top1:
        oos_scores = sorted(((r["results"][0].score, r["q"]) for r in oos), key=lambda x: -x[0])
        lowest_in, highest_out = min(in_scope_top1), oos_scores[0][0]
        summary["lowest_in_scope_top1"] = round(lowest_in, 4)
        summary["highest_out_of_scope_top1"] = round(highest_out, 4)
        print(f"\nOut-of-scope questions ({len(oos)}), best score each:")
        for score, q in oos_scores:
            print(f"  {score:.2f}  #{q['id']} {q['question']}")
        print(f"\nLowest top-1 score among in-scope questions : {lowest_in:.2f}")
        print(f"Highest top-1 score among out-of-scope ones : {highest_out:.2f}")
        if lowest_in > highest_out:
            print(f"-> A threshold between {highest_out:.2f} and {lowest_in:.2f} separates them "
                  f"on this data (gap {lowest_in - highest_out:.2f}).")
        else:
            hard = sum(1 for s, _ in oos_scores if s >= lowest_in)
            print(f"-> No clean threshold: {hard} out-of-scope question(s) score as high as the "
                  f"weakest in-scope one.")
        print("   (Small sample: treat this as a hint, not a setting.)")

    # ---------- save ----------
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "label": args.label,
        "model": embedder.model_name(),
        "top_k": args.top_k,
        "document": doc_name,
        "chunks": n_chunks,
        "summary": summary,
        "questions": [
            {
                "id": r["q"]["id"],
                "rank": r["rank"],
                "answer_rank": r["ans_rank"],
                "scored": is_scored(r["q"]),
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

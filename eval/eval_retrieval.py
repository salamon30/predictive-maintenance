"""How often does the manual search return a page that answers the question?

  python -m eval.eval_retrieval

Questions in eval/manual_questions.jsonl were written by reading the manual
pages; "keyword" questions reuse the manual's terms, "paraphrase" questions
describe the same problems in other words (what a technician might type),
which is harder for keyword search. A hit is any acceptable page in the top k.
"""

import json
from pathlib import Path

from pdm.manual import load_manual

HERE = Path(__file__).resolve().parent


def evaluate(manual, mode: str, k: int = 3) -> dict:
    rows = [json.loads(line) for line in (HERE / "manual_questions.jsonl").read_text().splitlines() if line.strip()]
    results = []
    for r in rows:
        pages = [p.page for p in manual.search(r["question"], k=10, mode=mode)]
        rank = next((i + 1 for i, p in enumerate(pages) if p in r["pages"]), None)
        results.append({**r, "retrieved": pages[:k], "rank": rank})
    summary = {}
    for group in ["keyword", "paraphrase", "all"]:
        rs = [x for x in results if group == "all" or x["type"] == group]
        summary[group] = {
            "n": len(rs),
            "hit@1": round(sum(x["rank"] == 1 for x in rs) / len(rs), 2),
            f"hit@{k}": round(sum(x["rank"] is not None and x["rank"] <= k for x in rs) / len(rs), 2),
            "mrr@10": round(sum(1 / x["rank"] for x in rs if x["rank"]) / len(rs), 2),
        }
    return {"summary": summary, "questions": results}


if __name__ == "__main__":
    manual = load_manual()
    modes = ["tfidf", "dense", "hybrid"] if manual.mode == "hybrid" else ["tfidf"]
    report = {}
    for mode in modes:
        out = evaluate(manual, mode)
        report[mode] = out
        print(f"\n== {mode}")
        for q in out["questions"]:
            mark = "ok  " if q["rank"] and q["rank"] <= 3 else "MISS"
            print(f"{mark} {q['id']} rank={q['rank']} got={q['retrieved']} want={q['pages']}")
        print(json.dumps(out["summary"]))
    (HERE.parent / "results" / "manual_retrieval.json").write_text(json.dumps(report, indent=1) + "\n")

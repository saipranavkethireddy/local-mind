"""LocalMind evaluation harness.

Run from the repo root (Ollama must be running for embeddings and --generate):

    python evals/run.py                  # retrieval: BM25 vs dense vs hybrid (fast)
    python evals/run.py --generate       # + answers, Llama 3 as judge, real latency (slow)
    python evals/run.py --questions evals/my_questions.jsonl --corpus evals/corpus

questions.jsonl, one object per line:
    {"id": "q1", "question": "...", "answer": "short reference answer",
     "evidence": ["exact phrase copied from the document"]}
    Unanswerable question (the system should refuse): "answer": null, "evidence": []

A chunk counts as relevant if it contains any evidence phrase (case and whitespace
ignored). Copy evidence from the parsed text, and avoid phrases containing PII,
because redaction runs before indexing and would change them.
"""
import argparse
import asyncio
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # main.py mounts ./static, so imports must happen from the repo root

import httpx  # noqa: E402

import main  # noqa: E402  (uses the app's own retriever and retrieval-mode logic)
from services.llm import OLLAMA_URL  # noqa: E402
from services.parser import DocumentParser  # noqa: E402
from services.redaction import PIIRedactor  # noqa: E402

REFUSAL = "cannot verify this claim"
DEPTH = 20  # how far down each ranking we look for the first relevant chunk
SUPPORTED = {".pdf", ".docx", ".xlsx", ".txt", ".md"}

JUDGE_PROMPT = """You are grading a document Q&A system. Reply with JSON only.

Question: {question}
Reference answer: {reference}
System answer: {answer}

Context the system was given:
<context>
{context}
</context>

Return {{"correct": true|false, "faithful": true|false, "reason": "<one short sentence>"}}
- correct: the system answer agrees with the reference answer (wording may differ).
- faithful: every factual claim in the system answer is supported by the context."""


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def first_relevant_rank(chunks, evidence) -> int | None:
    ev = [norm(e) for e in evidence]
    for rank, c in enumerate(chunks, start=1):
        text = norm(c.text)
        if any(e in text for e in ev):
            return rank
    return None


def load_questions(path: Path) -> list[dict]:
    qs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    for q in qs:
        q.setdefault("evidence", [])
    return qs


async def ingest(corpus: Path) -> None:
    files = sorted(p for p in corpus.iterdir() if p.suffix.lower() in SUPPORTED)
    if not files:
        sys.exit(f"No documents in {corpus}")
    for p in files:
        text, _ = PIIRedactor.redact_text(DocumentParser.parse_file(str(p)))
        n, embedded = await main.RETRIEVER.add_document_async(p.name, text)
        print(f"  indexed {p.name}: {n} chunks{'' if embedded else '  (no embeddings: BM25 only)'}")


def check_evidence(questions) -> None:
    """Warn about evidence phrases that are not in the indexed (parsed + redacted) text."""
    corpus_text = norm(" ".join(main.RETRIEVER.docs.values()))
    for q in questions:
        missing = [e for e in q["evidence"] if norm(e) not in corpus_text]
        if missing:
            print(f"  WARNING {q['id']}: evidence not found in corpus: {missing[0][:60]!r}")


async def eval_retrieval(questions, k: int) -> tuple[dict, list[dict]]:
    r = main.RETRIEVER
    modes = {
        "BM25 only": lambda q: asyncio.sleep(0, r.search(q, k=DEPTH, fallback=False)),
        "Embeddings only": lambda q: r.search_dense(q, k=DEPTH),
        "Hybrid (RRF)": lambda q: r.search_hybrid(q, k=DEPTH),
    }
    answerable = [q for q in questions if q["evidence"]]
    summary, rows = {}, []
    for name, fn in modes.items():
        ranks = []
        for q in answerable:
            chunks = await fn(q["question"])
            rank = first_relevant_rank(chunks, q["evidence"])
            ranks.append(rank)
            rows.append({"id": q["id"], "mode": name, "rank": rank})
        n = len(ranks) or 1
        summary[name] = {
            "recall@1": sum(1 for x in ranks if x and x <= 1) / n,
            f"recall@{k}": sum(1 for x in ranks if x and x <= k) / n,
            "MRR": sum(1 / x for x in ranks if x) / n,
            "available": name != "Embeddings only" or bool(r.vecs),
        }
    return summary, rows


async def judge(client: httpx.AsyncClient, model: str, q: dict, answer: str, context: str) -> dict:
    r = await client.post(f"{OLLAMA_URL}/api/chat", json={
        "model": model, "stream": False, "format": "json",
        "options": {"temperature": 0, "num_ctx": 8192},
        "messages": [{"role": "user", "content": JUDGE_PROMPT.format(
            question=q["question"], reference=q["answer"], answer=answer, context=context)}],
    })
    r.raise_for_status()
    try:
        return json.loads(r.json()["message"]["content"])
    except (json.JSONDecodeError, KeyError):
        return {"correct": False, "faithful": False, "reason": "judge output was not valid JSON"}


async def eval_generation(questions, model: str, judge_model: str) -> tuple[dict, list[dict]]:
    rows = []
    async with httpx.AsyncClient(timeout=600) as client:
        for i, q in enumerate(questions, 1):
            t0 = time.perf_counter()
            context, _ = await main._retrieve(q["question"])
            out = await main.LocalLLMEngine.generate_response(q["question"], context, model)
            latency = time.perf_counter() - t0
            answer, stats = out["text"], out.get("stats") or {}
            refused = REFUSAL in answer.lower()
            row = {"id": q["id"], "question": q["question"], "answer": answer,
                   "answerable": q["answer"] is not None, "refused": refused,
                   "latency_s": round(latency, 2), "prompt_tokens": stats.get("prompt_tokens"),
                   "prompt_eval_s": stats.get("prompt_eval_s"), "tokens_per_sec": stats.get("tokens_per_sec")}
            if row["answerable"] and not refused:
                row.update(await judge(client, judge_model, q, answer, context))
            rows.append(row)
            print(f"  [{i}/{len(questions)}] {q['id']} {latency:.1f}s", end="\r")
    print()

    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    graded = [r for r in ans if not r["refused"]]
    pct = lambda xs, n: sum(xs) / n if n else float("nan")  # noqa: E731
    summary = {
        "Answer accuracy (answerable Qs)": pct([r.get("correct") is True for r in ans], len(ans)),
        "Faithfulness (answered Qs)": pct([r.get("faithful") is True for r in graded], len(graded)),
        "Wrong refusals (answerable Qs)": pct([r["refused"] for r in ans], len(ans)),
        "Correct refusals (unanswerable Qs)": pct([r["refused"] for r in unans], len(unans)),
        "Median end-to-end latency": statistics.median(r["latency_s"] for r in rows),
        "Median prompt tokens": statistics.median(r["prompt_tokens"] or 0 for r in rows),
        "Median prompt processing": statistics.median(r["prompt_eval_s"] or 0 for r in rows),
        "Median generation speed": statistics.median(r["tokens_per_sec"] or 0 for r in rows),
    }
    return summary, rows


def print_tables(ret, k, gen, args, n_q, n_ans) -> None:
    print(f"\n### Retrieval ({n_ans} answerable questions, top-{k} chunks sent to the model)\n")
    print(f"| Method | Recall@1 | Recall@{k} | MRR |\n|---|---|---|---|")
    for name, m in ret.items():
        if not m["available"]:
            print(f"| {name} | n/a | n/a | n/a |")
        else:
            print(f"| {name} | {m['recall@1']:.0%} | {m[f'recall@{k}']:.0%} | {m['MRR']:.2f} |")
    if gen:
        print(f"\n### Answers ({n_q} questions, model `{args.model}`, judge `{args.judge_model}`)\n")
        print("| Metric | Value |\n|---|---|")
        for name, v in gen.items():
            if "latency" in name or "processing" in name:
                s = f"{v:.2f} s"
            elif "speed" in name:
                s = f"{v:.1f} tokens/s"
            elif "tokens" in name:
                s = f"{v:.0f}"
            else:
                s = "n/a" if v != v else f"{v:.0%}"
            print(f"| {name} | {s} |")


async def amain() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="evals/questions.jsonl")
    ap.add_argument("--corpus", default="evals/corpus")
    ap.add_argument("--generate", action="store_true", help="also generate and judge answers")
    ap.add_argument("--model", default="llama3")
    ap.add_argument("--judge-model", default="llama3")
    args = ap.parse_args()

    questions = load_questions(Path(args.questions))
    print(f"Indexing {args.corpus} ...")
    await ingest(Path(args.corpus))
    check_evidence(questions)
    if main.RETRIEVER.total_words() <= main.FULLDOC_WORDS:
        print(f"  NOTE: corpus is <= {main.FULLDOC_WORDS} words, so the app sends whole documents "
              "and skips retrieval. Add more text for a meaningful retrieval eval.")

    k = main.TOP_K
    ret, ret_rows = await eval_retrieval(questions, k)
    gen, gen_rows = (await eval_generation(questions, args.model, args.judge_model)) if args.generate else ({}, [])

    n_ans = sum(1 for q in questions if q["evidence"])
    print_tables(ret, k, gen, args, len(questions), n_ans)

    out = ROOT / "evals" / "results" / f"{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"retrieval": ret, "generation": gen,
                               "retrieval_rows": ret_rows, "generation_rows": gen_rows}, indent=2))
    print(f"\nPer-question details (for error analysis): {out.relative_to(ROOT)}")


if __name__ == "__main__":
    asyncio.run(amain())

"""Draft eval questions from your corpus with the local model, for you to review.

    python evals/make_questions.py --n 40          # writes evals/questions.draft.jsonl

Each draft is checked: its evidence must appear word for word in the chunk it came
from, otherwise it is dropped. Then read every line, fix or delete bad ones, add
5-10 unanswerable questions by hand ("answer": null, "evidence": []), and save the
result as evals/questions.jsonl. Never skip the review: questions the model wrote
itself are easier for it than real user questions.
"""
import argparse
import asyncio
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import httpx  # noqa: E402

from evals.run import ingest, norm  # noqa: E402
import main  # noqa: E402
from services.llm import OLLAMA_URL  # noqa: E402

PROMPT = """Here is a passage from a document:

<passage>
{text}
</passage>

Write ONE question a real user might ask that this passage answers. Return JSON only:
{{"question": "...", "answer": "short answer", "evidence": "a sentence or phrase copied EXACTLY from the passage that contains the answer"}}
Do not mention "the passage" in the question. Prefer paraphrased questions over copying words from the text."""


async def main_() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="evals/corpus")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--model", default="llama3")
    ap.add_argument("--out", default="evals/questions.draft.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    await ingest(Path(args.corpus))
    chunks = main.RETRIEVER.chunks[:]
    random.Random(args.seed).shuffle(chunks)

    kept = []
    async with httpx.AsyncClient(timeout=300) as client:
        for c in chunks:
            if len(kept) >= args.n:
                break
            r = await client.post(f"{OLLAMA_URL}/api/chat", json={
                "model": args.model, "stream": False, "format": "json",
                "options": {"temperature": 0.7},
                "messages": [{"role": "user", "content": PROMPT.format(text=c.text)}],
            })
            r.raise_for_status()
            try:
                d = json.loads(r.json()["message"]["content"])
                q, a, ev = d["question"].strip(), str(d["answer"]).strip(), d["evidence"].strip()
            except (json.JSONDecodeError, KeyError, AttributeError):
                continue
            if len(ev) < 15 or norm(ev) not in norm(c.text):
                continue  # evidence was invented or paraphrased
            kept.append({"id": f"q{len(kept) + 1}", "question": q, "answer": a,
                         "evidence": [ev], "source": f"{c.doc} part {c.index + 1}"})
            print(f"  {len(kept)}/{args.n}", end="\r")

    Path(args.out).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in kept))
    print(f"\nWrote {len(kept)} drafts to {args.out}. Review them, add unanswerable ones, "
          "then save as evals/questions.jsonl")


if __name__ == "__main__":
    asyncio.run(main_())

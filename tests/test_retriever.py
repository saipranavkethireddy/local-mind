import asyncio

import main
from services.hybrid import HybridRetriever
from services.llm import CONTEXT_BUDGET, estimate_tokens
from services.retriever import Retriever, split_into_chunks, tokenize


async def none_embed(texts, prefix):
    return None


# --- tokenizer (fix 3) ---------------------------------------------------------

def test_tokenizer_keeps_indic_words_whole():
    assert tokenize("किताब पढ़ना") == ["किताब", "पढ़ना"]
    assert tokenize("తెలుగు") == ["తెలుగు"]


def test_tokenizer_keeps_cpp_and_accents():
    assert "c++" in tokenize("Skills: C++ and Python")
    assert "résumé" in tokenize("My résumé")


def test_bm25_finds_hindi_text():
    r = Retriever()
    r.add_document("hi.txt", "पुस्तकालय सुबह नौ बजे खुलता है।")
    r.add_document("en.txt", "The office opens at nine.")
    assert r.search("पुस्तकालय", k=1, fallback=False)[0].doc == "hi.txt"


# --- chunking (fix 2) ------------------------------------------------------------

def test_page_numbers_become_chunk_locations():
    text = "\n\n--- [Page 1] ---\n" + "alpha " * 280 + "\n\n--- [Page 2] ---\n" + "beta " * 280
    chunks = split_into_chunks(text, chunk_size=300, overlap=50)
    assert chunks[0][1] == "page 1"
    assert any(loc == "page 2" for _, loc in chunks)
    assert all("[Page" not in t for t, _ in chunks)


def test_table_rows_stay_on_their_own_lines():
    rows = "\n".join(f"E{i} | fault {i} | action {i}" for i in range(10))
    (text, _), = split_into_chunks(rows)
    assert "E3 | fault 3 | action 3\nE4 | fault 4 | action 4" in text


def test_chunks_respect_size_and_overlap():
    lines = "\n".join(f"line {i} " + "word " * 18 for i in range(60))   # 20 words per line
    chunks = split_into_chunks(lines, chunk_size=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(t.split()) <= 300 for t, _ in chunks)
    first_last_line = chunks[0][0].splitlines()[-1]
    assert first_last_line in chunks[1][0]          # overlap carries trailing lines forward


def test_long_single_line_is_split():
    chunks = split_into_chunks("word " * 1000, chunk_size=300, overlap=50)
    assert len(chunks) >= 4


# --- summarize fallback (fix 5) --------------------------------------------------

def test_fallback_spreads_across_document():
    r = Retriever()
    r.add_document("long.txt", "\n".join(f"section{i} " + "filler " * 299 for i in range(10)))
    picked = r.search("summarize", k=3, fallback=True)
    assert picked[0].index == 0 and picked[-1].index == len(r.chunks) - 1


# --- token budget (fix 1) --------------------------------------------------------

def test_dense_table_skips_whole_document_mode(monkeypatch):
    r = HybridRetriever(embedder=none_embed)
    # Under the 1,800-word limit, but far too many tokens: long numeric rows.
    table = "\n".join(" ".join(f"{i * 7919 + j:012d}" for j in range(10)) for i in range(170))
    asyncio.run(r.add_document_async("numbers.xlsx", table))
    assert r.total_words() <= main.FULLDOC_WORDS
    assert estimate_tokens(table) > CONTEXT_BUDGET

    monkeypatch.setattr(main, "RETRIEVER", r)
    context, sources = asyncio.run(main._retrieve("000000007919"))
    assert context.startswith(main.NOTE_PART)
    assert estimate_tokens(context) <= CONTEXT_BUDGET + 100


def test_small_prose_still_uses_whole_document_mode(monkeypatch):
    r = HybridRetriever(embedder=none_embed)
    asyncio.run(r.add_document_async("notes.txt", "Question one.\nQuestion two.\nQuestion three."))
    monkeypatch.setattr(main, "RETRIEVER", r)
    context, sources = asyncio.run(main._retrieve("how many questions are there?"))
    assert context.startswith(main.NOTE_FULL)

import math
import re
from collections import Counter
from dataclasses import dataclass

# Letters and digits in any script. Plain \w splits Indic words at vowel signs, so the
# combining-mark ranges are added (Latin accents, Devanagari through Sinhala).
# A trailing ++ or # keeps tokens like c++ and c# intact.
_WORD = re.compile(r"[\ẁ-ͯऀ-෿]+(?:\+\+|#)?")
# Page and sheet markers inserted by DocumentParser.
_PAGE = re.compile(r"^--- \[Page (\d+)\] ---$")
_SHEET = re.compile(r"^--- \[Sheet: (.+)\] ---$")
_STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are", 
    "were", "be", "it", "this", "that", "with", "as", "at", "by", "from", "what", 
    "which", "who", "how", "do", "does", "did", "i", "me", "my", "you", "your"
}

def tokenize(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOP]

@dataclass
class Chunk:
    doc: str
    index: int
    text: str
    location: str | None = None   # e.g. "page 3" or "sheet Budget", where the chunk starts


def split_into_chunks(text: str, chunk_size: int = 300, overlap: int = 50) -> list[tuple[str, str | None]]:
    """Line-aware chunking. Whole lines are packed into chunks of about `chunk_size` words, so
    table rows and paragraphs stay intact; the last ~`overlap` words of lines are repeated at the
    start of the next chunk. Returns (text, location) pairs. Page/sheet markers become locations."""
    units: list[tuple[str, str | None]] = []   # (line, location)
    location = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if m := _PAGE.match(line):
            location = f"page {m.group(1)}"
            continue
        if m := _SHEET.match(line):
            location = f"sheet {m.group(1)}"
            continue
        words = line.split()
        # A single very long line (e.g. a TXT paragraph) is split into chunk-sized pieces.
        for i in range(0, len(words), chunk_size):
            units.append((" ".join(words[i:i + chunk_size]), location))

    chunks: list[tuple[str, str | None]] = []
    cur: list[tuple[str, str | None]] = []
    cur_words = 0
    for unit in units:
        n = len(unit[0].split())
        if cur and cur_words + n > chunk_size:
            chunks.append(("\n".join(u[0] for u in cur), cur[0][1]))
            # carry trailing lines (up to `overlap` words) into the next chunk
            carry, carried = [], 0
            for u in reversed(cur):
                w = len(u[0].split())
                if carried + w > overlap:
                    break
                carry.insert(0, u)
                carried += w
            cur, cur_words = carry, carried
        cur.append(unit)
        cur_words += n
    if cur:
        chunks.append(("\n".join(u[0] for u in cur), cur[0][1]))
    return chunks

class Retriever:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.chunks: list[Chunk] = []
        self.doc_freqs = Counter()
        self.idf = {}
        self.avgdl = 0
        self.N = 0
        # Per-chunk term counts and lengths, aligned with self.chunks.
        # Built once when documents change, so a query never re-tokenizes text.
        self._tf: list[Counter] = []
        self._dl: list[int] = []
        # Original (redacted) text of each document, kept so small workspaces can be
        # sent to the model whole instead of as overlapping chunks.
        self.docs: dict[str, str] = {}

    def add_document(self, name: str, text: str, chunk_size: int = 300, overlap: int = 50) -> int:
        """Synchronously chunks a document and updates BM25 statistics. Returns number of chunks."""
        self.chunks = [c for c in self.chunks if c.doc != name]
        self.docs[name] = text
        # index is the position inside this document (0, 1, 2, ...)
        new_chunks = [Chunk(doc=name, index=i, text=t, location=loc)
                      for i, (t, loc) in enumerate(split_into_chunks(text, chunk_size, overlap))]

        self.chunks.extend(new_chunks)
        self._recompute_bm25_stats()
        return len(new_chunks)

    def remove_document(self, name: str) -> None:
        """Removes a document's chunks and recomputes BM25 statistics."""
        self.chunks = [c for c in self.chunks if c.doc != name]
        self.docs.pop(name, None)
        self._recompute_bm25_stats()

    def total_words(self) -> int:
        return sum(len(t.split()) for t in self.docs.values())

    def full_context(self) -> tuple[str, list[dict]]:
        """Whole documents in upload order, plus matching source entries."""
        parts, sources = [], []
        for name, text in self.docs.items():
            parts.append(f"=== File: {name} (complete) ===\n{text}")
            sources.append({"file": name, "part": "whole document", "snippet": text[:200]})
        return "\n\n".join(parts), sources

    def _recompute_bm25_stats(self):
        self.N = len(self.chunks)
        self.doc_freqs.clear()
        self.idf.clear()
        self._tf = []
        self._dl = []
        if self.N == 0:
            self.avgdl = 0
            return

        for chunk in self.chunks:
            tokens = tokenize(chunk.text)
            self._tf.append(Counter(tokens))
            self._dl.append(len(tokens))
            for t in set(tokens):
                self.doc_freqs[t] += 1

        self.avgdl = sum(self._dl) / self.N
        for term, freq in self.doc_freqs.items():
            self.idf[term] = math.log(1 + (self.N - freq + 0.5) / (freq + 0.5))

    def search(self, query: str, k: int = 5, fallback: bool = True) -> list[Chunk]:
        """Performs lexical BM25 search over chunks."""
        # Safety net: if chunks were changed without going through add/remove.
        if len(self._tf) != len(self.chunks):
            self._recompute_bm25_stats()

        query_tokens = [t for t in tokenize(query) if t in self.idf]
        scores = {}

        if query_tokens:
            for idx in range(len(self.chunks)):
                tf = self._tf[idx]
                dl = self._dl[idx]
                norm = 1 - self.b + self.b * (dl / self.avgdl if self.avgdl > 0 else 1)
                score = 0.0

                for qt in query_tokens:
                    f = tf.get(qt, 0)
                    if f:
                        score += self.idf[qt] * (f * (self.k1 + 1)) / (f + self.k1 * norm)

                if score > 0:
                    scores[idx] = score

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        results = [self.chunks[idx] for idx, score in ranked[:k]]
        
        if not results and fallback and self.chunks:
            # No keyword match (e.g. "summarize this"): spread the k chunks evenly across
            # the workspace instead of returning only the opening chunks.
            n = len(self.chunks)
            picks = sorted({round(i * (n - 1) / max(k - 1, 1)) for i in range(min(k, n))})
            return [self.chunks[i] for i in picks]

        return results

def build_context(chunks: list[Chunk]) -> str:
    """Formats retrieved chunks into a clean context string for the LLM."""
    if not chunks:
        return "No relevant context found."
    
    formatted_parts = []
    for chunk in chunks:
        where = f"Part {chunk.index + 1}" + (f", {chunk.location}" if chunk.location else "")
        formatted_parts.append(f"=== File: {chunk.doc} ({where}) ===\n{chunk.text}")
    
    return "\n\n".join(formatted_parts)
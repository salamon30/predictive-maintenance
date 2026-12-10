"""Searching the maintenance manual.

The manual is the turbine-engine part of Chapter 10 of the FAA Aviation
Maintenance Technician Handbook - Powerplant (FAA-H-8083-32B), pages 10-44
to 10-65: compressor, combustion and turbine inspection, engine instruments
(EGT) and the troubleshooting table (Figure 10-75). A U.S. Government work.

Search is hybrid: TF-IDF (exact terms such as "EGT" or "blade") and dense
embeddings (bge-small via fastembed/ONNX, for questions in other words),
merged by reciprocal rank fusion. TF-IDF alone was tried first: perfect on
questions that reuse the manual's terms, but only 3 of 6 paraphrased
questions found the right page in the top 3 (eval/eval_retrieval.py).
Without fastembed it falls back to TF-IDF.

  python -m pdm.manual "high exhaust gas temperature"
  python -m pdm.manual --extract data/raw/faa_amtp_ch10.pdf   # rebuild the text
"""

import json
import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

ROOT = Path(__file__).resolve().parent.parent
MANUAL_JSON = ROOT / "data" / "manual" / "faa_powerplant_ch10_turbine.json"
SOURCE = "FAA-H-8083-32B Aviation Maintenance Technician Handbook - Powerplant, Chapter 10"
FIRST_PAGE, LAST_PAGE = 44, 65  # printed page numbers 10-44 .. 10-65
CHUNK_CHARS, OVERLAP_CHARS = 900, 200


@dataclass
class Passage:
    page: str  # printed page label, e.g. "10-61"
    text: str
    score: float = 0.0

    def citation(self) -> str:
        return f"FAA-H-8083-32B p. {self.page}"


def extract(pdf_path: Path, out: Path = MANUAL_JSON) -> list[dict]:
    """PDF -> [{"page": "10-45", "text": ...}] for the turbine pages."""
    import pypdf

    pages = []
    for page in pypdf.PdfReader(str(pdf_path)).pages:
        text = page.extract_text() or ""
        m = re.match(r"\s*10-(\d+)", text)
        if m and FIRST_PAGE <= int(m.group(1)) <= LAST_PAGE:
            body = text[m.end():]
            body = re.sub(r"-\n(?=[a-z])", "", body)  # re-join hyphenated words
            body = re.sub(r"[ \t]+", " ", body)
            pages.append({"page": f"10-{m.group(1)}", "text": body.strip()})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"source": SOURCE, "pages": pages}, indent=1, ensure_ascii=False) + "\n")
    return pages


def chunk(pages: list[dict], size: int = CHUNK_CHARS, overlap: int = OVERLAP_CHARS) -> list[Passage]:
    """Overlapping chunks within each page, cut at line breaks, so every
    passage keeps exactly one page number to cite."""
    passages = []
    for p in pages:
        lines, start = p["text"].split("\n"), 0
        while start < len(lines):
            buf, end = [], start
            while end < len(lines) and (not buf or sum(len(x) + 1 for x in buf) + len(lines[end]) <= size):
                buf.append(lines[end])
                end += 1
            passages.append(Passage(p["page"], " ".join(buf).strip()))
            if end >= len(lines):
                break
            # step back so consecutive chunks share about `overlap` characters
            back, kept = end, 0
            while back > start + 1 and kept < overlap:
                back -= 1
                kept += len(lines[back]) + 1
            start = back
    return [x for x in passages if len(x.text) > 40]


EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge's instruction for queries
RRF_K = 60  # standard constant in reciprocal rank fusion


class Manual:
    def __init__(self, pages: list[dict], dense: bool = True):
        self.passages = chunk(pages)
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.matrix = self.vectorizer.fit_transform([p.text for p in self.passages])
        self.encoder, self.embeddings = None, None
        if dense:
            try:
                from fastembed import TextEmbedding

                self.encoder = TextEmbedding(EMBED_MODEL)
                self.embeddings = np.array(list(self.encoder.embed([p.text for p in self.passages])))
            except Exception:  # no fastembed or no model download: keyword search only
                self.encoder = None

    @property
    def mode(self) -> str:
        return "hybrid" if self.encoder is not None else "tfidf"

    def _tfidf_scores(self, query: str) -> np.ndarray:
        return linear_kernel(self.vectorizer.transform([query]), self.matrix).ravel()

    def _dense_scores(self, query: str) -> np.ndarray:
        q = np.array(list(self.encoder.embed([QUERY_PREFIX + query])))[0]
        return self.embeddings @ q  # fastembed returns unit vectors: dot product = cosine

    def search(self, query: str, k: int = 3, mode: str | None = None) -> list[Passage]:
        mode = mode or self.mode
        sparse = self._tfidf_scores(query)
        if mode == "tfidf":
            best = sparse.argsort()[::-1][:k]
            return [Passage(self.passages[i].page, self.passages[i].text, round(float(sparse[i]), 3))
                    for i in best if sparse[i] > 0]
        dense = self._dense_scores(query)
        if mode == "dense":
            ranked = [(i, float(dense[i])) for i in dense.argsort()[::-1][:k]]
        else:  # hybrid: each list votes 1 / (60 + rank)
            fused = np.zeros(len(self.passages))
            for scores in (sparse, dense):
                for rank, i in enumerate(scores.argsort()[::-1]):
                    fused[i] += 1.0 / (RRF_K + rank + 1)
            ranked = [(i, float(fused[i])) for i in fused.argsort()[::-1][:k]]
        return [Passage(self.passages[i].page, self.passages[i].text, round(score, 4)) for i, score in ranked]


@lru_cache(maxsize=1)
def load_manual(path: Path = MANUAL_JSON, dense: bool = True) -> Manual:
    return Manual(json.loads(Path(path).read_text())["pages"], dense=dense)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--extract":
        pages = extract(Path(sys.argv[2]))
        print(f"Extracted {len(pages)} pages ({pages[0]['page']} to {pages[-1]['page']}) to {MANUAL_JSON}")
    else:
        for p in load_manual().search(" ".join(sys.argv[1:]) or "compressor blade damage"):
            print(f"[{p.citation()}] score {p.score}\n{p.text[:400]}\n")

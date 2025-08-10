from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import List, Tuple, Dict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class DocumentChunk:
    text: str
    source_path: str
    chunk_id: int

    @property
    def source(self) -> str:
        filename = os.path.basename(self.source_path)
        return f"{filename}#chunk-{self.chunk_id}"


class SoilRAG:
    def __init__(self, data_dir: str | None = None):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.data_dir = data_dir or os.path.join(base_dir, "data")
        self.vectorizer: TfidfVectorizer | None = None
        self.doc_matrix: np.ndarray | None = None
        self.corpus: List[DocumentChunk] = []
        self.refresh_index()

    def refresh_index(self) -> None:
        self.corpus = self._load_corpus(self.data_dir)
        texts = [c.text for c in self.corpus]
        if not texts:
            # Create a tiny fallback corpus to avoid runtime errors
            self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            self.doc_matrix = self.vectorizer.fit_transform(["No knowledge base found. Add markdown files to data/ directory."])
            return
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_df=0.9,
        )
        self.doc_matrix = self.vectorizer.fit_transform(texts)

    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[float, DocumentChunk]]:
        if not query.strip():
            return []
        if self.vectorizer is None or self.doc_matrix is None:
            return []
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.doc_matrix)[0]
        idxs = np.argsort(-sims)[:top_k]
        return [(float(sims[i]), self.corpus[i]) for i in idxs]

    def answer(self, query: str, top_k: int = 5, max_sentences: int = 6) -> Dict[str, object]:
        hits = self.retrieve(query, top_k=top_k)
        if not hits:
            return {
                "answer": "I could not find relevant information. Try rephrasing your question or add more notes in the data/ folder.",
                "sources": [],
                "chunks": [],
            }
        # Extractive composition: select high-scoring sentences containing query terms
        query_terms = _extract_terms(query)
        candidate_sentences: List[Tuple[float, str, str]] = []  # (score, sentence, source)
        for score, chunk in hits:
            for sent in _split_sentences(chunk.text):
                sent_score = _sentence_score(sent, query_terms)
                if sent_score > 0:
                    candidate_sentences.append((sent_score + score, sent.strip(), chunk.source))
        if not candidate_sentences:
            # Fallback to top chunks
            candidate_sentences = []
            for score, chunk in hits:
                for sent in _split_sentences(chunk.text):
                    if len(sent.strip()) > 20:
                        candidate_sentences.append((score, sent.strip(), chunk.source))
        # Deduplicate and select best
        seen = set()
        selected: List[Tuple[float, str, str]] = []
        for s in sorted(candidate_sentences, key=lambda x: -x[0]):
            if s[1] in seen:
                continue
            selected.append(s)
            seen.add(s[1])
            if len(selected) >= max_sentences:
                break
        answer_text = _cohere_sentences([s[1] for s in selected])
        # Collect unique sources from hits
        sources = []
        seen_src = set()
        for _, chunk in hits:
            src_file = os.path.basename(chunk.source_path)
            if src_file not in seen_src:
                sources.append(src_file)
                seen_src.add(src_file)
        return {
            "answer": answer_text,
            "sources": sources,
            "chunks": [{"source": h[1].source, "text": h[1].text} for h in hits],
        }

    @staticmethod
    def _read_markdown(path: str) -> str:
        try:
            with open(path, "r", encoding="utf-8") as f:
                return f.read()
        except Exception:
            return ""

    def _load_corpus(self, directory: str) -> List[DocumentChunk]:
        if not os.path.isdir(directory):
            os.makedirs(directory, exist_ok=True)
        md_files = [
            os.path.join(directory, f)
            for f in os.listdir(directory)
            if f.lower().endswith(".md")
        ]
        chunks: List[DocumentChunk] = []
        for path in sorted(md_files):
            text = self._read_markdown(path)
            for idx, chunk_text in enumerate(_chunk_text(text)):
                clean = _normalize_whitespace(chunk_text)
                if clean:
                    chunks.append(DocumentChunk(text=clean, source_path=path, chunk_id=idx))
        return chunks


def _chunk_text(text: str, max_chars: int = 800, overlap: int = 120) -> List[str]:
    # Split by paragraphs first
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs:
        return []
    chunks: List[str] = []
    current = ""
    for p in paragraphs:
        if len(current) + len(p) + 2 <= max_chars:
            current = (current + "\n\n" + p).strip()
        else:
            if current:
                chunks.append(current)
                # start next chunk with overlap from end of previous
                if overlap > 0 and len(current) > overlap:
                    start = max(0, len(current) - overlap)
                    current = current[start:] + "\n\n" + p
                else:
                    current = p
            else:
                # paragraph itself is too large; hard-split
                for i in range(0, len(p), max_chars):
                    chunks.append(p[i : i + max_chars])
                current = ""
    if current:
        chunks.append(current)
    return chunks


def _split_sentences(text: str) -> List[str]:
    # Simple sentence splitter that handles bullet points and headings
    text = text.replace("\n- ", ". ")
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _extract_terms(query: str) -> List[str]:
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9_-]+", query.lower())
    # de-duplicate but preserve order
    seen = set()
    terms = []
    for t in tokens:
        if t not in seen:
            terms.append(t)
            seen.add(t)
    return terms


def _sentence_score(sentence: str, terms: List[str]) -> float:
    sentence_l = sentence.lower()
    return float(sum(1.0 for t in terms if t in sentence_l))


def _cohere_sentences(sentences: List[str]) -> str:
    if not sentences:
        return ""
    # Merge and lightly clean repetitive whitespace
    text = " ".join(sentences)
    text = re.sub(r"\s+", " ", text).strip()
    return text
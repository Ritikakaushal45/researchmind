"""Research tools: search, scraping, credibility scoring, chunking and hybrid retrieval."""
import re
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

import numpy as np
import requests
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from config import EMBED_MODEL

try:
    import trafilatura
except ImportError:
    trafilatura = None

HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36"}
BLOCKED = ("youtube.com", "facebook.com", "instagram.com", "pinterest.com", "tiktok.com", "reddit.com", "quora.com")
HIGH_TRUST = ("nature.com", "sciencedirect.com", "ncbi.nlm.nih.gov", "nih.gov", "ieee.org", "springer.com",
              "who.int", "arxiv.org", "acm.org", "wiley.com", "jamanetwork.com", "thelancet.com",
              "science.org", "mit.edu", "stanford.edu", "oecd.org", "worldbank.org", "britannica.com")
LOW_TRUST = ("blogspot.", "wordpress.", "medium.com", "substack.com", "wixsite.", "weebly.", "tumblr.")


# ------------------------------------------------------------ search and scrape
def search_sources(topic: str, per_query: int = 10) -> list[dict]:
    """Several query variations, merged and de-duplicated. Retries once per query."""
    from ddgs import DDGS

    queries = [topic, f"{topic} research review", f"{topic} applications challenges",
               f"{topic} case study statistics"]
    results, seen = [], set()
    for q in queries:
        raw = []
        for attempt in range(2):
            try:
                with DDGS() as ddgs:
                    raw = list(ddgs.text(q, max_results=per_query))
                break
            except Exception:
                time.sleep(1.0)
        for r in raw:
            url = r.get("href", "")
            if not url or url in seen or any(b in url for b in BLOCKED):
                continue
            seen.add(url)
            results.append({"title": (r.get("title") or url).strip(), "url": url,
                            "snippet": (r.get("body") or "").strip()})
    return results


def scrape_url(url: str, limit: int = 9000) -> str:
    try:
        resp = requests.get(url, timeout=8, headers=HEADERS)
        resp.raise_for_status()
        text = trafilatura.extract(resp.text) if trafilatura else ""
        if not text:
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
                tag.decompose()
            text = soup.get_text(" ", strip=True)
        return re.sub(r"\s+", " ", text or "")[:limit]
    except Exception:
        return ""


def scrape_many(urls: list[str], limit: int = 9000) -> list[str]:
    if not urls:
        return []
    with ThreadPoolExecutor(max_workers=min(len(urls), 12)) as pool:
        return list(pool.map(lambda u: scrape_url(u, limit), urls))


# ------------------------------------------------------------ credibility
def credibility_score(url: str, text_len: int) -> int:
    """Transparent 0-100 heuristic: domain type, HTTPS, known publishers, content depth."""
    host = urlparse(url).netloc.lower()
    score = 50
    if url.startswith("https://"):
        score += 5
    if host.endswith(".gov") or ".gov." in host or host.endswith(".edu") or ".ac." in host or ".edu." in host:
        score += 25
    elif host.endswith(".org"):
        score += 10
    if any(d in host for d in HIGH_TRUST):
        score += 15
    if "wikipedia.org" in host:
        score += 5
    if any(d in host for d in LOW_TRUST):
        score -= 20
    score += min(text_len // 600, 10)
    return max(0, min(100, score))


def rank_sources(found: list[dict], pages: list[str], keep: int, min_score: int = 0) -> list[dict]:
    ranked = []
    for s, page in zip(found, pages):
        text = page if len(page) > 300 else s["snippet"]
        if len(text) < 60:
            continue
        ranked.append({**s, "text": text, "score": credibility_score(s["url"], len(text))})
    ranked.sort(key=lambda s: s["score"], reverse=True)
    passed = [s for s in ranked if s["score"] >= min_score]
    if len(passed) < 3:          # never starve the writer
        passed = ranked[:3]
    return passed[:keep]


# ------------------------------------------------------------ retrieval
def make_chunks(sources: list[dict], size: int = 650, overlap: int = 90) -> list[dict]:
    chunks = []
    for i, s in enumerate(sources, start=1):
        text, pos = s["text"], 0
        while pos < len(text):
            piece = text[pos:pos + size].strip()
            if len(piece) > 80:
                chunks.append({"source": i, "text": piece, "score": s["score"]})
            pos += size - overlap
    return chunks


class Retriever:
    """Modes: none (baseline), tfidf, embed (Ollama nomic-embed-text), hybrid (both).
    Scores are weighted by source credibility. Falls back to TF-IDF if embeddings are unavailable."""

    def __init__(self, chunks: list[dict], mode: str = "hybrid", embed_model: str = EMBED_MODEL):
        self.chunks, self.mode, self.note = chunks, mode, ""
        self.vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vec.fit_transform([c["text"] for c in chunks]) if chunks else None
        self.cred = np.array([0.7 + 0.3 * c["score"] / 100 for c in chunks]) if chunks else np.array([])
        self.emb = self.embedder = None
        if mode in ("embed", "hybrid") and chunks:
            try:
                from langchain_ollama import OllamaEmbeddings
                self.embedder = OllamaEmbeddings(model=embed_model)
                m = np.array(self.embedder.embed_documents([c["text"] for c in chunks]), dtype=float)
                self.emb = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-9)
            except Exception:
                self.mode, self.note = "tfidf", f"Embeddings unavailable (run: ollama pull {embed_model}). Using TF-IDF."

    def _scores(self, query: str) -> np.ndarray:
        n = len(self.chunks)
        if self.mode == "none":
            return np.linspace(1, 0, n)               # baseline: document order, ignores the query
        tf = linear_kernel(self.vec.transform([query]), self.matrix).ravel()
        if self.mode == "tfidf" or self.emb is None:
            s = tf / (tf.max() + 1e-9)
        else:
            q = np.array(self.embedder.embed_query(query), dtype=float)
            q /= (np.linalg.norm(q) + 1e-9)
            em = self.emb @ q
            em = (em - em.min()) / (em.max() - em.min() + 1e-9)
            s = em if self.mode == "embed" else 0.5 * em + 0.5 * tf / (tf.max() + 1e-9)
        return s * self.cred

    def top(self, query: str, k: int = 3, exclude: set | None = None, max_chars: int = 1700):
        """Return (context_text, chunk_ids). Chunks in `exclude` are skipped to avoid repetition."""
        if not self.chunks:
            return "", []
        exclude = exclude or set()
        ids, used, out = [], 0, []
        for idx in self._scores(query).argsort()[::-1]:
            if int(idx) in exclude:
                continue
            c = self.chunks[int(idx)]
            block = f"[{c['source']}] {c['text']}"
            if used + len(block) > max_chars and ids:
                break
            ids.append(int(idx)); out.append(block); used += len(block)
            if len(ids) >= k:
                break
        return "\n\n".join(out), ids

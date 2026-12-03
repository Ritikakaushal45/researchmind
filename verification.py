"""Evidence extraction, sentence-level verification and report metrics."""
import re
from collections import Counter

from sklearn.metrics.pairwise import linear_kernel

CITE_RE = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")
NUM_RE = re.compile(r"\d[\d,]*\.?\d*%?")
FACT_WORDS = re.compile(r"\b(found|show|shows|showed|report|reports|reported|study|studies|according|increase|"
                        r"decrease|improve|improved|reduce|reduced|significant|percent|results?)\b", re.I)


def split_sentences(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"(?<=[.!?])\s+", text.strip()) if len(p.strip()) > 2]


def words(text: str) -> int:
    return len(text.split())


# ------------------------------------------------------------ evidence extraction
def extract_facts(retriever, topic: str, n: int = 12) -> list[dict]:
    """Rule-based evidence extraction: sentences with numbers or finding-verbs, ranked by topic relevance."""
    cands = []
    for c in retriever.chunks:
        for s in split_sentences(c["text"]):
            if 40 <= len(s) <= 260 and (re.search(r"\d", s) or FACT_WORDS.search(s)):
                cands.append({"text": s, "source": c["source"]})
    if not cands:
        return []
    sims = linear_kernel(retriever.vec.transform([topic]), retriever.vec.transform([c["text"] for c in cands])).ravel()
    out, seen = [], set()
    for i in sims.argsort()[::-1]:
        key = cands[i]["text"][:60].lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(cands[i])
        if len(out) >= n:
            break
    return out


# ------------------------------------------------------------ verification
class Verifier:
    """Checks every sentence against the chunks that were given to the writer.
    supported: lexical similarity >= 0.18 | weak: >= 0.08 | unsupported: lower, or contains a number
    that does not appear in the evidence."""

    def __init__(self, retriever, support=0.18, weak=0.08):
        self.r, self.support, self.weak = retriever, support, weak

    def verify_paragraph(self, text: str, ids: list[int], strict: bool = False):
        sents = split_sentences(text)
        if not ids or not sents:
            return text, [{"sentence": s, "similarity": 0.0, "status": "unsupported", "bad_numbers": ""} for s in sents]
        allowed = self.r.matrix[ids]
        evidence = " ".join(self.r.chunks[i]["text"] for i in ids)
        rows = []
        for s in sents:
            plain = CITE_RE.sub("", s)
            sim = float(linear_kernel(self.r.vec.transform([plain]), allowed).max())
            bad = [n for n in NUM_RE.findall(plain) if len(re.sub(r"\D", "", n)) >= 2 and n.rstrip(".,") not in evidence]
            status = "unsupported" if bad else "supported" if sim >= self.support else "weak" if sim >= self.weak else "unsupported"
            rows.append({"sentence": s, "similarity": round(sim, 3), "status": status, "bad_numbers": ", ".join(bad)})
        if strict:
            kept = [r["sentence"] for r in rows if r["status"] != "unsupported"]
            if len(kept) >= 2:
                text = " ".join(kept)
        return text, rows


# ------------------------------------------------------------ metrics
def report_metrics(paragraphs: list[str], sources: list[dict], rows: list[dict], seconds: float) -> dict:
    full = " ".join(paragraphs)
    wc = words(full)
    toks = re.findall(r"[a-z']+", full.lower())
    tri = list(zip(toks, toks[1:], toks[2:]))
    repetition = 1 - len(set(tri)) / len(tri) if tri else 0.0
    cited = set(int(n) for m in CITE_RE.findall(full) for n in re.findall(r"\d+", m))
    total_s = max(1, len(rows))
    sup = sum(r["status"] == "supported" for r in rows)
    weak = sum(r["status"] == "weak" for r in rows)
    return {
        "words": wc,
        "paragraphs": len(paragraphs),
        "seconds": round(seconds, 1),
        "words_per_sec": round(wc / seconds, 2) if seconds else 0.0,
        "support_rate": round(100 * sup / total_s, 1),
        "weak_rate": round(100 * weak / total_s, 1),
        "unsupported_sentences": total_s - sup - weak,
        "citation_coverage": round(100 * sum(bool(CITE_RE.search(p)) for p in paragraphs) / max(1, len(paragraphs)), 1),
        "sources_cited": len(cited),
        "avg_source_score": round(sum(s["score"] for s in sources) / max(1, len(sources)), 1),
        "repetition": round(100 * repetition, 1),
        "lexical_diversity": round(len(set(toks)) / max(1, len(toks)), 3),
    }

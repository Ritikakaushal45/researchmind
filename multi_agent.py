"""Multi-agent architecture: Researcher, Planner, Retriever, Writer, Verifier and Editor, run by an Orchestrator."""
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict

from config import WORDS_PER_PARAGRAPH
from pipeline import plan_sections
from report_builder import clean_text
from tools import Retriever, make_chunks, rank_sources, scrape_many, search_sources
from verification import Verifier, extract_facts, report_metrics, words


@dataclass
class Config:
    topic: str
    model: str = "llama3.2:1b"
    level: str = "Standard"
    n_sources: int = 6
    retrieval: str = "hybrid"      # none | tfidf | embed | hybrid
    min_score: int = 0             # credibility filter
    verify: bool = True
    strict: bool = False           # remove unsupported sentences
    use_facts: bool = True
    parallel: bool = True
    workers: int = 3


class Trace:
    def __init__(self):
        self.rows = []

    def add(self, agent: str, message: str, seconds: float = 0.0):
        self.rows.append({"agent": agent, "action": message, "seconds": round(seconds, 2)})


# --------------------------------------------------------------------- agents
class ResearcherAgent:
    name = "Researcher"

    @staticmethod
    def fetch(topic: str):
        found = search_sources(topic)
        pages = scrape_many([s["url"] for s in found]) if found else []
        return found, pages


class WriterAgent:
    name = "Writer"
    PREAMBLE = re.compile(r"^(here is|here's|sure|certainly|paragraph|note)\b.*?[:\n]", re.I)

    @classmethod
    def clean(cls, text: str) -> str:
        text = clean_text(text)
        text = cls.PREAMBLE.sub("", text, count=1).strip()
        text = " ".join(text.split())
        if text and text[-1] not in ".!?]":                # drop a sentence cut off by the token limit
            cut = max(text.rfind(". "), text.rfind("? "), text.rfind("! "))
            if cut > len(text) * 0.4:
                text = text[:cut + 1]
        return text

    @classmethod
    def write(cls, chain, inputs: dict) -> str:
        text = cls.clean(chain.invoke(inputs))
        if words(text) < 70:                                # too short: ask once more for a longer paragraph
            retry = cls.clean(chain.invoke({**inputs, "instruction": inputs["instruction"] + ". Write at least 130 words"}))
            if words(retry) > words(text):
                text = retry
        return text


class EditorAgent:
    name = "Editor"

    @staticmethod
    def is_duplicate(text: str, kept: list[str]) -> bool:
        a = set(text.lower().split())
        return any(len(a & set(k.lower().split())) / max(1, len(a | set(k.lower().split()))) > 0.8 for k in kept)

    @staticmethod
    def title(chain, topic: str) -> str:
        fallback = f"{clean_text(topic).title()}: A Research Report"
        try:
            t = clean_text(chain.invoke({"topic": topic})).split("\n")[0].strip(" \"'")
        except Exception:
            return fallback
        return t if 3 <= len(t.split()) <= 18 else fallback


# --------------------------------------------------------------- orchestrator
class Orchestrator:
    def run(self, cfg: Config, chains, prefetched=None, on_event=None) -> dict:
        para_chain, title_chain = chains
        emit = on_event or (lambda *a, **k: None)
        trace, timings, t_start = Trace(), {}, time.time()

        # Researcher
        t0 = time.time(); emit("status", "Researcher: searching and reading sources")
        found, pages = prefetched if prefetched else ResearcherAgent.fetch(cfg.topic)
        sources = rank_sources(found, pages, keep=cfg.n_sources, min_score=cfg.min_score)
        if not sources:
            raise RuntimeError("No readable sources found. Check your internet connection or try another topic.")
        timings["Research"] = time.time() - t0
        trace.add("Researcher", f"{len(found)} pages found, {len(sources)} kept "
                  f"(average credibility {sum(s['score'] for s in sources) / len(sources):.0f}/100)", timings["Research"])
        emit("progress", 12, "Sources ready")

        # Retriever
        t0 = time.time(); emit("status", "Retriever: indexing evidence")
        retriever = Retriever(make_chunks(sources), mode=cfg.retrieval)
        facts = extract_facts(retriever, cfg.topic) if cfg.use_facts else []
        timings["Indexing"] = time.time() - t0
        trace.add("Retriever", f"{len(retriever.chunks)} chunks indexed, mode={retriever.mode}. {retriever.note}".strip(), timings["Indexing"])
        trace.add("Evidence extractor", f"{len(facts)} key facts extracted", 0)
        emit("progress", 20, "Evidence indexed")

        # Planner + build tasks (sequential so each paragraph gets different evidence)
        plan = plan_sections(cfg.level)
        fact_text = "\n".join(f"[{f['source']}] {f['text']}" for f in facts[:6]) or "None"
        used, tasks = set(), []
        for si, sec in enumerate(plan):
            for ai, angle in enumerate(sec["angles"]):
                query = f"{cfg.topic} {sec['name']} {sec['hint']} {angle}"
                ctx, ids = retriever.top(query, k=3, exclude=used)
                used.update(ids)
                if len(used) > 0.8 * len(retriever.chunks):    # evidence pool exhausted: allow reuse
                    used.clear()
                tasks.append({"si": si, "ids": ids, "inputs": {
                    "topic": cfg.topic, "heading": sec["name"], "instruction": angle,
                    "facts": fact_text if sec["name"] in ("Major Research Findings", "Case Studies and Examples",
                                                          "Introduction") else "None",
                    "context": ctx or "No material available.", "words": WORDS_PER_PARAGRAPH}})
        trace.add("Planner", f"{len(plan)} sections, {len(tasks)} paragraphs planned", 0)

        # Writer
        t0 = time.time(); emit("status", f"Writer: writing {len(tasks)} paragraphs")
        results = [None] * len(tasks)

        def snapshot():
            out = [{"heading": s["heading"], "paragraphs": []} for s in plan]
            for t, r in zip(tasks, results):
                if r:
                    out[t["si"]]["paragraphs"].append(r)
            return [s for s in out if s["paragraphs"]]

        def place(i, text):
            results[i] = text
            done = sum(r is not None for r in results)
            emit("progress", 20 + int(65 * done / len(tasks)), f"Paragraph {done} of {len(tasks)} written")
            emit("preview", snapshot())

        if cfg.parallel and cfg.workers > 1:
            with ThreadPoolExecutor(max_workers=cfg.workers) as pool:
                futs = [pool.submit(WriterAgent.write, para_chain, t["inputs"]) for t in tasks]
                try:
                    for i, f in enumerate(futs):
                        place(i, f.result())
                except Exception:
                    for f in futs:
                        f.cancel()
                    raise
        else:
            for i, t in enumerate(tasks):
                place(i, WriterAgent.write(para_chain, t["inputs"]))
        timings["Writing"] = time.time() - t0
        trace.add("Writer", f"{len(tasks)} paragraphs written ({cfg.model})", timings["Writing"])

        # Verifier + Editor (de-duplication)
        t0 = time.time(); emit("status", "Verifier and Editor: checking evidence")
        verifier = Verifier(retriever)
        kept, rows, sections = [], [], [{"heading": s["heading"], "paragraphs": []} for s in plan]
        for t, text in zip(tasks, results):
            if not text or EditorAgent.is_duplicate(text, kept):
                continue
            if cfg.verify:
                text, para_rows = verifier.verify_paragraph(text, t["ids"], strict=cfg.strict)
                for r in para_rows:
                    r["section"] = plan[t["si"]]["name"]
                rows.extend(para_rows)
            kept.append(text)
            sections[t["si"]]["paragraphs"].append(text)
        sections = [{**s, "text": "\n\n".join(s["paragraphs"])} for s in sections if s["paragraphs"]]
        title = EditorAgent.title(title_chain, cfg.topic)
        timings["Verification"] = time.time() - t0
        trace.add("Verifier", f"{len(rows)} sentences checked" if cfg.verify else "skipped", timings["Verification"])
        trace.add("Editor", f"{len(tasks) - len(kept)} duplicate paragraphs removed, title written", 0)

        metrics = report_metrics(kept, sources, rows, time.time() - t_start)
        emit("progress", 100, "Done")
        return {"config": asdict(cfg), "title": title, "sections": sections, "sources": sources, "facts": facts,
                "verification": rows, "metrics": metrics, "trace": trace.rows, "timings": timings,
                "retrieval_note": retriever.note}

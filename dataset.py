"""Week 8: dataset creation. Every run is stored; batch mode builds a dataset from a list of topics."""
import json
import re
from datetime import datetime
from urllib.parse import urlparse

import pandas as pd

from config import DATA_DIR

RUNS = DATA_DIR / "runs.jsonl"
SOURCES = DATA_DIR / "sources.csv"
EXPERIMENTS = DATA_DIR / "experiments.csv"


def _ensure():
    DATA_DIR.mkdir(exist_ok=True)


def save_run(result: dict):
    _ensure()
    stamp = datetime.now().isoformat(timespec="seconds")
    cfg = result["config"]
    record = {"timestamp": stamp, "topic": cfg["topic"], "model": cfg["model"], "level": cfg["level"],
              "retrieval": cfg["retrieval"], "title": result["title"], "metrics": result["metrics"],
              "report": "\n\n".join(f"{s['heading']}\n{s['text']}" for s in result["sections"])}
    with open(RUNS, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    rows = []
    for s in result["sources"]:
        host = urlparse(s["url"]).netloc.lower()
        rows.append({"timestamp": stamp, "topic": cfg["topic"], "url": s["url"], "title": s["title"], "domain": host,
                     "tld": host.rsplit(".", 1)[-1], "https": int(s["url"].startswith("https")),
                     "text_length": len(s["text"]), "credibility_score": s["score"]})
    pd.DataFrame(rows).to_csv(SOURCES, mode="a", header=not SOURCES.exists(), index=False)


def save_experiment(df: pd.DataFrame, kind: str):
    _ensure()
    out = df.copy()
    out.insert(0, "kind", kind)
    out.insert(0, "timestamp", datetime.now().isoformat(timespec="seconds"))
    out.to_csv(EXPERIMENTS, mode="a", header=not EXPERIMENTS.exists(), index=False)


def load_runs() -> pd.DataFrame:
    if not RUNS.exists():
        return pd.DataFrame()
    rows = [json.loads(l) for l in open(RUNS, encoding="utf-8") if l.strip()]
    df = pd.json_normalize(rows)
    df["report_words"] = df["report"].str.split().str.len()
    return df


def load_sources() -> pd.DataFrame:
    return pd.read_csv(SOURCES) if SOURCES.exists() else pd.DataFrame()


def load_experiments() -> pd.DataFrame:
    return pd.read_csv(EXPERIMENTS) if EXPERIMENTS.exists() else pd.DataFrame()


def parse_topics(text: str) -> list[str]:
    return [t.strip() for t in re.split(r"\n+", text) if t.strip()]

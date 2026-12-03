import html
import re
from dataclasses import replace

import pandas as pd
import streamlit as st

import dataset
from agents import build_paragraph_chain, build_title_chain
from config import MODELS, VERSION
from experiments import ABLATIONS, METRIC_COLS, compare_models, run_variants
from multi_agent import Config, Orchestrator, ResearcherAgent
from pipeline import LEVELS, estimate
from report_builder import build_references, clean_text, create_word_report

st.set_page_config(page_title="ResearchMind AI", page_icon="🧠", layout="wide")

# ------------------------------------------------------------------ styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: radial-gradient(circle at 10% 0%, #1e1b4b 0%, #0b1020 45%, #0f172a 100%); color: #f1f5f9; }
.block-container { padding-top: 1.4rem; max-width: 1250px; }
#MainMenu, footer { visibility: hidden; }
.hero { padding: 34px 40px; border-radius: 24px; margin-bottom: 18px;
        background: linear-gradient(120deg, #1d4ed8 0%, #6d28d9 55%, #be185d 100%); box-shadow: 0 20px 50px rgba(79,70,229,.35); }
.hero h1 { color: #fff; font-size: 42px; font-weight: 800; margin: 0 0 6px 0; letter-spacing: -1px; }
.hero p { color: #e0e7ff; font-size: 16px; margin: 0; max-width: 820px; }
.pill { display: inline-block; padding: 4px 12px; margin: 14px 8px 0 0; border-radius: 999px;
        background: rgba(255,255,255,.16); color: #fff; font-size: 12.5px; font-weight: 600; }
.stTextArea textarea { background: #111827 !important; color: #f8fafc !important; border: 1px solid #334155 !important;
        border-radius: 14px !important; font-size: 16px !important; }
.stButton button, .stDownloadButton button { background: linear-gradient(90deg, #2563eb, #7c3aed); color: #fff; border: 0;
        border-radius: 12px; padding: 12px 22px; font-weight: 700; font-size: 16px; width: 100%;
        box-shadow: 0 8px 24px rgba(99,102,241,.35); transition: transform .15s; }
.stButton button:hover, .stDownloadButton button:hover { transform: translateY(-2px); color: #fff; border: 0; }
[data-testid="stMetric"] { background: #111827; border: 1px solid #334155; border-radius: 16px; padding: 14px 18px; }
[data-testid="stMetricLabel"] { color: #94a3b8; }
[data-testid="stSidebar"] { background: #0b1020; border-right: 1px solid #1e293b; }
.stTabs [data-baseweb="tab"] { font-weight: 600; font-size: 15px; }
.paper { background: #fffdf8; color: #1f2937; font-family: Georgia, 'Times New Roman', serif; font-size: 14.5px; line-height: 1.6;
         padding: 34px 38px; border-radius: 14px; box-shadow: 0 18px 40px rgba(0,0,0,.45); max-height: 760px; overflow-y: auto; }
.paper h1 { text-align: center; color: #1e3a8a; font-size: 26px; margin: 0 0 4px 0; }
.paper .sub { text-align: center; color: #6b7280; font-style: italic; font-size: 12.5px; border-bottom: 2px solid #1e3a8a;
              padding-bottom: 10px; margin-bottom: 16px; }
.paper .cols { column-count: 2; column-gap: 40px; column-rule: 1px solid #cbd5e1; text-align: justify; }
.paper h2 { color: #1e3a8a; font-size: 17px; margin: 14px 0 4px 0; break-after: avoid; }
.paper p { margin: 0 0 9px 0; }
.paper .ref { font-size: 12px; text-align: left; word-break: break-all; }
.paper a { color: #1d4ed8; }
@media (max-width: 800px) { .paper .cols { column-count: 1; } }
.src { background: #111827; border: 1px solid #334155; border-radius: 14px; padding: 14px 18px; margin-bottom: 10px; }
.src a { color: #a5b4fc; text-decoration: none; font-weight: 600; }
.src .meta { color: #94a3b8; font-size: 12.5px; word-break: break-all; }
.badge { float: right; padding: 3px 12px; border-radius: 999px; font-size: 12px; font-weight: 700; color: #fff; }
.high { background: #059669; } .mid { background: #d97706; } .low { background: #dc2626; }
.fact { background: #111827; border-left: 4px solid #7c3aed; border-radius: 8px; padding: 10px 14px; margin-bottom: 8px; color: #e2e8f0; }
</style>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="hero">
  <h1>🧠 ResearchMind AI <span style="font-size:15px;opacity:.7">v{VERSION}</span></h1>
  <p>A local multi-agent research system. It searches the web, scores source credibility, retrieves evidence with
     hybrid semantic search, writes a long referenced report, verifies every sentence and exports a Word file.</p>
  <span class="pill">Multi-agent</span><span class="pill">Credibility scoring</span><span class="pill">Embedding retrieval</span>
  <span class="pill">Evidence verification</span><span class="pill">Ablation studies</span><span class="pill">100% local</span>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("⚙️ Settings")
    model = st.selectbox("Model", MODELS, help="1B is fastest. 3B writes better.")
    level = st.select_slider("Report length", options=list(LEVELS.keys()), value="Long")
    est = estimate(level)
    st.caption(f"About {est['paragraphs']} paragraphs, {est['words']:,} words, {est['pages']} pages (two-column landscape).")
    n_sources = st.slider("Sources to use", 3, 12, 8)
    retrieval = st.selectbox("Retrieval", ["hybrid", "embed", "tfidf"], help="hybrid = embeddings + TF-IDF")
    min_score = st.slider("Minimum source credibility", 0, 80, 0)
    verify = st.toggle("Verify every sentence", value=True)
    strict = st.toggle("Remove unsupported sentences", value=False)
    parallel = st.toggle("Fast parallel writing", value=True,
                         help="Start Ollama with OLLAMA_NUM_PARALLEL=3 for a real speedup.")
    workers = st.slider("Parallel workers", 1, 4, 3)
    st.markdown("---")
    st.caption("ResearchMind - M.Tech Data Science Project")


@st.cache_resource
def get_chains(name: str):
    return build_paragraph_chain(name), build_title_chain(name)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_fetch(topic: str):
    return ResearcherAgent.fetch(topic)


def paper_html(title, sections, sources=None):
    parts = [f"<h1>{html.escape(title)}</h1><div class='sub'>ResearchMind AI Research Report</div><div class='cols'>"]
    for s in sections:
        parts.append(f"<h2>{html.escape(s['heading'])}</h2>")
        parts += [f"<p>{html.escape(clean_text(p))}</p>" for p in s["paragraphs"]]
    if sources:
        parts.append("<h2>References</h2>")
        for i, s in enumerate(sources, start=1):
            u = html.escape(s["url"])
            parts.append(f"<p class='ref'>[{i}] {html.escape(clean_text(s['title']))}. Available at: "
                         f"<a href='{u}' target='_blank'>{u}</a></p>")
    parts.append("</div>")
    return f"<div class='paper'>{''.join(parts)}</div>"


def friendly(e: Exception, mdl: str) -> str:
    msg = str(e)
    if "connect" in msg.lower() or "refused" in msg.lower():
        return f"Cannot reach Ollama. Start it with 'ollama serve' and run 'ollama pull {mdl}'."
    return msg


def base_config(topic: str, **over) -> Config:
    return Config(topic=topic, model=model, level=level, n_sources=n_sources, retrieval=retrieval, min_score=min_score,
                  verify=verify, strict=strict, parallel=parallel, workers=workers, **over)


tab_gen, tab_cmp, tab_exp, tab_data, tab_arch = st.tabs(
    ["🚀 Generate", "⚖️ Model comparison", "🧪 Experiments", "🗂️ Dataset", "🏗️ Architecture"])

# ================================================================== GENERATE
with tab_gen:
    topic = st.text_area("🔍 Research topic", height=90, placeholder="Example: Agentic AI in healthcare", key="topic_in")
    go = st.button("🚀 Generate Research Report", key="go")

    if go:
        if not topic.strip():
            st.warning("Please enter a research topic first.")
        else:
            topic_c = topic.strip()
            try:
                progress = st.progress(0, text="Starting...")
                live = st.empty()
                with st.status("Agents are working...", expanded=True) as status:
                    def on_event(kind, *a):
                        if kind == "status":
                            status.update(label=a[0]); status.write(a[0])
                        elif kind == "progress":
                            progress.progress(min(int(a[0]), 100), text=a[1])
                        elif kind == "preview":
                            live.markdown(paper_html(topic_c, a[0]), unsafe_allow_html=True)

                    status.update(label="Researcher: searching and reading sources")
                    prefetched = cached_fetch(topic_c)
                    if not prefetched[0]:
                        raise RuntimeError("No search results. Check your internet connection and try again.")
                    result = Orchestrator().run(base_config(topic_c), get_chains(model), prefetched, on_event)
                    status.update(label="Report ready", state="complete", expanded=False)
                live.empty()
                dataset.save_run(result)
                st.session_state["result"] = result
            except Exception as e:
                st.error(friendly(e, model))

    result = st.session_state.get("result")
    if result:
        m, title, secs, sources = result["metrics"], result["title"], result["sections"], result["sources"]
        c = st.columns(5)
        c[0].metric("Words", f"{m['words']:,}")
        c[1].metric("Paragraphs", m["paragraphs"])
        c[2].metric("Sources", len(sources))
        c[3].metric("Evidence support", f"{m['support_rate']}%")
        c[4].metric("Total time", f"{m['seconds']:.0f}s")
        if result.get("retrieval_note"):
            st.info(result["retrieval_note"])

        st.write("")
        safe = re.sub(r"[^A-Za-z0-9]+", "_", result["config"]["topic"])[:40].strip("_") or "report"
        st.download_button("⬇️ Download Word Report (.docx)", data=create_word_report(title, secs, sources, m),
                           file_name=f"{safe}.docx", key="dl",
                           mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        st.write("")

        t1, t2, t3, t4, t5 = st.tabs(["📄 Report", "🔗 Sources", "🔎 Evidence and verification", "🤖 Agent trace", "⏱️ Performance"])
        with t1:
            st.markdown(paper_html(title, secs, sources), unsafe_allow_html=True)
        with t2:
            for i, s in enumerate(sources, start=1):
                cls = "high" if s["score"] >= 75 else "mid" if s["score"] >= 60 else "low"
                st.markdown(f"<div class='src'><span class='badge {cls}'>{s['score']}/100</span>"
                            f"<a href='{html.escape(s['url'])}' target='_blank'>[{i}] {html.escape(s['title'])}</a>"
                            f"<div class='meta'>{html.escape(s['url'])}</div></div>", unsafe_allow_html=True)
        with t3:
            st.subheader("Key facts extracted from sources")
            for f in result["facts"]:
                st.markdown(f"<div class='fact'>[{f['source']}] {html.escape(f['text'])}</div>", unsafe_allow_html=True)
            rows = result["verification"]
            if rows:
                st.subheader("Sentence verification")
                df = pd.DataFrame(rows)[["section", "status", "similarity", "bad_numbers", "sentence"]]
                counts = df["status"].value_counts()
                st.bar_chart(counts)
                flt = st.multiselect("Show", ["supported", "weak", "unsupported"], default=["weak", "unsupported"], key="flt")
                st.dataframe(df[df["status"].isin(flt)], use_container_width=True, hide_index=True)
            else:
                st.info("Verification was turned off for this run.")
        with t4:
            st.dataframe(pd.DataFrame(result["trace"]), use_container_width=True, hide_index=True)
        with t5:
            st.bar_chart(pd.Series(result["timings"]))
            st.json(m)

# ================================================================== MODEL COMPARISON
with tab_cmp:
    st.subheader("Compare models on identical evidence")
    st.caption("Every model receives the same sources, retrieval and settings, so differences come from the model only.")
    cmp_topic = st.text_input("Topic", key="cmp_topic", placeholder="Agentic AI in healthcare")
    models_sel = st.multiselect("Models", MODELS, default=MODELS, key="cmp_models")
    extra = st.text_input("Extra Ollama model names (comma separated)", key="cmp_extra", placeholder="qwen2.5:3b, phi3.5")
    if st.button("Run comparison", key="cmp_go"):
        names = models_sel + [x.strip() for x in extra.split(",") if x.strip()]
        if not cmp_topic.strip() or not names:
            st.warning("Enter a topic and choose at least one model.")
        else:
            try:
                bar = st.progress(0, text="Fetching sources...")
                pre = cached_fetch(cmp_topic.strip())
                base = replace(base_config(cmp_topic.strip()), level="Quick test", verify=True)
                df = compare_models(base, names, get_chains, pre,
                                    on_step=lambda i, n, nm: bar.progress(int(100 * i / n), text=f"Running {nm}"))
                bar.progress(100, text="Done")
                dataset.save_experiment(df, "model_comparison")
                st.session_state["cmp_df"] = df
            except Exception as e:
                st.error(friendly(e, model))
    if "cmp_df" in st.session_state:
        df = st.session_state["cmp_df"]
        st.dataframe(df, use_container_width=True, hide_index=True)
        k1, k2 = st.columns(2)
        with k1:
            st.caption("Evidence support rate (%)"); st.bar_chart(df.set_index("model")["support_rate"])
        with k2:
            st.caption("Speed (words per second)"); st.bar_chart(df.set_index("model")["words_per_sec"])
        st.download_button("Download results (CSV)", df.to_csv(index=False), "model_comparison.csv", "text/csv", key="cmp_dl")

# ================================================================== EXPERIMENTS
with tab_exp:
    st.subheader("Ablation study")
    st.caption("Each row adds one component. All variants use the same fetched sources and model, "
               "and support rate is measured for every variant.")
    exp_topic = st.text_input("Topic", key="exp_topic", placeholder="Agentic AI in healthcare")
    chosen = st.multiselect("Variants", list(ABLATIONS.keys()), default=list(ABLATIONS.keys()), key="exp_vars")
    if st.button("Run ablation", key="exp_go"):
        if not exp_topic.strip() or not chosen:
            st.warning("Enter a topic and choose at least one variant.")
        else:
            try:
                bar = st.progress(0, text="Fetching sources...")
                pre = cached_fetch(exp_topic.strip())
                base = replace(base_config(exp_topic.strip()), level="Quick test", n_sources=n_sources)
                df = run_variants(base, {k: ABLATIONS[k] for k in chosen}, get_chains, pre,
                                  on_step=lambda i, n, nm: bar.progress(int(100 * i / n), text=f"Running {nm}"))
                bar.progress(100, text="Done")
                dataset.save_experiment(df, "ablation")
                st.session_state["exp_df"] = df
            except Exception as e:
                st.error(friendly(e, model))
    if "exp_df" in st.session_state:
        df = st.session_state["exp_df"]
        st.dataframe(df, use_container_width=True, hide_index=True)
        metric = st.selectbox("Chart metric", METRIC_COLS, index=3, key="exp_metric")
        st.bar_chart(df.set_index("variant")[metric])
        st.download_button("Download results (CSV)", df.to_csv(index=False), "ablation.csv", "text/csv", key="exp_dl")

# ================================================================== DATASET
with tab_data:
    st.subheader("Research dataset")
    runs, srcs, exps = dataset.load_runs(), dataset.load_sources(), dataset.load_experiments()
    d = st.columns(3)
    d[0].metric("Reports", len(runs)); d[1].metric("Labelled sources", len(srcs)); d[2].metric("Experiment rows", len(exps))

    st.markdown("**Build a dataset from many topics** (one topic per line, uses the Quick test length)")
    topics_text = st.text_area("Topics", height=120, key="batch_topics",
                               placeholder="Agentic AI in healthcare\nQuantum computing in finance\nBlockchain in supply chains")
    if st.button("Build dataset", key="batch_go"):
        topics = dataset.parse_topics(topics_text)
        if not topics:
            st.warning("Enter at least one topic.")
        else:
            try:
                bar = st.progress(0, text="Starting...")
                for i, t in enumerate(topics):
                    bar.progress(int(100 * i / len(topics)), text=f"Topic {i + 1} of {len(topics)}: {t}")
                    res = Orchestrator().run(replace(base_config(t), level="Quick test"), get_chains(model), cached_fetch(t))
                    dataset.save_run(res)
                bar.progress(100, text="Dataset updated")
                st.rerun()
            except Exception as e:
                st.error(friendly(e, model))

    for label, df, fname in (("Reports", runs.drop(columns=["report"], errors="ignore"), "runs.csv"),
                             ("Sources with credibility labels", srcs, "sources.csv"),
                             ("Experiments", exps, "experiments.csv")):
        if len(df):
            with st.expander(label, expanded=False):
                st.dataframe(df, use_container_width=True, hide_index=True)
                st.download_button(f"Download {fname}", df.to_csv(index=False), fname, "text/csv", key=f"dl_{fname}")

# ================================================================== ARCHITECTURE
with tab_arch:
    st.subheader("System architecture")
    st.graphviz_chart("""
    digraph G { rankdir=LR; bgcolor="transparent"; node [shape=box, style="rounded,filled", fillcolor="#312e81",
      fontcolor="white", color="#6366f1", fontname="Helvetica"]; edge [color="#94a3b8"];
      Topic -> Researcher -> Retriever -> Planner -> Writer -> Verifier -> Editor -> Word;
      Researcher -> Credibility; Credibility -> Retriever; Retriever -> Facts; Facts -> Writer;
      Editor -> Dataset; Dataset -> Experiments; }
    """)
    st.markdown("""
| Week | Component | Where |
|---|---|---|
| 1-2 | Stable app: caching, retries, error handling | app.py, tools.py |
| 3 | Source credibility scoring | tools.py |
| 4 | Embeddings and hybrid semantic retrieval | tools.py |
| 5 | Evidence extraction and verification | verification.py |
| 6-7 | Multi-agent architecture | multi_agent.py |
| 8 | Dataset creation | dataset.py |
| 9 | Model comparison | experiments.py |
| 10 | Experiments and ablation | experiments.py |
| 11 | Professional UI | app.py |
""")

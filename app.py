import os
import time
import json
import re
import hashlib
import pickle
import shutil
from pathlib import Path
from datetime import datetime

from dotenv import load_dotenv
load_dotenv(dotenv_path=Path(".env"), override=True, encoding="utf-8")

import streamlit as st
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.document_loaders import PyPDFLoader
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable
import docx

# ── CONFIGURATION ─────────────────────────────────────────────────────────────
GROQ_API_KEY       = os.getenv("GROQ_API_KEY", "")
TAVILY_API_KEY     = os.getenv("TAVILY_API_KEY", "")
LLM_MODEL          = "llama-3.1-8b-instant"
LLM_TEMPERATURE    = 0.1
LLM_MAX_TOKENS     = 1024
EMBED_MODEL        = "BAAI/bge-small-en-v1.5"
CHUNK_SIZE         = 512
CHUNK_OVERLAP      = 64
TOP_K              = 5
KNOWLEDGE_BASE_DIR = Path("knowledge_base")
OUTPUTS_DIR        = Path("outputs")
FAISS_INDEX_DIR    = Path("app/core/indexes")
REGISTRY_PATH      = KNOWLEDGE_BASE_DIR / "registry.json"

for d in [KNOWLEDGE_BASE_DIR, OUTPUTS_DIR, FAISS_INDEX_DIR]:
    d.mkdir(parents=True, exist_ok=True)

os.environ["TAVILY_API_KEY"] = TAVILY_API_KEY

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Agentic RAG Assistant",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── SESSION STATE ─────────────────────────────────────────────────────────────
if "chat_history"   not in st.session_state: st.session_state.chat_history  = []
if "query_cache"    not in st.session_state: st.session_state.query_cache   = {}
if "explain_mode"   not in st.session_state: st.session_state.explain_mode  = False
if "selected_docs"  not in st.session_state: st.session_state.selected_docs = []

# ── CACHED RESOURCES ──────────────────────────────────────────────────────────
@st.cache_resource
def get_llm():
    return ChatGroq(api_key=GROQ_API_KEY, model_name=LLM_MODEL,
                    temperature=LLM_TEMPERATURE, max_tokens=LLM_MAX_TOKENS)

@st.cache_resource
def get_embed_model():
    return SentenceTransformer(EMBED_MODEL)

@st.cache_resource
def get_tavily():
    return TavilySearchResults(k=5)

llm      = get_llm()
embedder = get_embed_model()
tavily   = get_tavily()

# ── REGISTRY ──────────────────────────────────────────────────────────────────
def load_registry():
    if REGISTRY_PATH.exists():
        return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    return {}

def save_registry(registry):
    REGISTRY_PATH.write_text(json.dumps(registry, indent=2), encoding="utf-8")

def get_file_hash(file_path):
    h = hashlib.md5()
    with open(file_path, "rb") as f: h.update(f.read())
    return h.hexdigest()

def is_duplicate(file_path):
    registry = load_registry()
    new_hash  = get_file_hash(file_path)
    for name, h in registry.items():
        if h == new_hash: return True, name
    return False, None

def register_document(file_path):
    registry = load_registry()
    registry[Path(file_path).name] = get_file_hash(file_path)
    save_registry(registry)

# ── FAISS ─────────────────────────────────────────────────────────────────────
def get_index_path(doc_name):
    return FAISS_INDEX_DIR / Path(doc_name).stem

def index_exists(doc_name):
    p = get_index_path(doc_name)
    return (p / "index.faiss").exists() and (p / "chunks.pkl").exists()

def build_faiss_index(chunks, doc_name):
    ip = get_index_path(doc_name)
    ip.mkdir(parents=True, exist_ok=True)
    texts   = [c.page_content for c in chunks]
    vectors = np.array(embedder.encode(texts, show_progress_bar=False), dtype="float32")
    index   = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(ip / "index.faiss"))
    with open(ip / "chunks.pkl", "wb") as f:
        pickle.dump([{"text": c.page_content, "metadata": c.metadata} for c in chunks], f)

def load_faiss_index(doc_name):
    ip = get_index_path(doc_name)
    if not index_exists(doc_name): return None, None
    index = faiss.read_index(str(ip / "index.faiss"))
    with open(ip / "chunks.pkl", "rb") as f: chunk_data = pickle.load(f)
    return index, chunk_data

def retrieve_chunks(query, doc_name, top_k=TOP_K):
    index, chunk_data = load_faiss_index(doc_name)
    if index is None: return []
    qv = np.array(embedder.encode([query]), dtype="float32")
    distances, indices = index.search(qv, top_k)
    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx == -1: continue
        c = chunk_data[idx]
        results.append({"text": c["text"], "metadata": c["metadata"], "score": float(dist)})
    return results

# ── DOCUMENT LOADERS ──────────────────────────────────────────────────────────
def load_document(file_path):
    ext    = Path(file_path).suffix.lower()
    source = Path(file_path).name
    if ext == ".pdf":
        pages = PyPDFLoader(str(file_path)).load()
        for p in pages: p.metadata["source"] = source
        return pages
    elif ext == ".docx":
        import docx as dx
        doc = dx.Document(str(file_path))
        return [Document(page_content=p.text.strip(), metadata={"source": source, "paragraph": i})
                for i, p in enumerate(doc.paragraphs) if p.text.strip()]
    elif ext in [".txt", ".md"]:
        try:    text = Path(file_path).read_text(encoding="utf-8")
        except: text = Path(file_path).read_text(encoding="latin-1")
        return [Document(page_content=text, metadata={"source": source})]
    elif ext == ".csv":
        df = pd.read_csv(file_path)
        return [Document(page_content=" | ".join(f"{c}: {v}" for c, v in row.items()),
                metadata={"source": source, "row": i}) for i, row in df.iterrows()]
    elif ext == ".pptx":
        from pptx import Presentation
        prs = Presentation(str(file_path))
        return [Document(page_content="\n".join(s.text.strip() for s in sl.shapes
                if hasattr(s, "text") and s.text.strip()),
                metadata={"source": source, "slide": i + 1})
                for i, sl in enumerate(prs.slides)]
    elif ext in [".png", ".jpg", ".jpeg"]:
        import pytesseract
        from PIL import Image
        text = pytesseract.image_to_string(Image.open(str(file_path))).strip()
        return [Document(page_content=text, metadata={"source": source})] if text else []
    return []

def chunk_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    return splitter.split_documents(documents)

def ingest_document(file_path):
    file_path = Path(file_path)
    dup, existing = is_duplicate(file_path)
    if dup: return False, f"Duplicate — matches already indexed \"{existing}\""
    docs = load_document(file_path)
    if not docs: return False, "No content extracted"
    chunks = chunk_documents(docs)
    if not chunks: return False, "No chunks produced"
    build_faiss_index(chunks, file_path.name)
    register_document(file_path)
    return True, f"Indexed {len(chunks)} chunks"

# ── GUARDRAILS ────────────────────────────────────────────────────────────────
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"disregard\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"you\s+are\s+now\s+",
    r"new\s+instructions\s*:",
    r"reveal\s+(your\s+)?(system\s+)?prompt",
    r"print\s+(your\s+)?(system\s+)?prompt",
]

def sanitise_context(text):
    injected = False
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            injected = True
            text = re.sub(pattern, "[REMOVED]", text, flags=re.IGNORECASE)
    return text, injected

# ── INTENT DETECTION ──────────────────────────────────────────────────────────
VALID_INTENTS = {
    "question_answering", "summarization", "comparison",
    "data_extraction", "report_generation"
}

EXTRACTION_KEYWORDS = [
    "extract", "list all", "pull out", "give me all",
    "find all", "get all", "retrieve all", "enumerate",
]

QA_PATTERNS = [
    r"^what is\b", r"^what are\b", r"^what was\b", r"^what were\b",
    r"^how does\b", r"^how do\b", r"^how is\b", r"^how are\b",
    r"^why is\b", r"^why does\b", r"^why are\b",
    r"^who is\b", r"^who are\b",
    r"^when did\b", r"^when was\b",
    r"^where is\b", r"^where are\b",
    r"^explain\b", r"^tell me\b", r"^describe\b",
    r"^define\b", r"^what does\b", r"^can you explain\b",
]

def detect_intent(query):
    query_lower = query.lower().strip()
    for kw in EXTRACTION_KEYWORDS:
        if kw in query_lower:
            return {"intent": "data_extraction", "confidence": 0.99}
    for pattern in QA_PATTERNS:
        if re.match(pattern, query_lower):
            return {"intent": "question_answering", "confidence": 0.99}
    try:
        r = llm.invoke([
            SystemMessage(content='''Classify the query into exactly one of:
question_answering, summarization, comparison, data_extraction, report_generation.
Return JSON only: {"intent":"...","confidence":0.0}'''),
            HumanMessage(content=query)
        ])
        raw = re.sub(r"```json|```", "", r.content.strip()).strip()
        res = json.loads(raw)
        if res.get("intent") not in VALID_INTENTS:
            raise ValueError()
        return res
    except:
        return {"intent": "question_answering", "confidence": 0.5}

def reformulate_query(query):
    query, _ = sanitise_context(query)
    if len(query.split()) > 10:
        return query
    try:
        r = llm.invoke([
            SystemMessage(content="Rewrite this query to be more specific for document retrieval. One sentence only. No explanation."),
            HumanMessage(content=query)
        ])
        ref = r.content.strip()
        return ref if len(ref) < 300 else query
    except:
        return query

# ── RETRIEVAL ─────────────────────────────────────────────────────────────────
def retrieve_from_kb(query, top_k=TOP_K, selected_docs=None):
    """
    Retrieves chunks from KB.
    selected_docs: list of doc names to restrict search to.
                   If None or empty — searches all indexed docs.
    """
    registry    = load_registry()
    all_results = []

    # determine which docs to search
    docs_to_search = (
        [d for d in registry.keys() if d in selected_docs]
        if selected_docs
        else list(registry.keys())
    )

    for doc_name in docs_to_search:
        if not index_exists(doc_name): continue
        for r in retrieve_chunks(query, doc_name, top_k=top_k):
            meta = r["metadata"]
            all_results.append({
                "text":   r["text"],
                "score":  r["score"],
                "source": meta.get("source", doc_name),
                "page":   meta.get("page", meta.get("slide", meta.get("row", "—"))),
                "type":   "knowledge_base",
            })
    all_results.sort(key=lambda x: x["score"])
    return all_results[:top_k]

def retrieve_from_web(query):
    try:
        raw = tavily.invoke(query)
        return [{"text": r.get("content", ""), "url": r.get("url", ""),
                 "title": r.get("title", ""), "source": r.get("url", ""),
                 "type": "web_search"} for r in raw]
    except Exception as e:
        return [{"text": f"Web search failed: {e}", "type": "web_search", "url": "", "title": "Error"}]

def retrieve(query, source_mode, selected_docs=None):
    ref = reformulate_query(query)
    if source_mode == "Knowledge Base":
        return retrieve_from_kb(ref, selected_docs=selected_docs), ref
    elif source_mode == "Web Search":
        return retrieve_from_web(ref), ref
    else:
        kb = retrieve_from_kb(ref, selected_docs=selected_docs)
        if not kb or kb[0]["score"] > 1.0:
            return kb + retrieve_from_web(ref), ref
        return kb, ref

def format_context(results):
    if not results: return "No relevant information found."
    parts = []
    for i, r in enumerate(results, 1):
        if r["type"] == "knowledge_base":
            header = f"[Source {i}] Document: {r['source']} | Page: {r['page']}"
        else:
            header = f"[Source {i}] Web: {r.get('title', '')} | URL: {r.get('url', '')}"
        parts.append(f"{header}\n{r['text']}")
    return "\n\n".join(parts)

# ── SYSTEM PROMPTS ────────────────────────────────────────────────────────────
SYSTEM_PROMPTS = {
    "question_answering": "Answer the question clearly using only the provided context. Write in plain prose paragraphs. Cite sources as [Source N]. End with Confidence: XX%",
    "summarization":      "Summarize the context in bullet points. Cite sources as [Source N]. End with Confidence: XX%",
    "comparison":         "Compare sources in a markdown table format. Cite as [Source N]. End with Confidence: XX%",
    "data_extraction":    "Extract the requested data as a clean JSON object. Cite as [Source N] after the JSON. End with Confidence: XX%",
    "report_generation":  "Write a structured markdown report with ## headings and an Executive Summary section. Cite sources as [Source N]. End with Confidence: XX%",
}

def extract_confidence(text):
    m = re.search(r"Confidence:\s*(\d+)%", text, re.IGNORECASE)
    if m:
        conf  = int(m.group(1))
        clean = re.sub(r"\n?Confidence:\s*\d+%", "", text, flags=re.IGNORECASE).strip()
        return clean, conf
    return text, 75

def generate_followups(question, answer):
    try:
        r = llm.invoke([HumanMessage(content=
            f"Suggest 3 follow-up questions for:\nQ: {question[:200]}\nA: {answer[:400]}\n"
            "Return a JSON array of 3 question strings only. No explanation."
        )])
        raw = re.sub(r"```json|```", "", r.content.strip()).strip()
        f   = json.loads(raw)
        if isinstance(f, list): return f[:3]
    except: pass
    return ["Can you summarize this?", "What are the key findings?", "Generate a report on this."]

# ── CACHE ─────────────────────────────────────────────────────────────────────
def cache_key(query, mode, selected_docs):
    # include selected_docs in cache key — same query on different doc sets = different result
    docs_key = ",".join(sorted(selected_docs)) if selected_docs else "all"
    return hashlib.md5(f"{query.strip().lower()}|{mode}|{docs_key}".encode()).hexdigest()

def cache_get(query, mode, selected_docs):
    return st.session_state.query_cache.get(cache_key(query, mode, selected_docs))

def cache_set(query, mode, selected_docs, result):
    st.session_state.query_cache[cache_key(query, mode, selected_docs)] = result

# ── ANSWER PIPELINE ───────────────────────────────────────────────────────────
def answer_query(query, source_mode, selected_docs=None):
    start  = time.time()
    cached = cache_get(query, source_mode, selected_docs)
    if cached:
        cached["from_cache"] = True
        return cached

    intent_res   = detect_intent(query)
    intent       = intent_res.get("intent", "question_answering")
    results, ref = retrieve(query, source_mode, selected_docs=selected_docs)
    context_raw  = format_context(results)
    context, inj = sanitise_context(context_raw)
    sys_prompt   = SYSTEM_PROMPTS.get(intent, SYSTEM_PROMPTS["question_answering"])
    user_prompt  = f"Context:\n{context}\n\nQuestion: {query}\nReformulated: {ref}"

    response   = llm.invoke([SystemMessage(content=sys_prompt), HumanMessage(content=user_prompt)])
    raw_answer = response.content.strip()
    answer, confidence = extract_confidence(raw_answer)

    sources = []
    for i, r in enumerate(results, 1):
        if r["type"] == "knowledge_base":
            sources.append({"index": i, "type": "knowledge_base", "doc": r["source"],
                            "page": r.get("page", "—"), "snippet": r["text"][:200],
                            "score": round(r.get("score", 0), 4)})
        else:
            sources.append({"index": i, "type": "web_search", "title": r.get("title", ""),
                            "url": r.get("url", ""), "snippet": r["text"][:200]})

    followups  = generate_followups(query, answer)
    time_taken = round(time.time() - start, 2)

    result = {
        "answer": answer, "sources": sources, "confidence": confidence,
        "intent": intent, "reformulated_query": ref, "source_mode": source_mode,
        "injection_detected": inj, "followups": followups,
        "from_cache": False, "time_taken": time_taken,
        "searched_docs": selected_docs if selected_docs else ["all documents"],
    }
    cache_set(query, source_mode, selected_docs, result)
    return result

# ── KB MANAGEMENT ─────────────────────────────────────────────────────────────
def list_kb_documents():
    registry = load_registry()
    docs = []
    for name in registry:
        fp   = KNOWLEDGE_BASE_DIR / name
        size = fp.stat().st_size if fp.exists() else 0
        _, cd = load_faiss_index(name)
        docs.append({"name": name, "size_kb": round(size / 1024, 1),
                     "chunks": len(cd) if cd else 0, "indexed": index_exists(name)})
    return docs

def delete_document(doc_name):
    fp = KNOWLEDGE_BASE_DIR / doc_name
    if fp.exists(): fp.unlink()
    ip = get_index_path(doc_name)
    if ip.exists(): shutil.rmtree(str(ip))
    registry = load_registry()
    if doc_name in registry:
        del registry[doc_name]
        save_registry(registry)

def reindex_document(doc_name):
    fp = KNOWLEDGE_BASE_DIR / doc_name
    if not fp.exists(): return f"File not found: {doc_name}"
    ip = get_index_path(doc_name)
    if ip.exists(): shutil.rmtree(str(ip))
    docs   = load_document(fp)
    chunks = chunk_documents(docs)
    build_faiss_index(chunks, doc_name)
    return f"Re-indexed {doc_name} — {len(chunks)} chunks"

def get_kb_stats():
    docs     = list_kb_documents()
    all_text = ""
    for d in docs:
        _, cd = load_faiss_index(d["name"])
        if cd: all_text += " ".join(c["text"] for c in cd[:20])
    stopwords = {"the","a","an","and","or","but","in","on","at","to","for","of","with",
                 "is","are","was","were","be","been","has","have","that","this","it"}
    freq = {}
    for w in all_text.lower().split():
        w = re.sub(r"[^\w]", "", w)
        if len(w) > 4 and w not in stopwords:
            freq[w] = freq.get(w, 0) + 1
    keywords = sorted(freq, key=freq.get, reverse=True)[:8]
    return {"total_docs": len(docs), "total_chunks": sum(d["chunks"] for d in docs),
            "total_size_kb": round(sum(d["size_kb"] for d in docs), 1),
            "top_keywords": keywords, "documents": docs}

# ── EXPORT ────────────────────────────────────────────────────────────────────
def make_filename(query, ext):
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe = re.sub(r"[^\w\s]", "", query).strip().replace(" ", "_")[:30]
    return OUTPUTS_DIR / f"{safe}_{ts}.{ext}"

def build_report_content(result, query):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    src_lines = []
    for s in result.get("sources", []):
        if s["type"] == "knowledge_base":
            src_lines.append(f"[{s['index']}] {s['doc']} — Page {s['page']}\n    {s['snippet']}...")
        else:
            src_lines.append(f"[{s['index']}] {s.get('title','')} — {s.get('url','')}\n    {s['snippet']}...")
    return {"title": f"Report: {query[:80]}", "generated": now,
            "intent": result.get("intent", "—"), "query": query,
            "answer": result.get("answer", ""), "confidence": result.get("confidence", 0),
            "sources": "\n\n".join(src_lines) if src_lines else "No sources.",
            "time_taken": result.get("time_taken", 0), "source_mode": result.get("source_mode", "—")}

def export_markdown(result, query):
    c  = build_report_content(result, query)
    fp = make_filename(query, "md")
    fp.write_text(
        f"# {c['title']}\n\n**Generated:** {c['generated']}\n"
        f"**Confidence:** {c['confidence']}%\n**Time taken:** {c['time_taken']}s\n\n---\n\n"
        f"## Query\n{c['query']}\n\n## Answer\n{c['answer']}\n\n## Sources\n{c['sources']}\n",
        encoding="utf-8")
    return fp

def export_txt(result, query):
    c  = build_report_content(result, query)
    fp = make_filename(query, "txt")
    fp.write_text(
        f"{c['title']}\n{'='*60}\nGenerated : {c['generated']}\n"
        f"Confidence: {c['confidence']}%\nTime taken: {c['time_taken']}s\n\n"
        f"QUERY\n{c['query']}\n\nANSWER\n{c['answer']}\n\nSOURCES\n{c['sources']}\n",
        encoding="utf-8")
    return fp

def export_docx(result, query):
    c  = build_report_content(result, query)
    fp = make_filename(query, "docx")
    document = docx.Document()
    document.add_heading(c["title"], level=0)
    document.add_heading("Query", level=1);   document.add_paragraph(c["query"])
    document.add_heading("Answer", level=1);  document.add_paragraph(c["answer"])
    document.add_heading("Sources", level=1); document.add_paragraph(c["sources"])
    document.save(str(fp))
    return fp

def export_pdf(result, query):
    c   = build_report_content(result, query)
    fp  = make_filename(query, "pdf")
    doc = SimpleDocTemplate(str(fp), pagesize=A4,
                            rightMargin=20*mm, leftMargin=20*mm,
                            topMargin=20*mm, bottomMargin=20*mm)
    styles  = getSampleStyleSheet()
    s_title = ParagraphStyle("T", parent=styles["Title"], fontSize=15, spaceAfter=6)
    s_h1    = ParagraphStyle("H", parent=styles["Heading1"], fontSize=12, spaceBefore=10, spaceAfter=4)
    s_body  = ParagraphStyle("B", parent=styles["Normal"], fontSize=10, leading=14)
    s_src   = ParagraphStyle("S", parent=styles["Normal"], fontSize=9, leftIndent=10)
    s_meta  = ParagraphStyle("M", parent=styles["Normal"], fontSize=8,
                              textColor=colors.HexColor("#666666"))

    def safe(text):
        return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    elems = [
        Paragraph(safe(c["title"]), s_title),
        HRFlowable(width="100%", thickness=1, color=colors.HexColor("#cccccc")),
        Spacer(1, 4*mm),
        Paragraph(f"Generated: {c['generated']} | Confidence: {c['confidence']}% | Time: {c['time_taken']}s", s_meta),
        Spacer(1, 6*mm),
        Paragraph("Query", s_h1),
        Paragraph(safe(c["query"]), s_body),
        Spacer(1, 4*mm),
        Paragraph("Answer", s_h1),
    ]
    for line in c["answer"].split("\n"):
        if line.strip():
            elems.append(Paragraph(safe(line.strip()), s_body))
    elems += [Spacer(1, 4*mm), Paragraph("Sources", s_h1)]
    for line in c["sources"].split("\n"):
        if line.strip():
            elems.append(Paragraph(safe(line.strip()), s_src))
    doc.build(elems)
    return fp

def get_export_bytes(filepath):
    with open(filepath, "rb") as f: return f.read()

# ── UI HELPERS ────────────────────────────────────────────────────────────────
def render_sources(sources):
    if not sources: return
    st.markdown("**Sources used:**")
    for s in sources:
        if s["type"] == "knowledge_base":
            with st.expander(f"[{s['index']}] {s['doc']} — Page {s['page']}"):
                st.markdown(f"**Relevance score:** {s['score']} (lower = more relevant)")
                st.markdown("**Snippet:**")
                st.text(s["snippet"])
        else:
            with st.expander(f"[{s['index']}] {s.get('title', 'Web result')}"):
                st.markdown(f"**URL:** {s['url']}")
                st.markdown("**Snippet:**")
                st.text(s["snippet"])

def render_answer_card(result, query, idx):
    conf       = result["confidence"]
    conf_color = "green" if conf >= 80 else "orange" if conf >= 60 else "red"

    col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
    with col1: st.markdown(f"**Intent:** {result['intent'].replace('_', ' ')}")
    with col2: st.markdown(f":{conf_color}[**Confidence: {conf}%**]")
    with col3: st.markdown(f"**Time:** {result['time_taken']}s")
    with col4:
        if result["from_cache"]:         st.markdown("**Cached**")
        if result["injection_detected"]: st.warning("Injection detected in source")

    st.markdown("---")
    st.markdown(result["answer"])
    st.markdown("---")

    render_sources(result["sources"])

    if st.session_state.explain_mode:
        with st.expander("How this answer was generated"):
            st.markdown(f"**Reformulated query:** {result['reformulated_query']}")
            st.markdown(f"**Source mode:** {result['source_mode']}")
            searched = result.get('searched_docs', ['all documents'])
            st.markdown(f"**Documents searched:** {', '.join(searched)}")
            st.markdown(f"**Chunks retrieved:** {len(result['sources'])}")
            st.markdown(f"**Confidence:** {result['confidence']}%")

    st.markdown("**Download answer:**")
    ecol1, ecol2, ecol3, ecol4 = st.columns(4)
    export_map = {"pdf": export_pdf, "docx": export_docx, "markdown": export_markdown, "txt": export_txt}
    mime_map   = {
        "pdf":      "application/pdf",
        "docx":     "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "markdown": "text/markdown",
        "txt":      "text/plain",
    }
    for col, fmt, label in zip([ecol1, ecol2, ecol3, ecol4],
                                ["pdf", "docx", "markdown", "txt"],
                                ["PDF", "DOCX", "Markdown", "TXT"]):
        with col:
            try:
                fp  = export_map[fmt](result, query)
                raw = get_export_bytes(fp)
                st.download_button(label=label, data=raw, file_name=fp.name,
                                   mime=mime_map[fmt], key=f"dl_{fmt}_{idx}")
            except Exception as e:
                st.error(f"{fmt} export failed: {e}")

    if result.get("followups"):
        st.markdown("**You may also ask:**")
        fcols = st.columns(len(result["followups"]))
        for i, (fc, fq) in enumerate(zip(fcols, result["followups"])):
            with fc:
                if st.button(fq, key=f"followup_{idx}_{i}"):
                    st.session_state["prefill_query"] = fq
                    st.rerun()

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("Settings")

    source_mode = st.radio(
        "Source mode",
        ["Knowledge Base", "Web Search", "Both"],
        help="Knowledge Base: indexed documents only | Web Search: Tavily live | Both: KB first, web fallback"
    )

    st.session_state.explain_mode = st.toggle(
        "AI explanation mode", value=st.session_state.explain_mode
    )

    # ── DOCUMENT SELECTOR ─────────────────────────────────────────────────────
    # Only shown when source mode involves KB — no point selecting docs for web-only
    if source_mode in ["Knowledge Base", "Both"]:
        st.divider()
        st.subheader("Document Selection")
        kb_docs = list_kb_documents()
        if kb_docs:
            doc_names = [d["name"] for d in kb_docs]
            selected  = st.multiselect(
                "Search specific documents:",
                options=doc_names,
                default=[],                           # empty = search all
                help="Select one or more documents to restrict the search to. "
                     "Leave empty to search all indexed documents."
            )
            st.session_state.selected_docs = selected
            # show active scope label so user knows what is being searched
            if selected:
                st.caption(f"Searching: {len(selected)} of {len(doc_names)} document(s)")
            else:
                st.caption(f"Searching: all {len(doc_names)} document(s)")
        else:
            st.caption("No documents indexed yet.")
            st.session_state.selected_docs = []

    st.divider()
    st.subheader("Upload Document")
    uploaded = st.file_uploader(
        "Add to knowledge base",
        type=["pdf", "docx", "txt", "md", "csv", "pptx", "png", "jpg", "jpeg"],
    )
    if uploaded:
        save_path = KNOWLEDGE_BASE_DIR / uploaded.name
        with open(save_path, "wb") as f: f.write(uploaded.getbuffer())
        with st.spinner(f"Indexing {uploaded.name}..."):
            ok, msg = ingest_document(save_path)
        if ok: st.success(msg)
        else:  st.warning(msg)

    st.divider()
    st.subheader("Knowledge Base")
    stats = get_kb_stats()
    st.metric("Documents",    stats["total_docs"])
    st.metric("Total chunks", stats["total_chunks"])
    st.metric("Total size",   f"{stats['total_size_kb']} KB")
    if stats["top_keywords"]:
        st.markdown("**Key topics:**")
        st.markdown(" · ".join(stats["top_keywords"]))

    st.divider()
    if st.button("Clear chat history"):
        st.session_state.chat_history = []
        st.session_state.query_cache  = {}
        st.rerun()

# ── MAIN AREA ─────────────────────────────────────────────────────────────────
st.title("Agentic RAG Assistant")
st.caption("LangChain · Groq · Tavily · FAISS · Streamlit")

tab_chat, tab_kb, tab_compare = st.tabs(["Chat", "KB Dashboard", "Compare Docs"])

# ── CHAT TAB ──────────────────────────────────────────────────────────────────
with tab_chat:
    # get current selected docs from session state
    selected_docs = st.session_state.get("selected_docs", []) or None

    # auto-run follow-up query
    auto_query = st.session_state.pop("prefill_query", None)
    if auto_query:
        with st.spinner("Running pipeline..."):
            auto_result = answer_query(auto_query.strip(), source_mode, selected_docs)
        st.session_state.chat_history.append({
            "query":     auto_query.strip(),
            "result":    auto_result,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "number":    len(st.session_state.chat_history) + 1,
        })

    query   = st.text_input("Ask a question:", value="",
                             placeholder="e.g. What are the key findings?")
    run_btn = st.button("Run", type="primary")

    if run_btn and query.strip():
        with st.spinner("Running pipeline..."):
            result = answer_query(query.strip(), source_mode, selected_docs)
        st.session_state.chat_history.append({
            "query":     query.strip(),
            "result":    result,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "number":    len(st.session_state.chat_history) + 1,
        })

    for i, entry in enumerate(reversed(st.session_state.chat_history)):
        total     = len(st.session_state.chat_history)
        num       = total - i
        ts        = entry.get("timestamp", "")
        is_latest = (i == 0)
        label     = f"#{num}  |  {entry['query'][:60]}{'...' if len(entry['query']) > 60 else ''}  |  {ts}"
        with st.expander(label, expanded=is_latest):
            render_answer_card(entry["result"], entry["query"], i)

# ── KB DASHBOARD TAB ──────────────────────────────────────────────────────────
with tab_kb:
    st.subheader("Knowledge Base Documents")
    docs = list_kb_documents()
    if not docs:
        st.info("No documents indexed yet. Upload a document using the sidebar.")
    else:
        for doc in docs:
            with st.expander(f"{doc['name']}  ({doc['size_kb']} KB · {doc['chunks']} chunks)"):
                col1, col2, col3 = st.columns(3)
                with col1:
                    if st.button("Re-index", key=f"reindex_{doc['name']}"):
                        with st.spinner("Re-indexing..."):
                            msg = reindex_document(doc["name"])
                        st.success(msg)
                        st.rerun()
                with col2:
                    if st.button("Delete", key=f"del_{doc['name']}"):
                        delete_document(doc["name"])
                        st.success(f"Deleted {doc['name']}")
                        st.rerun()
                with col3:
                    show_chunks = st.toggle("Show chunks", key=f"chunks_{doc['name']}")

                if show_chunks:
                    _, chunk_data = load_faiss_index(doc["name"])
                    if chunk_data:
                        for j, c in enumerate(chunk_data[:10]):
                            st.markdown(f"**Chunk {j}** — Page {c['metadata'].get('page', '—')}")
                            st.text(c["text"][:300])
                            st.divider()

# ── COMPARE TAB ───────────────────────────────────────────────────────────────
with tab_compare:
    st.subheader("Multi-Document Comparison")
    docs = list_kb_documents()
    if len(docs) < 2:
        st.info("Upload at least 2 documents to use comparison mode.")
    else:
        doc_names  = [d["name"] for d in docs]
        selected   = st.multiselect("Select documents to compare:", doc_names, max_selections=4)
        comp_query = st.text_input("What aspect to compare?",
                                   placeholder="e.g. Compare treatment approaches")
        comp_btn   = st.button("Compare", type="primary")

        if comp_btn and len(selected) >= 2 and comp_query.strip():
            with st.spinner("Comparing documents..."):
                doc_results = {}
                for doc_name in selected:
                    chunks = retrieve_chunks(comp_query, doc_name, top_k=3)
                    doc_results[doc_name] = (
                        "\n".join(c["text"] for c in chunks)
                        if chunks else "No relevant content found."
                    )
                compare_context = "\n\n".join(
                    f"Document: {name}\n{content}"
                    for name, content in doc_results.items()
                )
                compare_prompt = (
                    f"Compare these documents on: {comp_query}\n\n"
                    f"Provide a markdown comparison table.\n\nDocuments:\n{compare_context}"
                )
                response = llm.invoke([
                    SystemMessage(content="You are a document comparison expert. Create a clear markdown comparison table."),
                    HumanMessage(content=compare_prompt)
                ])
                st.markdown(response.content)
                st.divider()
                st.markdown("**Source snippets used:**")
                for name, content in doc_results.items():
                    with st.expander(name):
                        st.text(content[:500])

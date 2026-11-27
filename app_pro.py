"""
HalluCheck PRO - AI Hallucination Detector with user accounts, database and dashboards.

Features: sign-up / login, per-user history in a database (SQLite or PostgreSQL),
"My Progress" dashboard, and an Admin dashboard to monitor all users.

Install:   pip install -r requirements.txt
Run:       streamlit run app_pro.py
"""
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from urllib.parse import quote

import pandas as pd
import requests
import streamlit as st

import db
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# set_page_config must be the FIRST streamlit command
st.set_page_config(page_title="AI Hallucination Detector", page_icon="🔍", layout="wide")


# Streamlit renamed use_container_width -> width="stretch" in newer versions
def _st_version():
    try:
        return tuple(int(x) for x in st.__version__.split(".")[:2])
    except Exception:
        return (1, 0)


FIT = {"width": "stretch"} if _st_version() >= (1, 50) else {"use_container_width": True}

st.markdown("""
<style>
    .navbar { display: flex; align-items: center; padding: 12px 0px;
              margin-bottom: 25px; border-bottom: 1px solid #252b3a; }
    .logo-icon { width: 38px; height: 38px; border-radius: 10px;
                 background: linear-gradient(135deg, #4f8cff, #7c3aed);
                 display: flex; align-items: center; justify-content: center;
                 color: white; font-size: 20px; font-weight: 700; margin-right: 11px;
                 box-shadow: 0 4px 15px rgba(79, 140, 255, 0.25); }
    .logo-text { font-size: 23px; font-weight: 700; letter-spacing: -0.5px; }
    .main-title { font-size: 40px; font-weight: 700; text-align: center; }
    .subtitle { text-align: center; color: #888888; font-size: 18px; margin-bottom: 30px; }
</style>
<div class="navbar">
    <div class="logo-icon">🔍</div>
    <div class="logo-text">HalluCheck</div>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🔍 AI Hallucination Detector</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Wikipedia-Based Fact Verification using Natural Language Inference</div>',
            unsafe_allow_html=True)
st.divider()

# ====================================================================
# Settings
# ====================================================================
STOP_WORDS = {
    "the", "is", "are", "was", "were", "and", "for", "with", "that", "this", "from", "has", "have",
    "had", "its", "who", "what", "when", "which", "his", "her", "their", "been", "of", "in", "on",
    "to", "an", "by", "as", "at", "it", "be", "or", "he", "she", "they", "than", "then", "also",
}
WIKI_API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "AI-Hallucination-Detection/3.0 (college-project; Gautam Buddha University)"}
MAX_CLAIMS = 12
MAX_ARTICLE_CHARS = 80_000
PER_ARTICLE_PREFILTER = 60
IST = pd.Timedelta(hours=5, minutes=30)  # database stores UTC; screens show Indian time


def utc_now():
    return pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))


NLI_MODELS = {
    "DeBERTa-v3 Base (accurate, default)": "cross-encoder/nli-deberta-v3-base",
    "DeBERTa-v3 Small (faster)": "cross-encoder/nli-deberta-v3-small",
    "BART-large MNLI (heavy, very strong)": "facebook/bart-large-mnli",
}

EXAMPLES = [
    "The capital of France is Berlin.",
    "Albert Einstein was born in Germany in 1879.",
    "Water boils at 100 degrees Celsius at sea level.",
    "The Great Wall of China is visible from the Moon with the naked eye.",
]

VERDICTS = {
    "SUPPORTED": ("✅ SUPPORTED", "The retrieved Wikipedia evidence supports the claim.", st.success),
    "HALLUCINATION": ("❌ POSSIBLE HALLUCINATION", "The retrieved Wikipedia evidence contradicts the claim.", st.error),
    "UNCERTAIN": ("⚠️ UNCERTAIN", "The available evidence does not clearly support or contradict the claim.", st.warning),
}
VERDICT_ICON = {"SUPPORTED": "✅ Supported", "HALLUCINATION": "❌ Hallucination", "UNCERTAIN": "⚠️ Uncertain"}

# ====================================================================
# Database + login gate (nothing below runs until the user is logged in)
# ====================================================================
try:
    db.get_engine()
except Exception as error:
    st.error(f"Database connection failed: {error}")
    st.stop()

if "user" not in st.session_state:
    st.session_state.user = None


def logout():
    for key in ("user", "results", "history_df", "claim_text"):
        st.session_state.pop(key, None)


def show_auth_page():
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        t_login, t_signup = st.tabs(["🔐 Log in", "📝 Create account"])
        with t_login:
            with st.form("login_form"):
                ident = st.text_input("Username or email")
                pw = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Log in", type="primary", **FIT)
            if submitted:
                user, msg = db.authenticate(ident, pw)
                if user:
                    st.session_state.user = user
                    st.rerun()
                st.error(msg)
        with t_signup:
            with st.form("signup_form"):
                u = st.text_input("Username", help="3-30 characters: letters, numbers, underscore")
                e = st.text_input("Email")
                p1 = st.text_input("Password (min 8 characters)", type="password")
                p2 = st.text_input("Confirm password", type="password")
                created = st.form_submit_button("Create account", type="primary", **FIT)
            if created:
                problem = db.validate_signup(u, e, p1, p2)
                if problem:
                    st.error(problem)
                else:
                    ok, msg = db.create_user(u, e, p1)
                    (st.success if ok else st.error)(msg)
        st.caption("Your password is stored only as a salted hash. Your history is private to your account.")


if st.session_state.user is None:
    show_auth_page()
    st.stop()

USER = st.session_state.user
IS_ADMIN = USER["role"] == "admin"

# ====================================================================
# Sidebar controls
# ====================================================================
with st.sidebar:
    st.markdown(f"👤 **{USER['username']}**" + (" · 🛠️ admin" if IS_ADMIN else ""))
    st.button("Log out", on_click=logout, **FIT)
    st.divider()
    st.header("⚙️ Settings")
    model_label = st.selectbox("NLI model", list(NLI_MODELS.keys()))
    MODEL_NAME = NLI_MODELS[model_label]
    threshold = st.slider("Confidence threshold", 0.30, 0.95, 0.60, 0.05,
                          help="Model must be at least this sure to say Supported / Hallucination.")
    margin = st.slider("Decision margin", 0.0, 0.5, 0.20, 0.05,
                       help="Winning label must beat the opposite label by this much.")
    max_articles = st.slider("Wikipedia articles per claim", 1, 5, 4)
    top_k = st.slider("Evidence sentences per claim", 3, 15, 8)
    st.caption("Higher values = more thorough but slower. The displayed NLI score is not a calibrated probability of factual correctness.")
    st.divider()
    st.markdown("**Limitations**\n\n"
                "- Only English Wikipedia is used as the knowledge source.\n"
                "- Pronouns at the start of a sentence (He / It / They) are resolved from the "
                "previous sentence; a single sentence should name its subject.\n"
                "- Very recent events may not be on Wikipedia yet.")


# ====================================================================
# Text helpers
# ====================================================================
_WORD_RE = re.compile(r"\b[a-zA-Z0-9]{2,}\b")
_NUM_RE = re.compile(r"\b\d+\b")
_ENTITY_RE = re.compile(r"\b(?:[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*|\d{4})\b")
# split on . ! ? but not after Dr. / Mr. / St. / U.S. / single-letter initials
_SENT_SPLIT = re.compile(
    r"(?<=[.!?])(?<!\bDr\.)(?<!\bMr\.)(?<!\bMrs\.)(?<!\bMs\.)(?<!\bSt\.)(?<!\bProf\.)"
    r"(?<!\bU\.S\.)(?<!\bvs\.)(?<!\b[A-Z]\.)\s+(?=[A-Z0-9\"'(])"
)
_PRONOUN_RE = re.compile(r"^(He|She|It|They)\b", re.I)
_POSSESSIVE_RE = re.compile(r"^(His|Her|Its|Their)\b", re.I)


def get_keywords(text):
    """Important words of a sentence (lowercase, no stop words)."""
    return [w for w in _WORD_RE.findall(text.lower()) if w not in STOP_WORDS]


def get_entities(text):
    """Capitalised names / years, e.g. 'Albert Einstein', '1879'."""
    cleaned = []
    for e in _ENTITY_RE.findall(text):
        e = re.sub(r"^(The|A|An)\s+", "", e)
        if e and e.lower() not in STOP_WORDS and e not in cleaned:
            cleaned.append(e)
    return cleaned


def split_claims(text):
    """Split a paragraph into individual sentences so each fact is checked separately."""
    parts = []
    for line in re.split(r"\n+", text.strip()):
        parts.extend(_SENT_SPLIT.split(line.strip()))
    return [p.strip() for p in parts if len(p.strip()) >= 10][:MAX_CLAIMS]


def resolve_pronouns(claims):
    """'Einstein was born in Ulm. He studied physics.' -> second claim becomes 'Einstein studied physics.'
    Returns list of (original_claim, claim_used_for_verification)."""
    out, subject = [], None
    for c in claims:
        used = c
        if subject:
            if _PRONOUN_RE.match(c):
                used = _PRONOUN_RE.sub(subject, c, count=1)
            elif _POSSESSIVE_RE.match(c):
                used = _POSSESSIVE_RE.sub(subject + "'s", c, count=1)
        names = [e for e in get_entities(used) if not e.isdigit()]
        if names:
            subject = names[0]
        out.append((c, used))
    return out


def extract_sentences(text):
    text = re.sub(r"=+\s*[^=\n]+?\s*=+", " ", text)  # remove "== Section ==" headings
    text = re.sub(r"\s+", " ", text)
    return [s.strip() for s in _SENT_SPLIT.split(text) if 30 < len(s.strip()) < 600]


def build_queries(claim):
    """Several different queries -> much better chance of finding the right article."""
    keywords = get_keywords(claim)
    entities = [e for e in get_entities(claim) if not e.isdigit()]
    queries = [claim[:250]]
    if entities:
        queries.append(" ".join(entities[:4]))
        queries.extend(entities[:3])  # each entity alone: "France", "Berlin" ...
    queries.append(" ".join(keywords[:8]))
    return list(dict.fromkeys(q for q in queries if q.strip()))


# ====================================================================
# Wikipedia client (shared session + thread-safe cache, created once)
# ====================================================================
class Wiki:
    TTL = 3600
    MAX_ENTRIES = 400

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        retry = Retry(total=2, backoff_factor=0.4, status_forcelist=(429, 500, 502, 503, 504),
                      allowed_methods=("GET",))
        self.session.mount("https://", HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16))
        self._cache, self._lock = {}, threading.Lock()

    def _cached(self, key, fn):
        hit = self._cache.get(key)
        if hit and time.time() - hit[0] < self.TTL:
            return hit[1]
        value = fn()
        with self._lock:
            if len(self._cache) > self.MAX_ENTRIES:
                self._cache.clear()
            self._cache[key] = (time.time(), value)
        return value

    def _api(self, params):
        r = self.session.get(WIKI_API, params={"format": "json", "formatversion": 2, **params}, timeout=15)
        r.raise_for_status()
        return r.json().get("query", {})

    def search(self, query, limit=3):
        if not query.strip():
            return []

        def go():
            res = self._api({"action": "query", "list": "search", "srsearch": query,
                             "utf8": 1, "srlimit": limit})
            return [item["title"] for item in res.get("search", [])]
        return self._cached(("s", query, limit), go)

    def article(self, title):
        def go():
            pages = self._api({"action": "query", "prop": "extracts", "explaintext": 1,
                               "titles": title, "redirects": 1}).get("pages", [])
            text = pages[0].get("extract", "") if pages else ""
            if "may refer to" in text[:300]:  # disambiguation page -> useless
                return ""
            return text[:MAX_ARTICLE_CHARS]
        return self._cached(("a", title), go)


@st.cache_resource(show_spinner=False)
def get_wiki():
    return Wiki()


# ====================================================================
# Models (loaded once, warmed up at start-up -> first click is fast)
# ====================================================================
@st.cache_resource(show_spinner="Loading semantic ranker (first time only)...")
def load_embedder():
    """Optional semantic ranker. If sentence-transformers is missing we fall back to keywords."""
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        model.encode(["warm up"], show_progress_bar=False)
        return model
    except Exception:
        return None


@st.cache_resource(show_spinner="Loading NLI model (first time only)...")
def load_nli(name):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    labels = {str(v).lower(): int(k) for k, v in model.config.id2label.items()}  # order differs per model
    if not {"entailment", "contradiction", "neutral"} <= set(labels):
        raise ValueError(f"{name} is not an NLI model (labels: {list(labels)})")
    with torch.inference_mode():  # warm-up pass
        model(**tokenizer(["warm up"], ["warm up"], return_tensors="pt").to(device))
    return tokenizer, model, device, labels


def device_name():
    try:
        import torch
        return "GPU" if torch.cuda.is_available() else "CPU"
    except Exception:
        return "CPU"


@st.cache_data(show_spinner=False, max_entries=512)
def run_nli(premises, claim, model_name, batch_size=16):
    """premises: tuple of evidence sentences. Returns one {entailment, contradiction, neutral} dict each.
    Cached, so re-checking the same claim is instant."""
    import torch
    tokenizer, model, device, labels = load_nli(model_name)
    n = len(premises)
    order = sorted(range(n), key=lambda i: len(premises[i]))  # similar lengths -> less padding -> faster
    results = [None] * n
    for start in range(0, n, batch_size):
        idx = order[start:start + batch_size]
        enc = tokenizer([premises[i] for i in idx], [claim] * len(idx), return_tensors="pt",
                        padding=True, truncation="only_first", max_length=256).to(device)
        with torch.inference_mode():
            probs = torch.softmax(model(**enc).logits, dim=1).cpu()
        for i, row in zip(idx, probs):
            results[i] = {"entailment": row[labels["entailment"]].item(),
                          "contradiction": row[labels["contradiction"]].item(),
                          "neutral": row[labels["neutral"]].item()}
    return results


# ====================================================================
# Evidence retrieval + ranking
# ====================================================================
def lexical_score(claim_kw, claim_nums, sentence):
    if not claim_kw:
        return 0.0
    sent_kw = set(get_keywords(sentence))
    score = len(claim_kw & sent_kw) / len(claim_kw)
    if claim_nums and claim_nums & set(_NUM_RE.findall(sentence)):
        score += 0.3  # matching years / numbers is a strong signal
    return score


def _safe(fn, *args):
    try:
        return fn(*args), None
    except requests.RequestException as error:
        return None, error


def fetch_candidates(wiki, claim, max_articles):
    """Network + keyword stage (runs in a worker thread). Returns (titles, candidates)."""
    queries = build_queries(claim)
    with ThreadPoolExecutor(max_workers=len(queries)) as pool:
        found = list(pool.map(lambda q: _safe(wiki.search, q, 3), queries))
    if all(err for _, err in found):
        raise found[0][1]

    # round-robin over queries: best hit of EVERY query first, then second-best ...
    ranked = [titles or [] for titles, _ in found]
    titles = []
    for rank in range(3):
        for lst in ranked:
            if rank < len(lst) and lst[rank] not in titles:
                titles.append(lst[rank])
    titles = titles[:max_articles]

    with ThreadPoolExecutor(max_workers=max(1, len(titles))) as pool:
        texts = [t or "" for t, _ in pool.map(lambda t: _safe(wiki.article, t), titles)]

    claim_kw = set(get_keywords(claim))
    claim_nums = set(_NUM_RE.findall(claim))
    candidates, seen = [], set()
    for title, text in zip(titles, texts):
        scored = []
        for pos, sentence in enumerate(extract_sentences(text)):
            if sentence in seen:
                continue
            lex = lexical_score(claim_kw, claim_nums, sentence)
            # Do not discard every zero-keyword sentence here. A relevant paraphrase can
            # use different wording; the semantic ranker gets a chance to recover it.
            lead = pos < 3  # article lead paragraphs often contain the central fact
            entity_terms = {e.lower() for e in get_entities(claim) if not e.isdigit()}
            sent_lower = sentence.lower()
            entity_hits = sum(1 for entity in entity_terms if entity in sent_lower)
            entity_bonus = min(0.20, 0.10 * entity_hits)
            scored.append({"sentence": sentence, "source": title, "lex": lex,
                           "bonus": (0.08 if lead else 0.0) + entity_bonus,
                           "score": lex + (0.08 if lead else 0.0) + entity_bonus})
        scored.sort(key=lambda c: c["score"], reverse=True)
        for c in scored[:PER_ARTICLE_PREFILTER]:
            seen.add(c["sentence"])
            candidates.append(c)
    return titles, candidates


def rerank(claim, candidates, top_k):
    """Semantic re-ranking (main thread). Falls back to keyword score if no embedder."""
    embedder = load_embedder()
    if embedder is not None and candidates:
        from sentence_transformers import util
        claim_emb = embedder.encode(claim, convert_to_tensor=True, show_progress_bar=False)
        sent_emb = embedder.encode([c["sentence"] for c in candidates], convert_to_tensor=True,
                                   batch_size=64, show_progress_bar=False)
        sims = util.cos_sim(claim_emb, sent_emb)[0].tolist()
        for c, sim in zip(candidates, sims):
            c["score"] = 0.6 * sim + 0.4 * min(c["lex"], 1.0) + c["bonus"]
    candidates.sort(key=lambda c: c["score"], reverse=True)
    return candidates[:top_k]


def premise_with_context(c):
    """Evidence like 'He was born in Ulm.' has no subject -> prepend the article title."""
    if c["source"].lower() in c["sentence"].lower():
        return c["sentence"]
    return f"{c['source']}: {c['sentence']}"


def decide(scores, threshold, margin, relevance=None):
    """Aggregate NLI over the most relevant evidence instead of letting any unrelated
    sentence dominate. Returns (verdict, decision_score, index_of_deciding_evidence).

    `decision_score` is an NLI model score, NOT calibrated factual confidence.
    """
    if not scores:
        return "UNCERTAIN", 0.0, 0

    if relevance is None:
        relevance = [1.0] * len(scores)
    # Ignore weakly related evidence. Keep a small floor so ties remain deterministic.
    order = sorted(range(len(scores)), key=lambda i: relevance[i], reverse=True)
    selected = [i for i in order[:min(4, len(order))] if relevance[i] >= 0.12]
    if not selected:
        best = order[0]
        return "UNCERTAIN", max(scores[best]["entailment"], scores[best]["contradiction"]), best

    weights = [max(0.05, float(relevance[i])) for i in selected]
    total = sum(weights)
    ent = sum(scores[i]["entailment"] * w for i, w in zip(selected, weights)) / total
    con = sum(scores[i]["contradiction"] * w for i, w in zip(selected, weights)) / total
    i_ent = max(selected, key=lambda i: scores[i]["entailment"] * max(0.05, relevance[i]))
    i_con = max(selected, key=lambda i: scores[i]["contradiction"] * max(0.05, relevance[i]))

    # Require at least one reasonably relevant supporting/contradicting passage.
    best_relevance = max(relevance[i] for i in selected)
    if best_relevance < 0.18:
        return "UNCERTAIN", max(ent, con), (i_ent if ent >= con else i_con)
    if ent >= threshold and ent - con >= margin:
        return "SUPPORTED", ent, i_ent
    if con >= threshold and con - ent >= margin:
        return "HALLUCINATION", con, i_con
    return "UNCERTAIN", max(ent, con), (i_ent if ent >= con else i_con)


def build_result(original, used, fetched, model_name, threshold, margin, top_k):
    """Turn fetched candidates into a verdict. `fetched` is (titles, candidates) or an Exception."""
    base = {"claim": original, "used_claim": used, "articles": [], "table": None, "evidence": "",
            "source": "", "probs": None, "confidence": 0.0, "note": "", "model": model_name}
    if isinstance(fetched, requests.RequestException):
        return {**base, "verdict": "UNCERTAIN", "note": f"Wikipedia connection error: {fetched}"}
    if isinstance(fetched, Exception):
        return {**base, "verdict": "UNCERTAIN", "note": f"Retrieval error: {fetched}"}

    titles, candidates = fetched
    base["articles"] = titles
    if not titles:
        return {**base, "verdict": "UNCERTAIN", "note": "No relevant Wikipedia article found."}
    candidates = rerank(used, candidates, top_k)
    if not candidates:
        return {**base, "verdict": "UNCERTAIN", "note": "No usable evidence sentences were found."}

    premises = tuple(premise_with_context(c) for c in candidates)
    scores = run_nli(premises, used, model_name)
    relevance = [max(0.0, min(1.0, c["score"])) for c in candidates]
    verdict, conf, idx = decide(scores, threshold, margin, relevance)

    table = pd.DataFrame({
        "Evidence": [c["sentence"] for c in candidates],
        "Source": [c["source"] for c in candidates],
        "Relevance": [round(c["score"], 2) for c in candidates],
        "Entailment %": [round(s["entailment"] * 100, 1) for s in scores],
        "Contradiction %": [round(s["contradiction"] * 100, 1) for s in scores],
        "Neutral %": [round(s["neutral"] * 100, 1) for s in scores],
    })
    return {**base, "verdict": verdict, "confidence": conf, "evidence": candidates[idx]["sentence"],
            "source": candidates[idx]["source"], "probs": scores[idx], "table": table}


# ====================================================================
# History (stored in the database, private to each user)
# ====================================================================
def add_to_history(results, elapsed):
    db.add_checks(USER["id"], results, elapsed, MODEL_NAME)
    st.session_state.history_df = None  # force reload


def get_history():
    if st.session_state.get("history_df") is None:
        df = db.user_checks(USER["id"])
        if not df.empty:
            df["created_at"] = pd.to_datetime(df["created_at"]) + IST
        st.session_state.history_df = df
    return st.session_state.history_df


def daily_counts(timestamps, days):
    """Number of events per day for the last `days` days (timestamps already in IST)."""
    today = (utc_now() + IST).normalize()
    index = pd.date_range(end=today, periods=days)
    counts = pd.to_datetime(timestamps).dt.normalize().value_counts() if len(timestamps) else pd.Series(dtype=int)
    series = pd.Series([int(counts.get(day, 0)) for day in index], index=[d.strftime("%d %b") for d in index])
    return series


def streak_days(timestamps):
    """Consecutive days (ending today or yesterday) on which the user checked something."""
    if not len(timestamps):
        return 0
    days = set(pd.to_datetime(timestamps).dt.date)
    day = (utc_now() + IST).date()
    if day not in days:
        day = day - timedelta(days=1)
    n = 0
    while day in days:
        n += 1
        day = day - timedelta(days=1)
    return n


# ====================================================================
# Rendering
# ====================================================================
def render_result(res, number):
    title, message, box = VERDICTS[res["verdict"]]
    with st.container(border=True):
        st.markdown(f"**Claim {number}:** {res['claim']}")
        if res.get("used_claim") and res["used_claim"] != res["claim"]:
            st.caption(f"Interpreted as: {res['used_claim']}")
        elif _PRONOUN_RE.match(res["claim"]):
            st.caption("⚠️ This sentence starts with a pronoun and no earlier subject was found - "
                       "write the name explicitly for better accuracy.")
        box(f"{title} — {message}")
        if res["note"]:
            st.caption(res["note"])
            return
        c1, c2, c3 = st.columns(3)
        c1.metric("NLI Classification", res["verdict"].title())
        c2.metric("NLI Decision Score", f"{res['confidence'] * 100:.1f}%", help="Model score over selected evidence; not a calibrated probability that the claim is true.")
        c3.metric("Articles Searched", len(res["articles"]))

        st.markdown("**📚 Key Evidence**")
        st.info(res["evidence"])
        url = "https://en.wikipedia.org/wiki/" + quote(res["source"].replace(" ", "_"))
        st.caption(f"Source: [{res['source']}]({url})")

        p = res["probs"]
        for label in ("entailment", "contradiction", "neutral"):
            st.progress(min(max(p[label], 0.0), 1.0), text=f"{label.title()}: {p[label] * 100:.1f}%")

        with st.expander("🔬 See all evidence sentences and their scores"):
            st.dataframe(res["table"], hide_index=True, **FIT)
            st.caption("Articles searched: " + ", ".join(res["articles"]))
            st.caption("Verdicts are evidence-based estimates. Uncertain means the retrieved evidence was insufficient or inconclusive.")


def render_summary(results):
    n = len(results)
    sup = sum(r["verdict"] == "SUPPORTED" for r in results)
    hal = sum(r["verdict"] == "HALLUCINATION" for r in results)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Trust Score", f"{sup / n * 100:.0f}%")
    m2.metric("Supported", sup)
    m3.metric("Hallucinations", hal)
    m4.metric("Uncertain", n - sup - hal)
    st.divider()


def run_verification(text):
    """Full pipeline for the text box. Stores results + history in session_state."""
    pairs = resolve_pronouns(split_claims(text))
    wiki = get_wiki()
    started = time.time()
    results = []
    with st.status(f"Verifying {len(pairs)} claim(s)...", expanded=True) as status:
        st.write("🔎 Searching Wikipedia (parallel)...")
        with ThreadPoolExecutor(max_workers=min(4, len(pairs))) as pool:
            futures = [pool.submit(fetch_candidates, wiki, used, max_articles) for _, used in pairs]
            fetched = []
            for f in futures:
                try:
                    fetched.append(f.result())
                except Exception as error:  # keep going with the other claims
                    fetched.append(error)
        for i, ((orig, used), data) in enumerate(zip(pairs, fetched), 1):
            st.write(f"🧠 Running NLI on claim {i} of {len(pairs)}...")
            try:
                results.append(build_result(orig, used, data, MODEL_NAME, threshold, margin, top_k))
            except Exception as error:
                results.append({"claim": orig, "used_claim": used, "verdict": "UNCERTAIN", "articles": [],
                                "confidence": 0.0, "note": f"NLI model error: {error}", "model": MODEL_NAME})
        elapsed = time.time() - started
        status.update(label=f"Done in {elapsed:.1f}s on {device_name()}", state="complete", expanded=False)

    st.session_state.results = results
    st.session_state.elapsed = elapsed
    add_to_history(results, elapsed)


# ====================================================================
# Session state + preload models (so the first click is not slow)
# ====================================================================
for key, default in (("claim_text", ""), ("results", None), ("elapsed", 0.0), ("history_df", None)):
    if key not in st.session_state:
        st.session_state[key] = default

load_embedder()
load_nli(MODEL_NAME)


def set_text(text):
    st.session_state.claim_text = text


def clear_history():
    db.clear_user_checks(USER["id"])
    st.session_state.history_df = None


@st.cache_data(ttl=15, show_spinner=False)
def admin_data():
    return db.admin_users_table(), db.admin_recent_activity(150), db.admin_all_checks()


# ====================================================================
# Tabs
# ====================================================================
tab_names = ["🔍 Verify", "🕘 My History", "📈 My Progress"] + (["🛠️ Admin"] if IS_ADMIN else [])
tabs = st.tabs(tab_names)
tab_verify, tab_history, tab_progress = tabs[0], tabs[1], tabs[2]

# ---------------------------------------------------------------- Verify
with tab_verify:
    st.subheader("📝 Enter AI-generated text or a claim")
    st.text_area("Claim", key="claim_text", height=130, label_visibility="collapsed",
                 placeholder="Example: The capital of France is Berlin. "
                             "(You can also paste a full paragraph - each sentence is checked separately.)")

    st.caption("Try an example:")
    cols = st.columns(len(EXAMPLES))
    for col, ex in zip(cols, EXAMPLES):
        col.button(ex[:32] + "…", key=f"ex_{ex}", help=ex, on_click=set_text, args=(ex,), **FIT)

    if st.button("Verify Claim", type="primary", **FIT):
        if not st.session_state.claim_text.strip():
            st.warning("Please enter a claim first.")
        elif not split_claims(st.session_state.claim_text):
            st.warning("The text is too short. Please write a complete sentence.")
        else:
            run_verification(st.session_state.claim_text)

    # results come from session_state, so they stay visible after any other button click
    if st.session_state.results:
        st.subheader("🧠 Verification Results")
        if len(st.session_state.results) > 1:
            render_summary(st.session_state.results)
        for i, res in enumerate(st.session_state.results, 1):
            render_result(res, i)
        st.caption(f"Finished in {st.session_state.elapsed:.1f}s on {device_name()}. "
                   "Saved to your history.")

# ---------------------------------------------------------------- My History
with tab_history:
    hist = get_history()
    st.subheader("🕘 My Verification History")
    if hist.empty:
        st.info("No checks yet. Verify a claim and it will be saved to your account.")
    else:
        f1, f2 = st.columns([1, 2])
        wanted = f1.multiselect("Filter by verdict", list(VERDICT_ICON), default=list(VERDICT_ICON),
                                format_func=lambda v: VERDICT_ICON[v])
        query = f2.text_input("Search in claims", placeholder="type a word...")
        view = hist[hist["verdict"].isin(wanted) & hist["claim"].str.lower().str.contains(query.lower(), regex=False)]

        if view.empty:
            st.warning("No history entries match the filter.")
        else:
            table = pd.DataFrame({
                "Time (IST)": view["created_at"].dt.strftime("%d %b %Y, %H:%M"),
                "Claim": view["claim"], "Verdict": view["verdict"].map(VERDICT_ICON),
                "Score %": view["score"], "Source": view["source"].fillna(""), "Model": view["model"],
            })
            st.dataframe(table, hide_index=True, **FIT)

            st.markdown("**Details**")
            rows = view.reset_index(drop=True)
            labels = [f"{r.created_at:%d %b %H:%M} — {r.claim[:70]}" for r in rows.itertuples()]
            pick = st.selectbox("Select an entry", range(len(rows)), format_func=lambda i: labels[i])
            h = rows.iloc[pick]
            st.markdown(f"**Claim:** {h['claim']}")
            st.markdown(f"**Verdict:** {VERDICT_ICON[h['verdict']]} ({h['score']}%)")
            if h["evidence"]:
                st.info(h["evidence"])
                st.caption(f"Source: {h['source']}")
            elif h["note"]:
                st.caption(h["note"])
            st.button("🔁 Load this claim into the checker", on_click=set_text, args=(h["claim"],),
                      help="Then switch to the Verify tab and press Verify Claim.")

        d1, d2 = st.columns(2)
        export = hist.drop(columns=["id", "user_id", "probs"], errors="ignore")
        d1.download_button("⬇️ Download my history (CSV)", export.to_csv(index=False).encode("utf-8"),
                           "my_hallucheck_history.csv", "text/csv", **FIT)
        with d2:
            confirm = st.checkbox("Confirm: delete all my history")
            st.button("🗑️ Clear my history", disabled=not confirm, on_click=clear_history, **FIT)

# ---------------------------------------------------------------- My Progress
with tab_progress:
    hist = get_history()
    st.subheader("📈 My Progress")
    if hist.empty:
        st.info("Your progress dashboard will appear after your first check.")
    else:
        total = len(hist)
        sup = int((hist["verdict"] == "SUPPORTED").sum())
        hal = int((hist["verdict"] == "HALLUCINATION").sum())
        today = (utc_now() + IST).date()
        today_n = int((hist["created_at"].dt.date == today).sum())
        p1, p2, p3, p4, p5 = st.columns(5)
        p1.metric("Total checks", total)
        p2.metric("Checked today", today_n)
        p3.metric("Day streak 🔥", streak_days(hist["created_at"]))
        p4.metric("Hallucinations found", hal)
        p5.metric("Avg. decision score", f"{hist['score'].mean():.0f}%")

        g1, g2 = st.columns(2)
        with g1:
            st.markdown("**Activity - last 14 days**")
            st.bar_chart(daily_counts(hist["created_at"], 14))
        with g2:
            st.markdown("**Verdict distribution**")
            dist = hist["verdict"].map(VERDICT_ICON).value_counts()
            st.bar_chart(dist)
        st.caption(f"{sup} supported · {hal} hallucinations · {total - sup - hal} uncertain")

# ---------------------------------------------------------------- Admin
if IS_ADMIN:
    with tabs[3]:
        st.subheader("🛠️ Admin Dashboard - all users")
        if st.button("🔄 Refresh data"):
            admin_data.clear()
        users_df, recent_df, all_df = admin_data()
        now_utc = utc_now()
        today_start_utc = (now_utc + IST).normalize() - IST
        created = pd.to_datetime(users_df["created_at"])
        week_ago = now_utc - pd.Timedelta(days=7)
        active = int((pd.to_datetime(users_df["last_check"]) >= week_ago).sum()) if len(users_df) else 0

        a1, a2, a3, a4, a5 = st.columns(5)
        a1.metric("Registered users", len(users_df))
        a2.metric("New today", int((created >= today_start_utc).sum()))
        a3.metric("Active (7 days)", active)
        a4.metric("Total checks", int(users_df["checks"].sum()) if len(users_df) else 0)
        a5.metric("Avg checks / user", f"{users_df['checks'].mean():.1f}" if len(users_df) else "0")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**New sign-ups - last 14 days**")
            st.bar_chart(daily_counts(created + IST, 14))
        with c2:
            st.markdown("**Checks by all users - last 14 days**")
            st.bar_chart(daily_counts(pd.to_datetime(all_df["created_at"]) + IST, 14) if len(all_df)
                         else daily_counts(pd.Series([], dtype="datetime64[ns]"), 14))

        if len(all_df):
            st.markdown("**Verdicts across the whole platform**")
            st.bar_chart(all_df["verdict"].map(VERDICT_ICON).value_counts())

        st.markdown("**Users**")
        show = users_df.copy()
        for col in ("created_at", "last_login", "last_check"):
            show[col] = (pd.to_datetime(show[col]) + IST).dt.strftime("%d %b %Y, %H:%M").fillna("-")
        show.columns = ["ID", "Username", "Email", "Role", "Joined (IST)", "Last login (IST)", "Checks",
                        "Last check (IST)"]
        st.dataframe(show, hide_index=True, **FIT)

        st.markdown("**Recent activity**")
        rec = recent_df.copy()
        rec["created_at"] = (pd.to_datetime(rec["created_at"]) + IST).dt.strftime("%d %b %H:%M")
        rec.columns = ["Time (IST)", "User", "Claim", "Verdict", "Score %", "Model"]
        st.dataframe(rec, hide_index=True, **FIT)

        e1, e2 = st.columns(2)
        e1.download_button("⬇️ Export users (CSV)", users_df.to_csv(index=False).encode("utf-8"),
                           "users.csv", "text/csv", **FIT)
        e2.download_button("⬇️ Export all checks (CSV)", all_df.to_csv(index=False).encode("utf-8"),
                           "all_checks.csv", "text/csv", **FIT)

        with st.expander("⚠️ Remove a user"):
            others = users_df[users_df["id"] != USER["id"]]
            if others.empty:
                st.caption("No other users yet.")
            else:
                names = dict(zip(others["id"], others["username"]))
                victim = st.selectbox("User", list(names), format_func=lambda i: names[i])
                sure = st.checkbox("I understand this deletes the user and all their checks")
                if st.button("Delete user", disabled=not sure):
                    db.delete_user(int(victim))
                    admin_data.clear()
                    st.rerun()
        st.caption(f"Database backend: {db.backend_name()}")

st.divider()
st.subheader("📖 How the System Works")
st.markdown("""
1. The input is split into single sentences; pronouns (*He / It / They*) are replaced by the previous subject.
2. For each claim, **several search queries** (full claim, entities, each entity alone, keywords) are sent to
   Wikipedia **in parallel**, and the best hit of every query is used.
3. Articles are downloaded in parallel (cached); candidate sentences are ranked by keyword + number match,
   then **re-ranked semantically** with a sentence-embedding model (if installed).
4. The **NLI model** compares every evidence sentence (premise) with the claim (hypothesis) in batches.
5. A verdict is given only if the model is confident **and** clearly beats the opposite label
   (threshold + margin). Otherwise the result is *Uncertain*.
6. Every check is saved to your **account database**; you get a private history, a progress dashboard and CSV export.
""")

st.divider()
st.caption("Minor Project | AI & Machine Learning | Wikipedia + Natural Language Inference | "
           "Developed by students of Gautam Buddha University | 2026 | all rights reserved | copyright © 2026")

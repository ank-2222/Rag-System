"""
Streamlit UI for the Insurance RAG chatbot.

Run alongside the FastAPI backend:
    Terminal 1:  python -B run.py
    Terminal 2:  streamlit run streamlit_app.py
"""

import json
import requests
import streamlit as st

# ── Config ────────────────────────────────────────────────────────────────────
API_BASE = "http://127.0.0.1:8000"

# ── Page setup ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PolicyAI",
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        -webkit-font-smoothing: antialiased;
    }

    /* Hide streamlit chrome */
    #MainMenu, footer, header { visibility: hidden; }
    [data-testid="collapsedControl"] { display: none; }

    .stApp { background: #1a1a1a; }

    .block-container {
        max-width: 720px;
        padding: 0 1.5rem 5rem 1.5rem;
    }

    /* ── Header ── */
    .app-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.85rem 0;
        border-bottom: 1px solid #2a2a2a;
        margin-bottom: 0.5rem;
    }
    .header-left {
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .header-left span.h-icon {
        font-size: 1.1rem;
    }
    .header-left span.h-name {
        font-size: 0.9rem;
        font-weight: 600;
        color: #e5e5e5;
        letter-spacing: -0.01em;
    }
    .header-right {
        display: flex;
        align-items: center;
        gap: 14px;
    }
    .header-right .h-badge {
        font-size: 0.68rem;
        color: #666;
        background: #2a2a2a;
        padding: 3px 10px;
        border-radius: 12px;
        font-weight: 500;
    }

    /* ── Welcome ── */
    .welcome {
        text-align: center;
        padding: 6rem 1rem 3rem;
    }
    .welcome h1 {
        font-size: 1.5rem;
        font-weight: 600;
        color: #e5e5e5;
        margin: 0 0 0.4rem 0;
        letter-spacing: -0.02em;
    }
    .welcome p {
        font-size: 0.85rem;
        color: #777;
        margin: 0 0 2rem 0;
        line-height: 1.5;
    }
    .prompt-hints {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        justify-content: center;
    }
    .prompt-hint {
        background: #242424;
        border: 1px solid #333;
        border-radius: 8px;
        padding: 0.45rem 0.85rem;
        font-size: 0.78rem;
        color: #999;
        cursor: default;
        transition: border-color 0.15s, color 0.15s;
    }
    .prompt-hint:hover {
        border-color: #555;
        color: #ccc;
    }

    /* ── Chat messages ── */
    [data-testid="stChatMessage"] {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        border-radius: 0 !important;
        padding: 0.6rem 0 !important;
        margin-bottom: 0 !important;
    }
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li,
    [data-testid="stChatMessage"] span {
        color: #d4d4d4 !important;
        font-size: 0.88rem !important;
        line-height: 1.65 !important;
    }
    [data-testid="stChatMessage"] strong {
        color: #e5e5e5 !important;
    }
    [data-testid="stChatMessage"] code {
        background: #2a2a2a !important;
        color: #ccc !important;
        padding: 1px 5px;
        border-radius: 4px;
        font-size: 0.82rem;
    }
    [data-testid="stChatMessage"] a {
        color: #8b8bff !important;
    }

    /* Separator between messages */
    [data-testid="stChatMessage"] + [data-testid="stChatMessage"] {
        border-top: 1px solid #2a2a2a !important;
    }

    /* Source chip */
    .source-chip {
        display: inline-block;
        background: #242424;
        border: 1px solid #333;
        color: #999 !important;
        padding: 2px 10px;
        border-radius: 6px;
        font-size: 0.72rem;
        margin: 2px;
        font-weight: 500;
    }

    /* Expander */
    .streamlit-expanderHeader {
        font-size: 0.78rem !important;
        color: #666 !important;
    }

    /* ── Thinking dots ── */
    .thinking {
        display: flex;
        align-items: center;
        gap: 8px;
        padding: 0.3rem 0;
    }
    .thinking-dots {
        display: flex;
        gap: 4px;
    }
    .thinking-dots span {
        width: 5px;
        height: 5px;
        background: #666;
        border-radius: 50%;
        animation: blink 1.4s infinite both;
    }
    .thinking-dots span:nth-child(2) { animation-delay: 0.2s; }
    .thinking-dots span:nth-child(3) { animation-delay: 0.4s; }
    @keyframes blink {
        0%, 80%, 100% { opacity: 0.2; transform: scale(0.8); }
        40% { opacity: 1; transform: scale(1); }
    }
    .thinking-text {
        font-size: 0.78rem;
        color: #555;
    }

    /* ── Chat input ── */
    [data-testid="stChatInput"] {
        background: #242424 !important;
        border: 1px solid #333 !important;
        border-radius: 12px !important;
    }
    [data-testid="stChatInput"] textarea {
        font-family: 'Inter', sans-serif !important;
        color: #d4d4d4 !important;
        font-size: 0.88rem !important;
    }
    [data-testid="stChatInput"] textarea::placeholder {
        color: #555 !important;
    }

    /* ── Upload area (in sidebar fallback) ── */
    [data-testid="stFileUploader"] {
        background: #242424;
        border-radius: 8px;
        padding: 0.5rem;
    }
    [data-testid="stFileUploader"] label { color: #999 !important; }

    /* Buttons */
    .stButton > button {
        background: #242424 !important;
        color: #999 !important;
        border: 1px solid #333 !important;
        border-radius: 8px !important;
        font-size: 0.8rem !important;
        font-weight: 500 !important;
        transition: all 0.15s !important;
    }
    .stButton > button:hover {
        background: #2a2a2a !important;
        border-color: #444 !important;
        color: #ccc !important;
    }

    /* Metric */
    [data-testid="stMetric"] { display: none; }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 4px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: #333; border-radius: 4px; }

    /* Dataframe */
    [data-testid="stDataFrame"] {
        border-radius: 8px;
        overflow: hidden;
        border: 1px solid #333;
    }

    /* Sidebar dark */
    section[data-testid="stSidebar"] { background: #1a1a1a; }
    section[data-testid="stSidebar"] * { color: #999 !important; }
    section[data-testid="stSidebar"] hr { border-color: #2a2a2a !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Session state defaults ────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "ingested_files" not in st.session_state:
    st.session_state.ingested_files = []
if "total_chunks" not in st.session_state:
    st.session_state.total_chunks = 0

# ── Header ────────────────────────────────────────────────────────────────────
header_right_html = ""
if st.session_state.ingested_files:
    n = len(st.session_state.ingested_files)
    header_right_html += f'<span class="h-badge">{n} doc{"s" if n != 1 else ""}</span>'

st.markdown(
    f"""
    <div class="app-header">
      <div class="header-left">
        <span class="h-icon">🛡️</span>
        <span class="h-name">PolicyAI</span>
      </div>
      <div class="header-right">
        {header_right_html}
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Upload + Clear row ───────────────────────────────────────────────────────
col_upload, col_clear = st.columns([4, 1])
with col_upload:
    uploaded_file = st.file_uploader("Upload PDF", type=["pdf"], label_visibility="collapsed")
with col_clear:
    if st.button("Clear", use_container_width=True):
        st.session_state.messages = []
        st.session_state.session_id = None
        st.rerun()

if uploaded_file:
    if st.button("Ingest", use_container_width=True):
        with st.spinner("Indexing…"):
            try:
                resp = requests.post(
                    f"{API_BASE}/ingest",
                    files={"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")},
                    timeout=300,
                )
                if resp.status_code == 200:
                    result = resp.json()
                    chunks = result["details"]["chunks_stored"]
                    st.session_state.ingested_files.append(uploaded_file.name)
                    st.session_state.total_chunks += chunks
                    st.success(f"Indexed {chunks} chunks")
                else:
                    st.error(f"Failed: {resp.text}")
            except requests.ConnectionError:
                st.error("API not reachable.")

# ── Welcome screen ────────────────────────────────────────────────────────────
if not st.session_state.messages:
    st.markdown(
        """
        <div class="welcome">
          <h1>What can I help you with?</h1>
          <p>Upload a policy PDF, then ask about coverage, exclusions, claims, or premiums.</p>
          <div class="prompt-hints">
            <span class="prompt-hint">What does my policy cover?</span>
            <span class="prompt-hint">List the exclusions</span>
            <span class="prompt-hint">How do I file a claim?</span>
            <span class="prompt-hint">Deductible details</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ── Chat history ──────────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg.get("tables"):
            for tbl in msg["tables"]:
                st.dataframe(tbl, use_container_width=True)

        if msg.get("sources"):
            with st.expander(f"{len(msg['sources'])} source{'s' if len(msg['sources']) > 1 else ''}", expanded=False):
                chips = ""
                for src in msg["sources"]:
                    label = src.get("section_title", src.get("chunk_id", "source"))
                    chips += f'<span class="source-chip">{label}</span>'
                st.markdown(chips, unsafe_allow_html=True)


# ── Thinking dots HTML ────────────────────────────────────────────────────────
THINKING_HTML = """
<div class="thinking">
  <div class="thinking-dots"><span></span><span></span><span></span></div>
  <span class="thinking-text">Thinking</span>
</div>
"""


# ── SSE stream parser ─────────────────────────────────────────────────────────
def parse_sse_stream(response):
    for line in response.iter_lines(decode_unicode=True):
        if line and line.startswith("data: "):
            try:
                yield json.loads(line[6:])
            except json.JSONDecodeError:
                continue


# ── Chat input ────────────────────────────────────────────────────────────────
if prompt := st.chat_input("Message PolicyAI…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        answer_placeholder = st.empty()
        tables_container = st.container()
        sources_container = st.container()

        # Show thinking animation
        answer_placeholder.markdown(THINKING_HTML, unsafe_allow_html=True)

        full_answer = ""
        tables = []
        sources = []

        try:
            with requests.post(
                f"{API_BASE}/query",
                json={"question": prompt, "session_id": st.session_state.session_id},
                stream=True,
                timeout=120,
            ) as resp:
                resp.raise_for_status()
                for event in parse_sse_stream(resp):
                    evt_type = event.get("type")

                    if evt_type == "session":
                        st.session_state.session_id = event.get("session_id")

                    elif evt_type == "token":
                        full_answer += event.get("content", "")
                        answer_placeholder.markdown(full_answer + " ▌")

                    elif evt_type == "tables":
                        tables = event.get("tables", [])

                    elif evt_type == "sources":
                        sources = event.get("sources", [])

                    elif evt_type == "error":
                        st.error(f"Error: {event.get('message', 'Unknown error')}")

                    elif evt_type == "done":
                        break

        except requests.ConnectionError:
            full_answer = "Cannot reach the API server. Make sure `python run.py` is running."
        except requests.HTTPError as e:
            full_answer = f"API error: {e}"

        answer_placeholder.markdown(full_answer)

        if tables:
            with tables_container:
                for tbl in tables:
                    st.dataframe(tbl, use_container_width=True)

        if sources:
            with sources_container:
                with st.expander(f"{len(sources)} source{'s' if len(sources) > 1 else ''}", expanded=False):
                    chips = ""
                    for src in sources:
                        label = src.get("section_title", src.get("chunk_id", "source"))
                        chips += f'<span class="source-chip">{label}</span>'
                    st.markdown(chips, unsafe_allow_html=True)

        st.session_state.messages.append(
            {"role": "assistant", "content": full_answer, "tables": tables, "sources": sources}
        )

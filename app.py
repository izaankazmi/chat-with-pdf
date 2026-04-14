from dotenv import load_dotenv
import os

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("Missing GROQ_API_KEY. Add it to your .env file!")

import streamlit as st
from pdf_processor import extract_text_from_pdf, split_text_into_chunks
from vector_store import store_embeddings, clear_embeddings
from chatbot import ask_pdf_question

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Chat With PDF",
    page_icon="📄",
    layout="centered"
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&display=swap');

    /* ── Base ─────────────────────────────────────────────────────────────── */
    html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background-color: #ffffff;
        font-family: 'DM Sans', sans-serif;
    }
    [data-testid="stHeader"] { background: transparent; }

    /* ── Typography ───────────────────────────────────────────────────────── */
    .app-title {
        font-family: 'DM Sans', sans-serif;
        font-size: 1.4rem;
        font-weight: 600;
        color: #1a1a2e;
        letter-spacing: -0.3px;
    }
    h1, h2, h3 {
        font-family: 'DM Sans', sans-serif !important;
        color: #1a1a2e !important;
    }
    h1 { font-size: 1.4rem !important; font-weight: 600 !important; }
    h2 { font-size: 1.1rem !important; font-weight: 500 !important; }
    h3 { font-size: 0.95rem !important; font-weight: 500 !important; }
    p, div, span, li, label {
        font-family: 'DM Sans', sans-serif;
        font-size: 15px;
        font-weight: 400;
        line-height: 1.65;
        color: #2c2c3e;
    }

    /* ── Main background ──────────────────────────────────────────────────── */
    [data-testid="stMain"] > div {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        background-color: #ffffff;
    }

    /* ── Divider ──────────────────────────────────────────────────────────── */
    hr {
        border: none;
        border-top: 1px solid #e8e8f0;
        margin: 1.25rem 0;
    }

    /* ── PDF pills ────────────────────────────────────────────────────────── */
    .pdf-pill {
        display: inline-block;
        background: #f0f4ff;
        border: 1px solid #c8d4f0;
        border-radius: 20px;
        padding: 3px 12px;
        font-size: 12px;
        font-weight: 500;
        color: #2a4080;
        margin: 2px;
    }

    /* ── Buttons ──────────────────────────────────────────────────────────── */
    .stButton > button {
        background-color: #f0f4ff;
        color: #2a4080;
        border: 1px solid #c8d4f0;
        border-radius: 8px;
        padding: 0.45rem 1rem;
        font-family: 'DM Sans', sans-serif;
        font-size: 14px;
        font-weight: 500;
        transition: all 0.18s ease;
        cursor: pointer;
        white-space: nowrap;
    }
    .stButton > button:hover {
        background-color: #e0e8ff;
        border-color: #a0b0d8;
        color: #1a2a60;
        transform: translateY(-1px);
    }
    .stButton > button:active {
        background-color: #d0daff;
        transform: translateY(0px);
    }

    /* ── Download button ──────────────────────────────────────────────────── */
    .stDownloadButton > button {
        background-color: transparent;
        color: #0d5c63;
        border: 1px solid #0d5c63;
        border-radius: 8px;
        font-family: 'DM Sans', sans-serif;
        font-size: 13px;
        font-weight: 500;
        padding: 0.35rem 0.9rem;
        transition: all 0.18s ease;
        white-space: nowrap;
    }
    .stDownloadButton > button:hover {
        background-color: #f0f9f9;
        color: #0a4a50;
    }

    /* ── File uploader ────────────────────────────────────────────────────── */
    [data-testid="stFileUploader"] {
        background-color: #f8f9ff;
        border: 1.5px dashed #c0cce8;
        border-radius: 12px;
        padding: 0.75rem 1rem;
    }
    [data-testid="stFileUploader"] p {
        color: #6070a0 !important;
        font-size: 14px;
    }

    /* ── Text input ───────────────────────────────────────────────────────── */
    .stTextInput > div > div > input {
        background-color: #f8f9ff;
        color: #1a1a2e;
        border: 1.5px solid #d0d8f0;
        border-radius: 12px;
        padding: 0.75rem 1.1rem;
        font-family: 'DM Sans', sans-serif;
        font-size: 15px;
        font-weight: 400;
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
        caret-color: #0d5c63;
    }
    .stTextInput > div > div > input:hover {
        border-color: #a0b0d8;
    }
    .stTextInput > div > div > input:focus {
        border-color: #0d5c63;
        box-shadow: 0 0 0 3px rgba(13, 92, 99, 0.12);
        outline: none;
        background-color: #ffffff;
    }
    .stTextInput > div > div > input::placeholder {
        color: #9098b8;
        font-size: 14px;
        font-weight: 300;
    }
    .stTextInput label {
        color: #5060a0 !important;
        font-size: 13px !important;
        font-weight: 500;
    }

    /* ── User bubble ──────────────────────────────────────────────────────── */
    .user-bubble {
        background-color: #0d5c63;
        color: #ffffff !important;
        padding: 0.85rem 1.25rem;
        border-radius: 18px 18px 4px 18px;
        margin: 0.75rem 0 0.75rem auto;
        max-width: 72%;
        width: fit-content;
        font-size: 15px;
        font-weight: 400;
        line-height: 1.7;
        box-shadow: 0 2px 8px rgba(13, 92, 99, 0.15);
    }
    .user-bubble p, .user-bubble span, .user-bubble div {
        color: #ffffff !important;
        font-size: 15px;
        line-height: 1.7;
        margin: 0;
        background-color: transparent;
    }

    /* ── Bot bubble ───────────────────────────────────────────────────────── */
    .bot-bubble {
        background-color: #f4f6fb;
        color: #1a1a2e !important;
        padding: 1rem 1.25rem;
        border-radius: 18px 18px 18px 4px;
        margin: 0.75rem auto 0.75rem 0;
        max-width: 72%;
        width: fit-content;
        font-size: 15px;
        font-weight: 400;
        line-height: 1.7;
        border: 1px solid #e0e4f0;
        box-shadow: 0 1px 4px rgba(0, 0, 0, 0.05);
    }
    .bot-bubble p, .bot-bubble span, .bot-bubble div {
        color: #1a1a2e !important;
        font-size: 15px;
        line-height: 1.7;
        margin: 0;
        background-color: transparent;
    }

    /* ── Source expander ──────────────────────────────────────────────────── */
    [data-testid="stExpander"] {
        background-color: #f8f9ff;
        border: 1px solid #e0e4f0;
        border-radius: 8px;
        margin-top: 0.25rem;
        margin-bottom: 1rem;
    }
    [data-testid="stExpander"] summary {
        color: #6070a0 !important;
        font-size: 13px;
        padding: 0.4rem 0.75rem;
    }
    .source-box {
        background-color: #ffffff;
        border: 1px solid #e8ecf8;
        border-radius: 6px;
        padding: 0.6rem 1rem;
        font-size: 13px;
        color: #6070a0;
        line-height: 1.6;
    }

    /* ── Spinner ──────────────────────────────────────────────────────────── */
    .stSpinner p {
        color: #0d5c63 !important;
        font-size: 14px;
    }

    /* ── Success / error ──────────────────────────────────────────────────── */
    [data-testid="stSuccess"] {
        background-color: #f0faf8;
        border-left: 4px solid #0d5c63;
        color: #1a1a2e;
        border-radius: 6px;
    }
    [data-testid="stError"] { border-radius: 6px; }

    /* ── Scrollbar ────────────────────────────────────────────────────────── */
    ::-webkit-scrollbar { width: 5px; }
    ::-webkit-scrollbar-track { background: #f4f6fb; }
    ::-webkit-scrollbar-thumb { background: #c0cce8; border-radius: 3px; }
    ::-webkit-scrollbar-thumb:hover { background: #0d5c63; }

    /* ── Hide Streamlit branding ──────────────────────────────────────────── */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    *:focus { outline: none; }
</style>
""", unsafe_allow_html=True)

# ── Session state ──────────────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "processed_pdfs" not in st.session_state:
    st.session_state.processed_pdfs = {}
if "last_query" not in st.session_state:
    st.session_state.last_query = ""
if "show_upload" not in st.session_state:
    st.session_state.show_upload = True

# ── Top banner ─────────────────────────────────────────────────────────────────
col1, col2, col3 = st.columns([4, 3, 3])

with col1:
    st.markdown("<div class='app-title'>📄 Chat With PDF</div>",
                unsafe_allow_html=True)

with col2:
    if st.session_state.processed_pdfs:
        pills = " ".join([
            f"<span class='pdf-pill'>📄 {name}</span>"
            for name in st.session_state.processed_pdfs.keys()
        ])
        st.markdown(pills, unsafe_allow_html=True)

with col3:
    bcol1, bcol2 = st.columns([3, 2])
    with bcol1:
        if st.button("+ PDF", key="upload_btn"):
            st.session_state.show_upload = not st.session_state.show_upload
    with bcol2:
        if st.button("🗑 Clear", key="clear_btn"):
            clear_embeddings()
            st.session_state.chat_history = []
            st.session_state.processed_pdfs = {}
            st.session_state.last_query = ""
            st.session_state.show_upload = True
            st.rerun()

st.markdown("---")

# ── Upload area ────────────────────────────────────────────────────────────────
if st.session_state.show_upload:
    uploaded_pdfs = st.file_uploader(
        "Upload your PDF(s) to get started",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    if uploaded_pdfs:
        for uploaded_pdf in uploaded_pdfs:
            if uploaded_pdf.name not in st.session_state.processed_pdfs:
                with st.spinner(f"Processing {uploaded_pdf.name}..."):
                    text = extract_text_from_pdf(uploaded_pdf)
                    if not text or not text.strip():
                        st.error(f"No readable text found in {uploaded_pdf.name}")
                    else:
                        chunks = split_text_into_chunks(text)
                        store_embeddings(chunks, pdf_name=uploaded_pdf.name)
                        page_count = len(text.split("\f")) + 1
                        st.session_state.processed_pdfs[uploaded_pdf.name] = {
                            "chunks": len(chunks),
                            "pages": page_count
                        }
                        st.success(f"✅ {uploaded_pdf.name} ready!")
        st.session_state.show_upload = False
        st.rerun()

    st.markdown("---")

# ── Chat history ───────────────────────────────────────────────────────────────
if not st.session_state.chat_history and not st.session_state.processed_pdfs:
    st.markdown("""
    <div style='text-align:center; padding:4rem 0;'>
        <div style='font-size:2.5rem; margin-bottom:1rem;'>📄</div>
        <div style='font-size:1.1rem; font-weight:500; color:#1a1a2e;'>
            Upload a PDF to start chatting
        </div>
        <div style='font-size:0.875rem; color:#9098b8; margin-top:0.5rem;'>
            Ask questions, get summaries, find key information
        </div>
    </div>
    """, unsafe_allow_html=True)

elif not st.session_state.chat_history and st.session_state.processed_pdfs:
    st.markdown("""
    <div style='text-align:center; padding:4rem 0;'>
        <div style='font-size:1.1rem; font-weight:500; color:#1a1a2e;'>
            PDF ready — ask your first question below
        </div>
        <div style='font-size:0.875rem; color:#9098b8; margin-top:0.5rem;'>
            Type your question in the box below
        </div>
    </div>
    """, unsafe_allow_html=True)

else:
    for entry in st.session_state.chat_history:
        st.markdown(f"<div class='user-bubble'>{entry['question']}</div>",
                    unsafe_allow_html=True)
        st.markdown(f"<div class='bot-bubble'>{entry['answer']}</div>",
                    unsafe_allow_html=True)
        if entry.get("source"):
            with st.expander("View source"):
                st.markdown(f"<div class='source-box'>{entry['source']}</div>",
                            unsafe_allow_html=True)

    chat_export = "\n\n".join([
        f"Q: {e['question']}\nA: {e['answer']}"
        for e in st.session_state.chat_history
    ])
    st.download_button(
        label="⬇️ Download chat history",
        data=chat_export,
        file_name="chat_history.txt",
        mime="text/plain"
    )

st.markdown("---")

# ── Question input ─────────────────────────────────────────────────────────────
if st.session_state.processed_pdfs:
    query = st.text_input(
        "Ask a question",
        placeholder="Ask anything about your PDF...",
        label_visibility="collapsed",
        key="query_input"
    )

    if query and query != st.session_state.last_query:
        with st.spinner("Thinking..."):
            result = ask_pdf_question(query)
            if isinstance(result, tuple):
                answer, source = result
            else:
                answer = result
                source = None

        st.session_state.last_query = query
        st.session_state.chat_history.append({
            "question": query,
            "answer": answer,
            "source": source
        })
        st.rerun()
else:
    st.markdown("""
    <div style='text-align:center; padding:2rem 0;'>
        <div style='font-size:0.9rem; color:#9098b8;'>
            👆 Upload a PDF using the button above to get started
        </div>
    </div>
    """, unsafe_allow_html=True)
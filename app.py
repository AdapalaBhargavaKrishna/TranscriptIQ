import base64
import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from pydub import AudioSegment
from langchain_text_splitters import RecursiveCharacterTextSplitter

from utils.audio_processor import process_input
from core.transcriber import transcribe_all, WHISPER_MODEL, SARVAM_MODEL
from core.llm import get_llm_settings
from core.summarize import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question

load_dotenv()

ASSETS_DIR = Path(__file__).parent / "assets"
ICON_PATH = ASSETS_DIR / "logo_icon.png"
WORDMARK_PATH = ASSETS_DIR / "logo_horizontal.png"


@st.cache_data
def _image_b64(path: Path) -> str | None:
    if not path.exists():
        return None
    return base64.b64encode(path.read_bytes()).decode()


wordmark_b64 = _image_b64(WORDMARK_PATH)

st.set_page_config(
    page_title="TranscriptIQ • Audio Intelligence",
    page_icon=str(ICON_PATH) if ICON_PATH.exists() else "⚡",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Styling — only styles custom HTML blocks (cards, nav, chips, tabs, buttons).
# Native widget contrast comes from .streamlit/config.toml (base="light"),
# so we don't fight Streamlit's own theming with blanket overrides.
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', -apple-system, sans-serif; }

    .stApp {
        background-color: #f8fafc;
        background-image:
            radial-gradient(at 10% 10%, rgba(194, 102, 45, 0.08) 0px, transparent 40%),
            radial-gradient(at 90% 90%, rgba(194, 102, 45, 0.06) 0px, transparent 40%),
            radial-gradient(at 50% 50%, rgba(163, 79, 30, 0.05) 0px, transparent 60%);
    }

    .nav-bar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 14px 28px;
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 18px;
        margin-bottom: 24px;
        box-shadow: 0 4px 20px -2px rgba(194, 102, 45, 0.10);
    }
    .brand-wrap { display: flex; align-items: center; gap: 12px; }
    .brand-logo-img { height: 46px; width: auto; display: block; }
    .brand-icon {
        width: 38px; height: 38px;
        background: linear-gradient(135deg, #C2662D 0%, #A34F1E 100%);
        border-radius: 12px;
        display: flex; align-items: center; justify-content: center;
        color: #ffffff;
        font-weight: 800; font-size: 1.15rem;
        box-shadow: 0 6px 14px rgba(194, 102, 45, 0.35);
    }
    .brand-title {
        font-size: 1.25rem; font-weight: 800; letter-spacing: -0.02em;
        background: linear-gradient(135deg, #8A4420 0%, #C2662D 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .brand-sub { font-size: 0.78rem; color: #64748b; margin: 0; }

    .saas-card {
        background: #ffffff;
        border-radius: 18px;
        border: 1px solid #e2e8f0;
        padding: 24px;
        box-shadow: 0 2px 8px -2px rgba(15, 23, 42, 0.05);
        margin-bottom: 20px;
    }

    .metric-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 24px; }
    .metric-card {
        background: #ffffff; border-radius: 16px; padding: 16px 20px;
        border: 1px solid #e2e8f0; box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
        position: relative; overflow: hidden;
    }
    .metric-card::before {
        content: ''; position: absolute; top: 0; left: 0; right: 0; height: 3px;
        background: linear-gradient(90deg, #C2662D, #E8955A);
    }
    .metric-tag { font-size: 0.72rem; font-weight: 700; letter-spacing: 0.06em; color: #64748b; text-transform: uppercase; margin-bottom: 4px; }
    .metric-num { font-size: 1.55rem; font-weight: 800; color: #0f172a; }

    .chip {
        display: inline-flex; align-items: center; padding: 4px 12px;
        font-size: 0.75rem; font-weight: 700; border-radius: 9999px;
    }
    .chip-orange { background: #fdf1e9; color: #A34F1E; border: 1px solid #f0c9a8; }
    .chip-green  { background: #f0fdf4; color: #15803d; border: 1px solid #bbf7d0; }
    .chip-amber  { background: #fef2f2; color: #b91c1c; border: 1px solid #fecaca; }

    .pipeline-row {
        display: flex; justify-content: space-between; align-items: center;
        border-bottom: 1px dashed #e2e8f0; padding: 7px 0; font-size: 0.82rem;
    }
    .pipeline-row:last-child { border-bottom: none; }
    .pipeline-label { color: #64748b; }
    .pipeline-value { font-weight: 700; color: #C2662D; }

    .stButton>button {
        border-radius: 12px; font-weight: 700; padding: 12px 24px; border: none;
        color: #ffffff; background: linear-gradient(135deg, #C2662D 0%, #A34F1E 100%);
        box-shadow: 0 6px 18px rgba(194, 102, 45, 0.35);
        transition: all 0.2s ease;
    }
    .stButton>button:hover { transform: translateY(-2px); box-shadow: 0 10px 22px rgba(194, 102, 45, 0.45); }
    .stButton>button p { color: #ffffff; }

    .stTabs [data-baseweb="tab-list"] { background-color: #f1f5f9; padding: 6px; border-radius: 14px; gap: 6px; }
    .stTabs [data-baseweb="tab"] { border-radius: 10px; padding: 10px 22px; font-weight: 700; color: #64748b; background-color: transparent; }
    .stTabs [aria-selected="true"] { background-color: #ffffff; box-shadow: 0 4px 12px rgba(15, 23, 42, 0.08); }
    .stTabs [aria-selected="true"] p { color: #C2662D; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
DEFAULTS = {
    "result": None,        # dict: title/transcript/summary/action_items/key_decisions/open_questions
    "metrics": None,       # dict: duration_s / words / chunks / language
    "rag_chain": None,
    "chat_thread": [],     # list of (role, text)
    "processing": False,
}
for key, val in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = val


def reset_results():
    st.session_state.result = None
    st.session_state.metrics = None
    st.session_state.rag_chain = None
    st.session_state.chat_thread = []


# ---------------------------------------------------------------------------
# Top nav bar
# ---------------------------------------------------------------------------
llm_settings = get_llm_settings()
llm_ready = bool(llm_settings["has_api_key"])
llm_label = f"{llm_settings['provider']} / {llm_settings['model']}"
key_chip = (
    f'<span class="chip chip-green">● {llm_settings["provider"]} Connected</span>'
    if llm_ready else
    f'<span class="chip chip-amber">● {llm_settings["key_env"]} Missing</span>'
)

if wordmark_b64:
    brand_html = f'<img class="brand-logo-img" src="data:image/png;base64,{wordmark_b64}" alt="TranscriptIQ"/>'
else:
    # Fallback if assets/logo_horizontal.png hasn't been added to the repo yet.
    brand_html = """
        <div class="brand-icon">⚡</div>
        <div>
            <p class="brand-title">TranscriptIQ</p>
            <p class="brand-sub">Video/audio → transcript → summary → chat</p>
        </div>
    """

st.markdown(f"""
<div class="nav-bar">
    <div class="brand-wrap">
        {brand_html}
    </div>
    <div style="display: flex; gap: 10px;">
        {key_chip}
        <span class="chip chip-orange">Whisper + {llm_label}</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
col_controls, col_workspace = st.columns([1, 2.2], gap="large")

with col_controls:
    st.markdown("""
    <div class="saas-card">
        <div style="font-size: 1.05rem; font-weight: 800; margin-bottom: 4px; color: #0f172a;">Ingest Media</div>
        <p style="font-size: 0.82rem; color: #64748b; margin-bottom: 16px;">Feed a video/audio URL or a local file to transcribe and index.</p>
    """, unsafe_allow_html=True)

    source_type = st.radio("Source", ["YouTube URL", "Upload file"], horizontal=True, label_visibility="collapsed")

    youtube_url = None
    uploaded_file = None
    if source_type == "YouTube URL":
        youtube_url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...", label_visibility="collapsed")
    else:
        uploaded_file = st.file_uploader(
            "Audio / video file",
            type=["mp3", "wav", "m4a", "mp4", "mov", "mkv", "webm", "aac", "flac"],
            label_visibility="collapsed",
        )

    language = st.selectbox(
        "Language",
        ["english", "hinglish"],
        help="english → local Whisper model. hinglish → Sarvam AI (translates to English while transcribing).",
    )

    chunk_size = st.select_slider(
        "Vector chunk size (characters)",
        options=[300, 500, 800, 1000],
        value=500,
        help="Size of each text chunk stored in the vector index. Smaller chunks give more precise retrieval; larger chunks give more context per match.",
    )

    missing_keys = []
    if not llm_ready:
        missing_keys.append(str(llm_settings["key_env"]))
    if language == "hinglish" and not os.getenv("SARVAM_API_KEY"):
        missing_keys.append("SARVAM_API_KEY")
    if missing_keys:
        st.warning("Missing from environment / .env: " + ", ".join(missing_keys))

    run_clicked = st.button(
        "Transcribe & Build Index",
        type="primary",
        use_container_width=True,
        disabled=st.session_state.processing,
    )

    if st.session_state.result:
        if st.button("Clear results", use_container_width=True):
            reset_results()
            st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)

    engine_label = f"Whisper ({WHISPER_MODEL})" if language == "english" else f"Sarvam AI ({SARVAM_MODEL})"
    st.markdown(f"""
    <div class="saas-card">
        <div style="font-size: 0.88rem; font-weight: 800; color: #0f172a; margin-bottom: 8px;">Active Pipeline</div>
        <div class="pipeline-row"><span class="pipeline-label">Transcription</span><span class="pipeline-value">{engine_label}</span></div>
        <div class="pipeline-row"><span class="pipeline-label">Vector database</span><span class="pipeline-value">Chroma (persistent)</span></div>
        <div class="pipeline-row"><span class="pipeline-label">Summarization / chat LLM</span><span class="pipeline-value">Mistral (mistral-small-latest)</span></div>
        <div class="pipeline-row"><span class="pipeline-label">Retrieval</span><span class="pipeline-value">Similarity, k=4</span></div>
    </div>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def resolve_source() -> str:
    if source_type == "YouTube URL":
        if not youtube_url or not youtube_url.strip():
            raise ValueError("Please paste a video URL.")
        return youtube_url.strip()

    if uploaded_file is None:
        raise ValueError("Please upload a file.")

    suffix = os.path.splitext(uploaded_file.name)[1] or ".bin"
    tmp_dir = tempfile.mkdtemp(prefix="transcriptiq_")
    tmp_path = os.path.join(tmp_dir, "input" + suffix)
    with open(tmp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return tmp_path


def compute_duration_seconds(chunk_paths: list) -> float:
    total_ms = 0
    for path in chunk_paths:
        try:
            total_ms += len(AudioSegment.from_wav(path))
        except Exception:
            pass
    return total_ms / 1000.0


def run_pipeline(source: str, lang: str, chunk_size: int) -> tuple:
    with st.status("Analyzing media...", expanded=True) as status:
        status.write("Preparing audio (download/convert + chunk)...")
        chunks = process_input(source)
        duration_s = compute_duration_seconds(chunks)

        status.write(f"Transcribing {len(chunks)} chunk(s) with {'Sarvam AI' if lang == 'hinglish' else 'Whisper'}...")
        transcript = transcribe_all(chunks, language=lang)

        status.write("Generating title...")
        title = generate_title(transcript)

        status.write("Summarizing transcript...")
        summary = summarize(transcript)

        status.write("Extracting action items, decisions, and open questions...")
        action_items = extract_action_items(transcript)
        decisions = extract_key_decisions(transcript)
        questions = extract_questions(transcript)

        status.write("Building vector index for chat...")
        rag_chain = build_rag_chain(transcript, chunk_size=chunk_size)

        splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=50)
        chunk_count = len(splitter.split_text(transcript))

        status.update(label="Media parsed and vectors indexed.", state="complete", expanded=False)

    result = {
        "title": title,
        "transcript": transcript,
        "summary": summary,
        "action_items": action_items,
        "key_decisions": decisions,
        "open_questions": questions,
    }
    metrics = {
        "duration_s": duration_s,
        "words": len(transcript.split()),
        "chunks": chunk_count,
        "language": lang,
    }
    return result, metrics, rag_chain


if run_clicked:
    try:
        source = resolve_source()
    except ValueError as e:
        st.warning(str(e))
        source = None

    if source:
        reset_results()
        st.session_state.processing = True
        try:
            result, metrics, rag_chain = run_pipeline(source, language, chunk_size)
            st.session_state.result = result
            st.session_state.metrics = metrics
            st.session_state.rag_chain = rag_chain
        except Exception as e:
            st.error(f"Pipeline failed: {e}")
        finally:
            st.session_state.processing = False

# ---------------------------------------------------------------------------
# Workspace
# ---------------------------------------------------------------------------
with col_workspace:
    result = st.session_state.result
    metrics = st.session_state.metrics

    if not result:
        st.markdown("""
        <div class="saas-card" style="text-align: center; padding: 70px 24px;">
            <div style="width: 58px; height: 58px; line-height: 58px; border-radius: 16px; background: linear-gradient(135deg, #fdf1e9, #fff4ec); color: #A34F1E; margin: 0 auto 16px; font-size: 1.7rem;">🎙️</div>
            <h2 style="font-size: 1.4rem; font-weight: 800; margin-bottom: 6px; color: #0f172a;">Ready for ingest</h2>
            <p style="color: #64748b; font-size: 0.9rem; max-width: 440px; margin: 0 auto;">Add a video/audio URL or upload a file on the left, then click <strong>Transcribe &amp; Build Index</strong>.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        mins, secs = divmod(int(metrics["duration_s"]), 60)
        st.markdown(f"""
        <div class="metric-grid">
            <div class="metric-card"><div class="metric-tag">Duration</div><div class="metric-num">{mins}:{secs:02d}</div></div>
            <div class="metric-card"><div class="metric-tag">Total Words</div><div class="metric-num">{metrics['words']:,}</div></div>
            <div class="metric-card"><div class="metric-tag">Vector Chunks</div><div class="metric-num">{metrics['chunks']}</div></div>
            <div class="metric-card"><div class="metric-tag">Language</div><div class="metric-num" style="font-size: 1.15rem;">{metrics['language'].title()}</div></div>
        </div>
        """, unsafe_allow_html=True)

        tab_overview, tab_transcript, tab_chat = st.tabs(["Overview", "Transcript", "Chat"])

        with tab_overview:
            st.markdown('<span class="chip chip-orange">Generated Title</span>', unsafe_allow_html=True)
            st.subheader(result["title"])

            with st.container(border=True):
                st.markdown("**Summary**")
                st.markdown(result["summary"])

            with st.container(border=True):
                st.markdown("**Action Items**")
                st.markdown(result["action_items"])

            with st.container(border=True):
                st.markdown("**Key Decisions**")
                st.markdown(result["key_decisions"])

            with st.container(border=True):
                st.markdown("**Open Questions**")
                st.markdown(result["open_questions"])

        with tab_transcript:
            with st.container(border=True):
                st.text_area("Full transcript", result["transcript"], height=420, label_visibility="collapsed")
            st.download_button(
                "Download transcript (.txt)",
                data=result["transcript"],
                file_name="transcript.txt",
                mime="text/plain",
            )

        with tab_chat:
            with st.container(border=True):
                st.markdown("Ask questions grounded in this transcript's vector index. Answers come only from retrieved passages.")

            for role, text in st.session_state.chat_thread:
                with st.chat_message(role):
                    st.markdown(text)

            question = st.chat_input("Ask a question about this recording...")
            if question:
                st.session_state.chat_thread.append(("user", question))
                with st.chat_message("user"):
                    st.markdown(question)

                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        try:
                            answer = ask_question(st.session_state.rag_chain, question)
                        except Exception as e:
                            answer = f"Error answering question: {e}"
                    st.markdown(answer)
                st.session_state.chat_thread.append(("assistant", answer))
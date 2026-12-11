import os
import re
import tempfile
from html import escape
from pathlib import Path

import streamlit as st

from core.llm import get_llm_settings
from core.transcriber import transcribe_all, WHISPER_MODEL, SARVAM_MODEL

ASSETS_DIR = Path(__file__).parent / "assets"
ICON_PATH = ASSETS_DIR / "logo_icon.png"
UI_STYLES = ASSETS_DIR / "workspace.css"

st.set_page_config(
    page_title="TranscriptIQ | Recording workspace",
    page_icon=str(ICON_PATH) if ICON_PATH.exists() else "🎙️",
    layout="wide",
)

st.html(f"<style>{UI_STYLES.read_text(encoding='utf-8')}</style>")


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


llm_settings = get_llm_settings()
llm_ready = bool(llm_settings["has_api_key"])
provider = escape(str(llm_settings["provider"]))
model = escape(str(llm_settings["model"]))
connection = f"{provider} connected" if llm_ready else "API key required"
connection_style = "is-connected" if llm_ready else "needs-key"

st.html(f"""
<header class="studio-header">
    <div class="studio-brand"><span class="studio-mark" aria-hidden="true">≋</span>Transcript<span>IQ</span></div>
    <span class="studio-path">/ &nbsp; Recording studio</span>
    <span class="studio-service {connection_style}"><i></i>{connection}</span>
</header>
""")

if not st.session_state.result:
    st.html("""
    <section class="studio-intro">
        <p class="studio-kicker">TRANSCRIPTION STUDIO</p>
        <h1>Find the signal<span>.</span></h1>
        <p>Turn a recording into a transcript, a brief, and answers you can work with.</p>
    </section>
    """)

column_widths = [1, 2.1] if st.session_state.result else [1.45, 1]
col_controls, col_workspace = st.columns(column_widths, gap="medium")

with col_controls:
    with st.container(border=True, key="source_panel"):
        st.subheader("New analysis")
        source_type = st.segmented_control(
            "Recording source", ["YouTube URL", "Upload file"],
            default="YouTube URL", selection_mode="single", width="stretch",
            label_visibility="collapsed",
        ) or "YouTube URL"

        youtube_url = None
        uploaded_file = None
        if source_type == "YouTube URL":
            youtube_url = st.text_input(
                "YouTube link", placeholder="Paste a youtube.com or youtu.be link",
            )
        else:
            uploaded_file = st.file_uploader(
                "Audio or video file",
                type=["mp3", "wav", "m4a", "mp4", "mov", "mkv", "webm", "aac", "flac"],
            )
            if uploaded_file is None:
                st.caption("Common formats include MP3, WAV, M4A, MP4, and MOV.")

        language = st.selectbox(
            "Spoken language", ["english", "hinglish"], format_func=str.title,
            help="English uses local Whisper. Hinglish uses Sarvam AI and transcribes into English.",
        )

        with st.expander("Advanced settings"):
            chunk_size = st.select_slider(
                "Index chunk size (characters)", options=[300, 500, 800, 1000], value=500,
                help="Smaller chunks give more precise retrieval. Larger chunks provide more context.",
            )
            engine_label = f"Whisper ({WHISPER_MODEL})" if language == "english" else f"Sarvam AI ({SARVAM_MODEL})"
            st.caption(f"Transcription · {engine_label}")
            st.html(f'<p class="model-details">Summary and chat · {provider} / {model}</p>')
            st.caption("Vector index · Chroma · 4 passages per query")

        missing_keys = []
        if not llm_ready:
            missing_keys.append(str(llm_settings["key_env"]))
        if language == "hinglish" and not os.getenv("SARVAM_API_KEY"):
            missing_keys.append("SARVAM_API_KEY")
        if missing_keys:
            st.warning("Missing environment variables: " + ", ".join(missing_keys))

        run_clicked = st.button(
            "Analyze recording", icon=":material/arrow_forward:", type="primary", width="stretch",
            disabled=st.session_state.processing,
        )
        if st.session_state.result and st.button("Clear results", width="stretch"):
            reset_results()
            st.rerun()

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
    from pydub import AudioSegment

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
        from utils.audio_processor import process_input

        chunks = process_input(source)
        duration_s = compute_duration_seconds(chunks)

        status.write(f"Transcribing {len(chunks)} chunk(s) with {'Sarvam AI' if lang == 'hinglish' else 'Whisper'}...")
        transcript = transcribe_all(chunks, language=lang)

        status.write("Generating title...")
        from core.summarize import generate_title, summarize

        title = generate_title(transcript)

        status.write("Summarizing transcript...")
        summary = summarize(transcript)

        status.write("Extracting action items, decisions, and open questions...")
        from core.extractor import extract_action_items, extract_key_decisions, extract_questions

        action_items = extract_action_items(transcript)
        decisions = extract_key_decisions(transcript)
        questions = extract_questions(transcript)

        status.write("Building vector index for chat...")
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        from core.rag_engine import build_rag_chain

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


# ---------------------------------------------------------------------------
# Workspace
# ---------------------------------------------------------------------------
with col_workspace:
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
            if st.session_state.result:
                st.rerun()

    result = st.session_state.result
    metrics = st.session_state.metrics

    if not result:
        st.html("""
        <aside class="studio-monitor" aria-labelledby="monitor-title">
            <div class="monitor-display">
                <span class="monitor-status"><i></i>Waiting for a recording</span>
                <div class="signal-grid" aria-hidden="true">
                    <div class="signal-orbit"></div>
                    <div class="signal-bars">
                        <i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i>
                        <i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i>
                    </div>
                </div>
            </div>
            <div class="monitor-body">
                <h2 id="monitor-title">From recording to insight</h2>
                <ul class="monitor-outputs">
                    <li><span class="output-icon" aria-hidden="true">≡</span><div><strong>Transcript</strong><span>Search and download the full text</span></div></li>
                    <li><span class="output-icon" aria-hidden="true">◫</span><div><strong>Brief</strong><span>Review decisions and action items</span></div></li>
                    <li><span class="output-icon" aria-hidden="true">↗</span><div><strong>Ask</strong><span>Get answers from the recording</span></div></li>
                </ul>
            </div>
        </aside>
        """)
    else:
        st.html('<p class="studio-kicker result-kicker">ANALYSIS READY</p>')
        st.title(result["title"])
        mins, secs = divmod(int(metrics["duration_s"]), 60)
        st.html(f"""
        <div class="metric-grid">
            <div class="metric-card"><div class="metric-tag">Duration</div><div class="metric-num">{mins}:{secs:02d}</div></div>
            <div class="metric-card"><div class="metric-tag">Total Words</div><div class="metric-num">{metrics['words']:,}</div></div>
            <div class="metric-card"><div class="metric-tag">Vector Chunks</div><div class="metric-num">{metrics['chunks']}</div></div>
            <div class="metric-card"><div class="metric-tag">Language</div><div class="metric-num" style="font-size: 1.15rem;">{metrics['language'].title()}</div></div>
        </div>
        """)

        tab_overview, tab_transcript, tab_chat = st.tabs(["Brief", "Transcript", "Ask"])

        with tab_overview:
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
            search = st.text_input("Find in transcript", placeholder="Enter a word or phrase")
            query = search.strip()
            if query:
                transcript = result["transcript"]
                matches = list(re.finditer(re.escape(query), transcript, re.IGNORECASE))
                st.caption(f"{len(matches):,} {'match' if len(matches) == 1 else 'matches'}")
                if len(matches) > 20:
                    st.caption("Showing the first 20 matches.")
                for match in matches[:20]:
                    start = max(0, match.start() - 70)
                    end = min(len(transcript), match.end() + 70)
                    before = escape(transcript[start:match.start()])
                    term = escape(match.group())
                    after = escape(transcript[match.end():end])
                    prefix = "…" if start else ""
                    suffix = "…" if end < len(transcript) else ""
                    st.html(f'<p class="transcript-match">{prefix}{before}<mark>{term}</mark>{after}{suffix}</p>')
            else:
                with st.container(border=True):
                    st.text_area("Full transcript", result["transcript"], height=420, label_visibility="collapsed")
            st.download_button(
                "Download transcript (.txt)",
                data=result["transcript"],
                file_name="transcript.txt",
                mime="text/plain",
            )

        with tab_chat:
            st.caption("Ask about the recording. Answers use passages retrieved from the transcript.")

            for role, text in st.session_state.chat_thread:
                with st.chat_message(role):
                    st.markdown(text)

            suggestion = None
            if not st.session_state.chat_thread:
                st.caption("Try a question")
                for prompt in ("What are the key takeaways?", "What should happen next?"):
                    if st.button(prompt, key=prompt, width="stretch"):
                        suggestion = prompt

            question = st.chat_input("Ask about this recording") or suggestion
            if question:
                st.session_state.chat_thread.append(("user", question))
                with st.chat_message("user"):
                    st.markdown(question)

                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        try:
                            from core.rag_engine import ask_question

                            answer = ask_question(st.session_state.rag_chain, question)
                        except Exception as e:
                            answer = f"Error answering question: {e}"
                    st.markdown(answer)
                st.session_state.chat_thread.append(("assistant", answer))

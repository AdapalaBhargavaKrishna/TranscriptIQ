<p align="center">
  <img src="assets/logo_horizontal.png" alt="TranscriptIQ" width="360"/>
</p>

# TranscriptIQ

**RAG-powered video & audio intelligence tool.** Feed it a YouTube link or a local audio/video file, and it transcribes, summarizes, and lets you chat with the content — all grounded in the actual transcript.

![TranscriptIQ preview](https://adapalabhargavakrishna.github.io/Web-Development/Portfolio/assets/transcriptiq.png)

Live demo: *(not deployed — run locally, see below)*
Repo: https://github.com/AdapalaBhargavaKrishna/TranscriptIQ

---

## What it does

1. **Ingest** — paste a YouTube URL or upload a local audio/video file (mp3, wav, m4a, mp4, mov, mkv, webm, aac, flac).
2. **Transcribe** — English audio runs through a local Whisper model; Hinglish audio is routed to Sarvam AI's speech-to-text-translate API, which transcribes and translates to English in one pass.
3. **Understand** — the transcript is chunked and summarized with a map-reduce chain (each chunk summarized independently, then combined into one coherent summary), plus dedicated extraction passes for action items, key decisions, and open questions.
4. **Chat** — the transcript is embedded into a persistent ChromaDB vector store using HuggingFace sentence embeddings, and a LangChain LCEL retrieval chain answers follow-up questions grounded only in retrieved passages — not the model's general knowledge.

Everything runs through a Streamlit dashboard: an ingest panel on the left, and tabs for Overview / Transcript / Chat on the right, with live metrics (duration, word count, chunk count, language).

---

## Architecture

```
Source (YouTube URL / local file)
        │
        ▼
  Audio Processor  ──► yt-dlp (download) + pydub/ffmpeg (chunk & convert)
        │
        ▼
  Transcriber       ──► Whisper (local, English)  or  Sarvam AI (Hinglish → English)
        │
        ▼
  Transcript (raw text)
        │
   ┌────┴─────────────────────────────┐
   ▼                                  ▼
Summarization &                 Vector Store
Extraction Chains                (ChromaDB +
(map-reduce summary,             HuggingFace
 action items, decisions,        embeddings)
 open questions)                       │
   │                                  ▼
   │                          RAG Chat (LangChain LCEL)
   ▼                                  │
        Streamlit UI  ◄───────────────┘
```

The LLM layer is provider-agnostic via `langchain.chat_models.init_chat_model` — Mistral AI and Groq are both wired in and selectable through environment variables, with the rest of the pipeline (summarization, extraction, RAG chat) written against the same interface regardless of provider.

---

## Tech stack

| Layer | Tools |
|---|---|
| UI | Streamlit |
| Transcription | OpenAI Whisper (local), Sarvam AI (Hinglish) |
| Audio processing | yt-dlp, pydub, ffmpeg-python |
| LLM orchestration | LangChain (LCEL), Mistral AI, Groq |
| RAG / Vector store | ChromaDB, HuggingFace sentence-transformers |
| Language | Python |

---

## Project structure

```
TranscriptIQ/
├── app.py                  # Streamlit UI entrypoint
├── main.py                 # CLI/script pipeline entrypoint
├── core/
│   ├── llm.py               # Provider-agnostic LLM getter (Mistral / Groq)
│   ├── transcriber.py        # Whisper + Sarvam AI transcription
│   ├── summarize.py          # Map-reduce summarization chain
│   ├── extractor.py           # Action items / decisions / questions extraction
│   ├── vector_store.py       # ChromaDB + HuggingFace embeddings
│   └── rag_engine.py          # RAG chain construction & querying
├── utils/
│   └── audio_processor.py     # Source resolution, download, chunking
├── vector_db/                # Persistent Chroma store (generated)
└── .streamlit/config.toml    # Streamlit theme config
```

---

## Setup

### 1. Clone & install

```bash
git clone https://github.com/AdapalaBhargavaKrishna/TranscriptIQ.git
cd TranscriptIQ
pip install -r Requirements.txt
```

### 2. Configure environment

Create a `.env` file in the project root:

```env
# LLM provider — choose one
LLM_PROVIDER=groq              # or "mistralai"
LLM_MODEL=openai/gpt-oss-120b  # or "mistral-small-latest"

GROQ_API_KEY=your_groq_key
MISTRAL_API_KEY=your_mistral_key

# Required only for Hinglish transcription
SARVAM_API_KEY=your_sarvam_key
```

The app surfaces missing keys directly in the UI before you run a pipeline.

### 3. Run

```bash
streamlit run app.py
```

Or run the pipeline directly from the CLI via `main.py`.

---

## Notes

- Whisper model size defaults to `small` (configurable via `WHISPER_MODEL` env var).
- Hinglish audio is sliced into ≤25s pieces before being sent to Sarvam AI's sync API, which rejects longer clips.
- The vector chunk size for retrieval is adjustable from the UI (300–1000 characters) — smaller chunks trade context for retrieval precision.
- The Chroma vector store persists to disk under `vector_db/`, excluded from git via `.gitignore`.

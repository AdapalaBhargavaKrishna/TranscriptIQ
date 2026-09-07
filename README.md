# TranscriptIQ
TranscriptIQ turns a YouTube URL or local audio/video file into a chatable knowledge base transcribes speech (Whisper/Sarvam), generates a title and map reduce summary, extracts action items/decisions/questions, and builds a Chroma vector store for RAG powered follow up chat.

## Chat model configuration

The app uses LangChain's provider-agnostic `init_chat_model` factory. Set these values in `.env` to change providers without changing Python code:

```dotenv
LLM_PROVIDER=groq
LLM_MODEL=openai/gpt-oss-120b
LLM_TEMPERATURE=0.3
GROQ_API_KEY=your-groq-api-key
```

The API key defaults to the provider-specific variable (`GROQ_API_KEY`, `MISTRAL_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY`). You can override that variable name with `LLM_API_KEY_ENV`, or use a shared `LLM_API_KEY`.

Groq uses the OpenAI-hosted GPT-OSS model name `openai/gpt-oss-120b`; the corresponding `langchain-groq` provider package is included in `Requirements.txt`.

For example, switching to OpenAI uses `LLM_PROVIDER=openai`, `LLM_MODEL=gpt-4o-mini`, and `OPENAI_API_KEY=...`. The corresponding LangChain provider package must be installed; Mistral, OpenAI, and Anthropic are included in `Requirements.txt`.

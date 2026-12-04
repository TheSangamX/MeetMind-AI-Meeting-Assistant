# 🧠 MeetMind — AI Meeting Assistant

> Upload a meeting recording (or paste a YouTube link) and get a **transcript, summary, action items, decisions, open questions** — and **chat with your meeting** using RAG.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-LCEL-1C3C3C?logo=langchain&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-Whisper%20%2B%20gpt--oss-F55036)
![Chroma](https://img.shields.io/badge/Chroma-Vector%20DB-6E56CF)

## 🔗 [Live demo → thesangamx-meetmind-ai-meeting-assistant.streamlit.app](https://thesangamx-meetmind-ai-meeting-assistant.streamlit.app)

> On the live demo, please **upload an audio/video file** (YouTube links work when running locally — see *Known limitations* below).

![MeetMind results page](assets/screenshot.png)

<details>
<summary>📋 See a generated summary</summary>

![MeetMind summary](assets/summary.png)

</details>

---

## ✨ Features

- 🎙️ **Transcription** — Groq Whisper (`whisper-large-v3-turbo`) for English, **Sarvam AI** for Hinglish / Hindi (translated to English)
- 📋 **Smart summary** — map-reduce summarization, so even hour-long meetings fit within LLM limits
- 🏷️ **Auto title** — a short, professional title for every meeting
- ✅ **Action items** — task, owner and deadline (never guessed: `Not specified` if not said)
- 🔑 **Key decisions** and ❓ **open questions**
- 💬 **Chat with your meeting** — RAG over the transcript; says *"I could not find this"* instead of making things up
- ▶️ **YouTube or file upload** — mp3, wav, m4a, mp4, webm, mkv, mov and more
- 📥 **Export** — full Markdown report and plain-text transcript
- 🖥️ **Two interfaces** — a polished Streamlit web app and a terminal (CLI) version

---

## 🔄 How it works

```mermaid
flowchart TD
    A["📁 Upload audio / video<br/>or ▶️ YouTube link"] --> B["🎚️ Audio Processor<br/>yt-dlp + pydub<br/>16 kHz mono WAV · 10-min chunks"]
    B --> C{"🌐 Meeting language?"}
    C -->|English| D["⚡ Groq Whisper<br/>whisper-large-v3-turbo"]
    C -->|Hinglish / Hindi| E["🇮🇳 Sarvam Saaras v3<br/>25-sec pieces → English text"]
    D --> F["📝 Full transcript"]
    E --> F
    F --> G["📋 Summarizer<br/>map-reduce · gpt-oss-20b"]
    F --> H["✅ Extractor<br/>Pydantic structured output"]
    F --> I["🗄️ Vector Store<br/>500-char chunks → embeddings → Chroma"]
    G --> J["🏷️ Title + bullet-point summary"]
    H --> K["Action items · Decisions · Open questions"]
    I --> L["🤖 RAG Engine<br/>top-4 chunks + question → gpt-oss-20b"]
    J --> M["🖥️ Streamlit UI<br/>tabs · chat · export"]
    K --> M
    L --> M
```

### 💬 How "chat with your meeting" answers a question

```mermaid
flowchart LR
    Q["❓ Your question"] --> R["🔍 Retriever<br/>finds the 4 most similar chunks"]
    Q --> P["📄 Prompt"]
    R --> P
    P --> LLM["🤖 gpt-oss-20b<br/>answers ONLY from these chunks"]
    LLM --> A["💡 Answer<br/>or 'I could not find this…'"]
```

### 📋 How long meetings are summarized (map-reduce)

```mermaid
flowchart LR
    T["📝 Long transcript"] --> S1["Part 1"] & S2["Part 2"] & S3["Part N"]
    S1 --> M1["Mini summary 1"]
    S2 --> M2["Mini summary 2"]
    S3 --> M3["Mini summary N"]
    M1 & M2 & M3 --> F["📋 Final summary"]
```

---

## 🛠️ Tech stack

| Layer | Tools |
|---|---|
| Audio input | `yt-dlp`, `pydub`, FFmpeg |
| Speech-to-text | Groq Whisper API · Sarvam AI (Saaras v3) · local Whisper (optional) |
| LLM | Groq `openai/gpt-oss-20b` via LangChain `init_chat_model` |
| Orchestration | LangChain LCEL, prompt templates, Pydantic structured output |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` (local default) · Gemini `gemini-embedding-001` (used on the cloud) |
| Vector DB | Chroma (in-memory, one collection per meeting) |
| UI | Streamlit |

---

## 📁 Project structure

```
meetmind/
├── app.py                  # Streamlit web app
├── main.py                 # run_pipeline() + terminal (CLI) version
├── core/
│   ├── transcriber.py      # Groq Whisper / local Whisper / Sarvam router
│   ├── summarizer.py       # map-reduce summary + title
│   ├── extractor.py        # action items, decisions, questions (structured output)
│   ├── vector_store.py     # chunks → embeddings → Chroma
│   └── rag_engine.py       # question → retrieve → answer
├── utils/
│   └── audio_processor.py  # YouTube download, 16 kHz mono WAV, 10-min chunks
├── .streamlit/config.toml  # dark theme + upload limit
├── requirements.txt        # cloud dependencies (Streamlit Community Cloud)
├── packages.txt            # system packages for the cloud (FFmpeg)
└── pyproject.toml
```

---

## 🚀 Getting started

### 1. Prerequisites
- **Python 3.12**
- **[uv](https://docs.astral.sh/uv/)** (recommended) or pip
- **FFmpeg** — Windows: `winget install ffmpeg` · macOS: `brew install ffmpeg` · Linux: `sudo apt install ffmpeg`
- **Deno** (only for YouTube links) — Windows: `winget install DenoLand.Deno`

### 2. Clone and install
```bash
git clone https://github.com/TheSangamX/MeetMind-AI-Meeting-Assistant.git
cd MeetMind-AI-Meeting-Assistant
uv sync                              # installs everything from pyproject.toml
```

### 3. Add your API keys
Create a `.env` file in the project root:
```env
GROQ_API_KEY=your_groq_key           # required
SARVAM_API_KEY=your_sarvam_key       # only for Hinglish / Hindi meetings
GOOGLE_API_KEY=your_google_key       # only if EMBEDDING_PROVIDER=gemini
```
Free keys: [Groq](https://console.groq.com/keys) · [Sarvam AI](https://dashboard.sarvam.ai) · [Google AI Studio](https://aistudio.google.com/apikey)

### 4. Run
```bash
uv run streamlit run app.py          # web app
uv run python main.py                # terminal version
```

---

## ⚙️ Configuration (optional)

All settings have sensible defaults and can be changed in `.env` without touching the code.

| Variable | Default | Options |
|---|---|---|
| `ENGLISH_ENGINE` | `groq` | `groq` (fast, cloud) · `local` (offline Whisper, needs torch) |
| `GROQ_WHISPER_MODEL` | `whisper-large-v3-turbo` | `whisper-large-v3` |
| `WHISPER_MODEL` | `small` | `tiny` · `base` · `small` · `medium` · `large` (local only) |
| `SARVAM_STT_MODEL` | `saaras:v3` | any Sarvam speech-to-text model |
| `SUMMARY_MODEL` / `EXTRACT_MODEL` / `RAG_MODEL` | `groq:openai/gpt-oss-20b` | e.g. `groq:openai/gpt-oss-120b` |
| `EMBEDDING_PROVIDER` | `huggingface` | `huggingface` (local, free) · `gemini` (API, no torch) |

---

## 🧪 Test each module on its own

Every module has a small test block, so each step can be checked separately:

```bash
uv run python utils/audio_processor.py "meeting.mp4"                     # audio → WAV chunks
uv run python core/transcriber.py downloads/chunk_0.wav                  # chunk → text
uv run python -m core.summarizer downloads/chunk_0.wav                   # title + summary
uv run python -m core.extractor downloads/chunk_0.wav                    # action items etc.
uv run python -m core.vector_store downloads/chunk_0.wav "your question" # top matching chunks
uv run python -m core.rag_engine downloads/chunk_0.wav "question 1" "question 2"
```

---

## 🧩 Engineering decisions

- **Free-tier friendly** — Groq's free tier allows 8,000 tokens/minute, so transcripts are split into parts, answers are capped with `max_tokens`, and every LLM call retries automatically on rate limits (`max_retries`).
- **One call instead of three** — action items, decisions and questions are extracted together with a Pydantic schema, using about 3× fewer tokens than three separate prompts.
- **Audio kept under 25 MB** — audio is converted to 16 kHz, mono, 16-bit WAV, so a 10-minute chunk is about 18 MB (Groq's free upload limit is 25 MB).
- **No mixing between meetings** — each meeting gets its own Chroma collection with a unique name.
- **Lazy imports** — local Whisper and each embedding provider are imported only when used, so the cloud version does not need heavy packages like torch for Whisper.
- **Grounded answers** — the RAG prompt only allows answers from the transcript and returns *"I could not find this information"* otherwise.

---

## ⚠️ Known limitations

- **YouTube on the cloud:** YouTube blocks downloads from data-center servers (like Streamlit Cloud), so YouTube links work when you run MeetMind on your own computer. On the live demo, please upload the file instead — the app shows a clear message instead of crashing.
- **Free-tier limits:** Groq's free tier has per-minute and per-day token limits, so very long meetings take longer, and heavy use can hit the daily limit.
- **App sleep:** the free Streamlit Cloud app sleeps after a period without visitors and takes a few seconds to wake up.

---

## 🗺️ Roadmap

- [ ] PDF export
- [ ] Speaker labels (who said what)
- [ ] Remove duplicate action items across transcript parts
- [ ] Streaming answers in chat
- [ ] Lower memory use for very long recordings

---

## 👤 Author

**Sangam Gupta** — [GitHub @TheSangamX](https://github.com/TheSangamX)

If you found this useful, consider giving the repo a ⭐
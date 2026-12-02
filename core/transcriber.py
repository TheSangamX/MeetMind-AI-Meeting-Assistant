import os

import requests
from dotenv import load_dotenv
from groq import Groq
from pydub import AudioSegment

load_dotenv()  # read API keys from the .env file

# ---------- Settings ----------
# English engine: "groq" (Whisper API, fast, works on the cloud) or "local" (Whisper on your PC)
ENGLISH_ENGINE = os.getenv("ENGLISH_ENGINE", "groq")
GROQ_WHISPER_MODEL = os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo")
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")   # only used when ENGLISH_ENGINE = "local"

# Sarvam's sync API rejects audio longer than 30s.
# We slice each chunk into 25s pieces (5s safety margin) before sending.
SARVAM_PIECE_SECONDS = 25
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
SARVAM_STT_URL = "https://api.sarvam.ai/speech-to-text"
SARVAM_MODEL = os.getenv("SARVAM_STT_MODEL", "saaras:v3")

_model = None


# ---------- English: Groq Whisper API (default) ----------
def transcribe_chunk_groq(chunk_path: str) -> str:
    """Send one WAV chunk (under 25 MB) to Groq's Whisper API and return the text."""
    client = Groq()   # reads GROQ_API_KEY from the environment

    with open(chunk_path, "rb") as f:
        result = client.audio.transcriptions.create(
            file=(os.path.basename(chunk_path), f.read()),
            model=GROQ_WHISPER_MODEL,
            language="en",
        )
    return result.text


# ---------- English: local Whisper (optional) ----------
def load_model():
    """Load the local Whisper model once and reuse it."""
    global _model

    if _model is None:
        import whisper   # imported here, so torch is only needed when using local Whisper

        print(f"Loading Whisper model: {WHISPER_MODEL} ...")
        _model = whisper.load_model(WHISPER_MODEL)
        print("Whisper model loaded.")
    return _model


def transcribe_chunk_whisper(chunk_path: str) -> str:
    """Transcribe one chunk with the local Whisper model."""
    model = load_model()
    result = model.transcribe(chunk_path, task="transcribe")
    return result["text"]


# ---------- Hinglish: Sarvam (speech -> English text) ----------
def _send_to_sarvam(piece_path: str) -> str:
    """Send one ≤30s WAV file to Sarvam and return the English transcript."""
    headers = {"api-subscription-key": SARVAM_API_KEY}

    with open(piece_path, "rb") as f:
        files = {"file": (os.path.basename(piece_path), f, "audio/wav")}
        data = {"model": SARVAM_MODEL, "mode": "translate"}   # translate = output in English
        response = requests.post(
            SARVAM_STT_URL,
            headers=headers,
            files=files,
            data=data,
            timeout=120,
        )

    if not response.ok:
        print(f"\n❌ Sarvam returned {response.status_code}")
        print(f"Response body: {response.text}\n")
        response.raise_for_status()

    return response.json().get("transcript", "")


def transcribe_chunk_sarvam(chunk_path: str) -> str:
    """
    Sarvam's sync API only accepts ≤30s audio. We split this chunk into
    25-second pieces, send each separately, and join the transcripts.
    """
    if not SARVAM_API_KEY:
        raise RuntimeError("SARVAM_API_KEY is not set in environment / .env")

    audio = AudioSegment.from_wav(chunk_path)
    piece_ms = SARVAM_PIECE_SECONDS * 1000

    full_text = ""
    total_pieces = (len(audio) + piece_ms - 1) // piece_ms

    for i, start in enumerate(range(0, len(audio), piece_ms)):
        piece = audio[start : start + piece_ms]
        piece_path = f"{os.path.splitext(chunk_path)[0]}_sv_{i}.wav"
        piece.export(piece_path, format="wav")

        try:
            print(f"  → Sarvam piece {i + 1}/{total_pieces} ...")
            full_text += _send_to_sarvam(piece_path) + " "
        finally:
            if os.path.exists(piece_path):
                os.remove(piece_path)   # delete the temporary piece

    return full_text.strip()


# ---------- Router ----------
def transcribe_chunk(chunk_path: str, language: str = "english") -> str:
    """
    Route one chunk to the right engine:
    - english  → Groq Whisper API (or local Whisper if ENGLISH_ENGINE = "local")
    - hinglish → Sarvam (translates to English while transcribing)
    """
    if language.lower() == "hinglish":
        return transcribe_chunk_sarvam(chunk_path)
    if ENGLISH_ENGINE == "local":
        return transcribe_chunk_whisper(chunk_path)
    return transcribe_chunk_groq(chunk_path)


def transcribe_all(chunks: list, language: str = "english") -> str:
    """Transcribe every chunk in order and join them into one transcript."""
    if language.lower() == "hinglish":
        engine = "Sarvam AI"
    elif ENGLISH_ENGINE == "local":
        engine = "local Whisper"
    else:
        engine = "Groq Whisper API"
    print(f"Using {engine} for transcription.")

    full_transcript = ""
    for i, chunk in enumerate(chunks):
        print(f"Transcribing chunk {i + 1}/{len(chunks)}...")
        text = transcribe_chunk(chunk, language=language)
        full_transcript += text + " "

    print("Transcription complete.")
    return full_transcript.strip()


# ---------- Quick test: python core/transcriber.py <chunk.wav> [english|hinglish] ----------
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python core/transcriber.py <chunk.wav> [english|hinglish]")
    else:
        lang = sys.argv[2] if len(sys.argv) > 2 else "english"
        transcript = transcribe_all([sys.argv[1]], language=lang)
        print("\n----- Transcript (first 500 characters) -----")
        print(transcript[:500])
        print(f"\nTotal characters: {len(transcript)}")
import os

import yt_dlp
from pydub import AudioSegment

DOWNLOAD_DIR = "downloads"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)


def download_youtube_audio(url: str) -> str:
    """Download only the audio of a YouTube video and return the file path."""
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": os.path.join(DOWNLOAD_DIR, "%(id)s.%(ext)s"),  # video id: safe, unique name
        "noplaylist": True,   # only this video, even if the link is part of a playlist
        "quiet": True,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            return ydl.prepare_filename(info)   # exact path of the downloaded file
    except Exception as e:
        raise RuntimeError(f"Could not download from YouTube: {e}")


def convert_to_wav(input_path: str) -> str:
    """Convert any audio/video file to a 16 kHz mono WAV file."""
    output_path = os.path.splitext(input_path)[0] + "_converted.wav"
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1).set_frame_rate(16000).set_sample_width(2)   # mono, 16 kHz, 16-bit
    audio.export(output_path, format="wav")
    return output_path


def chunk_audio(wav_path: str, chunk_minutes: int = 10) -> list:
    """Split a WAV file into chunks of `chunk_minutes` (10 min of 16 kHz mono WAV is about 19 MB)."""
    audio = AudioSegment.from_wav(wav_path)
    chunk_ms = chunk_minutes * 60 * 1000
    base_name = os.path.splitext(wav_path)[0]

    chunks = []
    for i, start in enumerate(range(0, len(audio), chunk_ms)):
        chunk = audio[start : start + chunk_ms]
        chunk_path = f"{base_name}_chunk_{i}.wav"
        chunk.export(chunk_path, format="wav")
        chunks.append(chunk_path)

    return chunks


def process_input(source: str) -> list:
    """Turn a YouTube URL or a local file into a list of 16 kHz mono WAV chunks."""
    if source.startswith("http://") or source.startswith("https://"):
        print("Detected YouTube URL. Downloading audio...")
        input_path = download_youtube_audio(source)
    else:
        if not os.path.exists(source):
            raise FileNotFoundError(f"File not found: {source}")
        print("Detected local file.")
        input_path = source

    # Both YouTube and local files go through the same conversion
    print("Converting to 16 kHz mono WAV...")
    wav_path = convert_to_wav(input_path)

    print("Chunking audio...")
    chunks = chunk_audio(wav_path)
    print(f"Audio ready — {len(chunks)} chunk(s) created.")
    return chunks


# ---------- Quick test: python utils/audio_processor.py <file or YouTube URL> ----------
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python utils/audio_processor.py <audio/video file or YouTube URL>")
    else:
        for path in process_input(sys.argv[1]):
            size_mb = os.path.getsize(path) / (1024 * 1024)
            print(f"  {path}: {size_mb:.1f} MB")
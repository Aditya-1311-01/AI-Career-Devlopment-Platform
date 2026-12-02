import io
import os
import re

from groq import Groq
from gtts import gTTS


class VoiceError(Exception):
    """Error with a message that is safe to show to the user."""


def transcribe(audio_bytes: bytes, language: str = "en") -> str:
    """Speech -> text using Groq Whisper."""
    try:
        client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        result = client.audio.transcriptions.create(
            file=("speech.wav", audio_bytes),
            model="whisper-large-v3-turbo",
            language=language,
            response_format="text",
        )
        text = result if isinstance(result, str) else result.text
        return text.strip()
    except Exception as e:
        msg = str(e).lower()
        if "429" in msg or "rate" in msg:
            raise VoiceError("Voice limit reached for now. Thodi der baad try karo, ya text me type karo.")
        raise VoiceError(f"Voice transcription failed: {e}")


def speak(text: str, lang: str = "en") -> bytes:
    """Text -> mp3 bytes using gTTS."""
    try:
        clean = re.sub(r"[*#`_>|-]+", " ", text)[:1500]
        buf = io.BytesIO()
        gTTS(text=clean, lang=lang).write_to_fp(buf)
        return buf.getvalue()
    except Exception as e:
        raise VoiceError(f"Could not generate speech (internet needed): {e}")
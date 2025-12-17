"""Text-to-Speech module using Google TTS with multilingual support."""
import os
import re
from typing import Optional
from io import BytesIO
import tempfile

try:
    from gtts import gTTS
    GTTS_AVAILABLE = True
except ImportError:
    GTTS_AVAILABLE = False

# Language code mapping
LANGUAGE_CODES = {
    "en": "en",  # English
    "hi": "hi",  # Hindi
    "mr": "mr",  # Marathi
    "gu": "gu",  # Gujarati
    "ta": "ta",  # Tamil
    "te": "te",  # Telugu
    "kn": "kn",  # Kannada
    "ml": "ml",  # Malayalam
    "bn": "bn",  # Bengali
    "pa": "pa",  # Punjabi
    "ur": "ur",  # Urdu
    "sa": "sa",  # Sanskrit (may not be fully supported)
}


def detect_language(text: str) -> str:
    """
    Detect language from text content.
    Simple heuristic based on character sets.
    
    Args:
        text: Text to analyze
        
    Returns:
        Language code (default: "en")
    """
    if not text:
        return "en"
    
    # Check for Devanagari script (Hindi, Marathi, Sanskrit)
    if re.search(r'[\u0900-\u097F]', text):
        # Count Hindi vs Marathi words (simple heuristic)
        hindi_words = ['है', 'के', 'में', 'से', 'को', 'का', 'की']
        marathi_words = ['आहे', 'चा', 'ची', 'चे', 'मध्ये']
        hindi_count = sum(1 for word in hindi_words if word in text)
        marathi_count = sum(1 for word in marathi_words if word in text)
        if marathi_count > hindi_count:
            return "mr"
        return "hi"
    
    # Check for other Indian scripts
    if re.search(r'[\u0980-\u09FF]', text):  # Bengali
        return "bn"
    if re.search(r'[\u0A00-\u0A7F]', text):  # Gurmukhi (Punjabi)
        return "pa"
    if re.search(r'[\u0A80-\u0AFF]', text):  # Gujarati
        return "gu"
    if re.search(r'[\u0B00-\u0B7F]', text):  # Tamil
        return "ta"
    if re.search(r'[\u0B80-\u0BFF]', text):  # Telugu
        return "te"
    if re.search(r'[\u0C00-\u0C7F]', text):  # Kannada
        return "kn"
    if re.search(r'[\u0C80-\u0CFF]', text):  # Malayalam
        return "ml"
    if re.search(r'[\u0600-\u06FF]', text):  # Arabic script (Urdu)
        return "ur"
    
    # Default to English
    return "en"


def generate_speech(text: str, lang: str = None, slow: bool = False) -> Optional[BytesIO]:
    """
    Generate speech audio from text using Google TTS with automatic language detection.
    
    Args:
        text: Text to convert to speech
        lang: Language code (if None, auto-detects from text)
        slow: Whether to speak slowly (default: False)
        
    Returns:
        BytesIO object containing MP3 audio data, or None if generation fails
    """
    if not GTTS_AVAILABLE:
        return None
    
    if not text or not text.strip():
        return None
    
    try:
        # Auto-detect language if not provided
        if lang is None:
            lang = detect_language(text)
        
        # Ensure language code is valid
        if lang not in LANGUAGE_CODES:
            lang = "en"  # Fallback to English
        
        # Create TTS object
        tts = gTTS(text=text, lang=lang, slow=slow)
        
        # Save to BytesIO
        audio_buffer = BytesIO()
        tts.write_to_fp(audio_buffer)
        audio_buffer.seek(0)
        
        return audio_buffer
    except Exception as e:
        # If language fails, try English as fallback
        if lang != "en":
            try:
                tts = gTTS(text=text, lang="en", slow=slow)
                audio_buffer = BytesIO()
                tts.write_to_fp(audio_buffer)
                audio_buffer.seek(0)
                return audio_buffer
            except:
                pass
        print(f"Error generating speech: {e}")
        return None


def save_speech_to_file(text: str, output_path: str, lang: str = "en", slow: bool = False) -> bool:
    """
    Save speech audio to a file.
    
    Args:
        text: Text to convert to speech
        output_path: Path to save the audio file
        lang: Language code (default: "en")
        slow: Whether to speak slowly
        
    Returns:
        True if successful, False otherwise
    """
    if not GTTS_AVAILABLE:
        return False
    
    try:
        tts = gTTS(text=text, lang=lang, slow=slow)
        tts.save(output_path)
        return True
    except Exception as e:
        print(f"Error saving speech to file: {e}")
        return False


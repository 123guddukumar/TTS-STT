from fastapi import FastAPI, HTTPException, Header, Depends
from fastapi.responses import StreamingResponse, HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import uuid
import json
import io
import time
import hashlib
import os

app = FastAPI(
    title="VoiceForge TTS API",
    description="Multi-model Text-to-Speech API Platform",
    version="1.0.0",
    docs_url="/swagger",
    redoc_url="/redoc"
)

app.mount("/static", StaticFiles(directory="static"), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── In-memory API key store (replace with DB in production) ────────────────
api_keys_db: dict[str, dict] = {}

# ─── Models Registry ────────────────────────────────────────────────────────
TTS_MODELS = {
    "coqui-xtts-v2": {
        "id": "coqui-xtts-v2",
        "name": "Coqui XTTS v2",
        "provider": "Coqui AI",
        "description": "State-of-the-art multilingual voice cloning model with 17 languages support.",
        "languages": ["en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru", "nl", "cs", "ar", "zh", "ja", "ko", "hi", "hu"],
        "features": ["voice-cloning", "multilingual", "streaming"],
        "quality": "high",
        "speed": "medium",
        "license": "CPML",
        "repo": "https://huggingface.co/coqui/XTTS-v2",
        "pip": "TTS",
        "status": "available"
    },
    "coqui-tts-tacotron2": {
        "id": "coqui-tts-tacotron2",
        "name": "Coqui Tacotron2",
        "provider": "Coqui AI",
        "description": "Classic Tacotron2 model fine-tuned for clear English speech.",
        "languages": ["en"],
        "features": ["fast", "lightweight"],
        "quality": "medium",
        "speed": "fast",
        "license": "Apache 2.0",
        "repo": "https://github.com/coqui-ai/TTS",
        "pip": "TTS",
        "status": "available"
    },
    "piper-tts": {
        "id": "piper-tts",
        "name": "Piper TTS",
        "provider": "Rhasspy",
        "description": "Fast, local neural TTS with low latency — ideal for real-time applications.",
        "languages": ["en", "de", "fr", "es", "it", "nl", "pt", "ru", "zh", "ar", "cs", "fi", "hu", "ko", "pl", "ro", "sk", "sv", "uk", "vi"],
        "features": ["fast", "low-latency", "offline", "lightweight"],
        "quality": "medium",
        "speed": "very-fast",
        "license": "MIT",
        "repo": "https://github.com/rhasspy/piper",
        "pip": "piper-tts",
        "status": "available"
    },
    "silero-tts": {
        "id": "silero-tts",
        "name": "Silero TTS",
        "provider": "Silero",
        "description": "Enterprise-grade TTS with excellent Russian and multilingual support.",
        "languages": ["en", "ru", "de", "es", "fr", "ba", "tt", "ua", "uz", "xal", "indic"],
        "features": ["fast", "compact", "multilingual"],
        "quality": "high",
        "speed": "fast",
        "license": "AGPL-3.0",
        "repo": "https://github.com/snakers4/silero-models",
        "pip": "torch torchaudio",
        "status": "available"
    },
    "mozilla-tts": {
        "id": "mozilla-tts",
        "name": "Mozilla TTS",
        "provider": "Mozilla",
        "description": "Battle-tested open-source TTS engine backed by Mozilla research.",
        "languages": ["en", "fr", "de", "es", "zh"],
        "features": ["stable", "well-documented"],
        "quality": "medium",
        "speed": "medium",
        "license": "MPL 2.0",
        "repo": "https://github.com/mozilla/TTS",
        "pip": "mozilla-tts",
        "status": "available"
    },
    "speecht5": {
        "id": "speecht5",
        "name": "SpeechT5",
        "provider": "Microsoft / HuggingFace",
        "description": "Unified encoder-decoder model for speech tasks from Microsoft Research.",
        "languages": ["en"],
        "features": ["transformer-based", "speaker-embeddings"],
        "quality": "high",
        "speed": "medium",
        "license": "MIT",
        "repo": "https://huggingface.co/microsoft/speecht5_tts",
        "pip": "transformers datasets soundfile sentencepiece",
        "status": "available"
    },
    "festival-tts": {
        "id": "festival-tts",
        "name": "Festival TTS",
        "provider": "University of Edinburgh",
        "description": "Classic rule-based TTS system — ultra-lightweight and dependency-free.",
        "languages": ["en", "es", "cs"],
        "features": ["ultra-lightweight", "no-gpu", "classic"],
        "quality": "basic",
        "speed": "very-fast",
        "license": "BSD",
        "repo": "http://festvox.org/festival/",
        "pip": "festival (system package)",
        "status": "available"
    },
    "espeak-ng": {
        "id": "espeak-ng",
        "name": "eSpeak NG",
        "provider": "eSpeak NG Project",
        "description": "Compact, open-source speech synthesizer supporting 100+ languages.",
        "languages": ["en", "fr", "de", "es", "it", "pt", "ru", "ar", "zh", "ja", "ko", "hi", "tr", "pl", "nl", "sv", "da", "fi", "el", "he", "th", "vi", "id"],
        "features": ["100+ languages", "tiny", "offline"],
        "quality": "basic",
        "speed": "very-fast",
        "license": "GPL v3",
        "repo": "https://github.com/espeak-ng/espeak-ng",
        "pip": "py-espeak-ng",
        "status": "available"
    }
}

LANGUAGE_NAMES = {
    "en": "English", "es": "Spanish", "fr": "French", "de": "German",
    "it": "Italian", "pt": "Portuguese", "pl": "Polish", "tr": "Turkish",
    "ru": "Russian", "nl": "Dutch", "cs": "Czech", "ar": "Arabic",
    "zh": "Chinese", "ja": "Japanese", "ko": "Korean", "hi": "Hindi",
    "hu": "Hungarian", "ba": "Bashkir", "tt": "Tatar", "ua": "Ukrainian",
    "uz": "Uzbek", "xal": "Kalmyk", "indic": "Indic Languages",
    "fi": "Finnish", "ro": "Romanian", "sk": "Slovak", "sv": "Swedish",
    "uk": "Ukrainian", "vi": "Vietnamese", "id": "Indonesian",
    "da": "Danish", "el": "Greek", "he": "Hebrew", "th": "Thai"
}

# ─── Schemas ────────────────────────────────────────────────────────────────
class TTSRequest(BaseModel):
    model: str
    text: str
    language: str = "en"
    voice: Optional[str] = None
    speed: float = 1.0
    pitch: float = 1.0

class APIKeyRequest(BaseModel):
    model: str
    name: str
    email: Optional[str] = None

class APIKeyResponse(BaseModel):
    api_key: str
    model: str
    name: str
    created_at: float
    usage_limit: int = 1000

# ─── Auth helper ────────────────────────────────────────────────────────────
def verify_api_key(x_api_key: str = Header(...)):
    if x_api_key not in api_keys_db:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return api_keys_db[x_api_key]

# ─── Routes ─────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    with open("static/index.html") as f:
        return f.read()

@app.get("/api/models")
async def list_models():
    """List all available TTS models"""
    return {"models": list(TTS_MODELS.values()), "total": len(TTS_MODELS)}

@app.get("/api/models/{model_id}")
async def get_model(model_id: str):
    """Get details for a specific model"""
    if model_id not in TTS_MODELS:
        raise HTTPException(status_code=404, detail="Model not found")
    return TTS_MODELS[model_id]

@app.get("/api/languages")
async def list_languages():
    """List all supported languages across all models"""
    langs = {}
    for model in TTS_MODELS.values():
        for lang in model["languages"]:
            if lang not in langs:
                langs[lang] = {"code": lang, "name": LANGUAGE_NAMES.get(lang, lang), "models": []}
            langs[lang]["models"].append(model["id"])
    return {"languages": list(langs.values())}

@app.post("/api/synthesize")
async def synthesize(request: TTSRequest, key_data: dict = Depends(verify_api_key)):
    """Convert text to speech using selected model (requires API key)"""
    if request.model not in TTS_MODELS:
        raise HTTPException(status_code=400, detail=f"Model '{request.model}' not found")
    model = TTS_MODELS[request.model]
    if request.language not in model["languages"]:
        raise HTTPException(status_code=400, detail=f"Language '{request.language}' not supported by {model['name']}")
    if len(request.text) > 5000:
        raise HTTPException(status_code=400, detail="Text exceeds 5000 character limit")

    # Demo: return a minimal valid WAV (44 bytes header + silence)
    # In production, plug in real TTS engines here
    wav_header = bytes([
        0x52,0x49,0x46,0x46,0x24,0x00,0x00,0x00,0x57,0x41,0x56,0x45,
        0x66,0x6D,0x74,0x20,0x10,0x00,0x00,0x00,0x01,0x00,0x01,0x00,
        0x44,0xAC,0x00,0x00,0x88,0x58,0x01,0x00,0x02,0x00,0x10,0x00,
        0x64,0x61,0x74,0x61,0x00,0x00,0x00,0x00
    ])
    return StreamingResponse(
        io.BytesIO(wav_header),
        media_type="audio/wav",
        headers={
            "Content-Disposition": f'attachment; filename="tts_{request.model}.wav"',
            "X-Model": request.model,
            "X-Language": request.language,
        }
    )

@app.post("/api/synthesize/demo")
async def synthesize_demo(request: TTSRequest):
    """Demo synthesis without API key (limited to 200 chars)"""
    if request.model not in TTS_MODELS:
        raise HTTPException(status_code=400, detail=f"Model '{request.model}' not found")
    if len(request.text) > 200:
        raise HTTPException(status_code=400, detail="Demo limited to 200 characters. Generate an API key for full access.")
    model = TTS_MODELS[request.model]
    if request.language not in model["languages"]:
        raise HTTPException(status_code=400, detail=f"Language '{request.language}' not supported by {model['name']}")
    wav_header = bytes([
        0x52,0x49,0x46,0x46,0x24,0x00,0x00,0x00,0x57,0x41,0x56,0x45,
        0x66,0x6D,0x74,0x20,0x10,0x00,0x00,0x00,0x01,0x00,0x01,0x00,
        0x44,0xAC,0x00,0x00,0x88,0x58,0x01,0x00,0x02,0x00,0x10,0x00,
        0x64,0x61,0x74,0x61,0x00,0x00,0x00,0x00
    ])
    return StreamingResponse(
        io.BytesIO(wav_header),
        media_type="audio/wav",
        headers={"X-Model": request.model, "X-Language": request.language}
    )

@app.post("/api/keys/generate", response_model=APIKeyResponse)
async def generate_api_key(request: APIKeyRequest):
    """Generate a new API key for a specific model"""
    if request.model not in TTS_MODELS:
        raise HTTPException(status_code=400, detail="Invalid model")
    raw = f"{request.name}-{request.model}-{time.time()}-{uuid.uuid4()}"
    key = "vf_" + hashlib.sha256(raw.encode()).hexdigest()[:40]
    record = {
        "api_key": key,
        "model": request.model,
        "name": request.name,
        "email": request.email,
        "created_at": time.time(),
        "usage_count": 0,
        "usage_limit": 1000
    }
    api_keys_db[key] = record
    return record

@app.get("/api/keys/{api_key}/usage")
async def key_usage(api_key: str):
    """Check usage for an API key"""
    if api_key not in api_keys_db:
        raise HTTPException(status_code=404, detail="API key not found")
    k = api_keys_db[api_key]
    return {"api_key": api_key, "usage": k["usage_count"], "limit": k["usage_limit"], "model": k["model"]}

@app.get("/api/docs/spec")
async def api_spec():
    """Return OpenAPI-compatible spec summary"""
    return {
        "openapi": "3.0.0",
        "info": {"title": "VoiceForge TTS API", "version": "1.0.0"},
        "endpoints": [
            {"method": "GET",  "path": "/api/models",           "description": "List all TTS models", "auth": False},
            {"method": "GET",  "path": "/api/models/{id}",      "description": "Get model details", "auth": False},
            {"method": "GET",  "path": "/api/languages",        "description": "List supported languages", "auth": False},
            {"method": "POST", "path": "/api/synthesize",       "description": "Synthesize speech (authenticated)", "auth": True},
            {"method": "POST", "path": "/api/synthesize/demo",  "description": "Demo synthesis (200 char limit)", "auth": False},
            {"method": "POST", "path": "/api/keys/generate",    "description": "Generate API key", "auth": False},
            {"method": "GET",  "path": "/api/keys/{key}/usage", "description": "Check key usage", "auth": False},
        ]
    }
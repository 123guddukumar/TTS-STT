# VoiceForge — Multi-Model TTS Platform

A FastAPI-based TTS platform supporting 8 open-source TTS models with a beautiful web UI, API key management, and full API documentation.

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the server
uvicorn main:app --reload --host 0.0.0.0 --port 8000

# 3. Open browser
# http://localhost:8000          → Web UI
# http://localhost:8000/swagger  → Swagger UI
# http://localhost:8000/redoc    → ReDoc
```

## 🎙️ Supported TTS Models

| Model | Provider | Quality | Speed | Languages |
|-------|----------|---------|-------|-----------|
| Coqui XTTS v2 | Coqui AI | High | Medium | 17 |
| Coqui Tacotron2 | Coqui AI | Medium | Fast | 1 |
| Piper TTS | Rhasspy | Medium | Very Fast | 20 |
| Silero TTS | Silero | High | Fast | 11 |
| Mozilla TTS | Mozilla | Medium | Medium | 5 |
| SpeechT5 | Microsoft | High | Medium | 1 |
| Festival TTS | Edinburgh | Basic | Very Fast | 3 |
| eSpeak NG | eSpeak NG | Basic | Very Fast | 23+ |

## 📡 API Reference

### List Models
```
GET /api/models
```

### Demo Synthesis (no auth, 200 char limit)
```
POST /api/synthesize/demo
Content-Type: application/json

{
  "model": "piper-tts",
  "text": "Hello world",
  "language": "en"
}
```

### Full Synthesis (API key required)
```
POST /api/synthesize
Content-Type: application/json
X-Api-Key: vf_your_key_here

{
  "model": "coqui-xtts-v2",
  "text": "Your text here up to 5000 chars",
  "language": "fr",
  "speed": 1.0,
  "pitch": 1.0
}
```

### Generate API Key
```
POST /api/keys/generate
Content-Type: application/json

{
  "name": "MyApp",
  "model": "piper-tts",
  "email": "you@example.com"
}
```

### Check Key Usage
```
GET /api/keys/{api_key}/usage
```

## 🔌 Integrating Real TTS Engines

Replace the demo WAV in `/api/synthesize` with actual engine calls:

### Piper TTS
```python
import subprocess, tempfile
with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
    subprocess.run(["piper", "--model", "en_US-lessac-medium", "--output_file", f.name],
                   input=text.encode(), check=True)
    return FileResponse(f.name, media_type="audio/wav")
```

### Coqui XTTS v2
```python
from TTS.api import TTS
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
tts.tts_to_file(text=text, language=language, file_path="output.wav")
```

### Silero TTS
```python
import torch, soundfile as sf
model, _ = torch.hub.load("snakers4/silero-models", "silero_tts", language="en", speaker="lj_16khz")
audio = model.apply_tts(texts=[text], sample_rate=16000)
sf.write("output.wav", audio[0], 16000)
```

### SpeechT5
```python
from transformers import SpeechT5Processor, SpeechT5ForTextToSpeech, SpeechT5HifiGan
from datasets import load_dataset
import torch, soundfile as sf

processor = SpeechT5Processor.from_pretrained("microsoft/speecht5_tts")
model = SpeechT5ForTextToSpeech.from_pretrained("microsoft/speecht5_tts")
vocoder = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan")
embeddings_dataset = load_dataset("Matthijs/cmu-arctic-xvectors", split="validation")
speaker_embeddings = torch.tensor(embeddings_dataset[7306]["xvector"]).unsqueeze(0)

inputs = processor(text=text, return_tensors="pt")
speech = model.generate_speech(inputs["input_ids"], speaker_embeddings, vocoder=vocoder)
sf.write("output.wav", speech.numpy(), samplerate=16000)
```

## 🏗️ Project Structure

```
tts-platform/
├── main.py           # FastAPI backend
├── requirements.txt  # Python deps
├── README.md
└── static/
    └── index.html    # Frontend UI
```

## 🔐 Production Notes

- Replace in-memory `api_keys_db` with PostgreSQL / Redis
- Add rate limiting with `slowapi`
- Add user authentication (OAuth2 / JWT)
- Deploy with Docker + nginx
- Use background tasks for long synthesis jobs

## 📦 Install TTS Engines

```bash
# Piper
pip install piper-tts

# Coqui TTS
pip install TTS

# Silero (via PyTorch Hub)
pip install torch torchaudio

# SpeechT5
pip install transformers datasets soundfile sentencepiece

# eSpeak NG
sudo apt install espeak-ng
pip install py-espeak-ng
```
"""
VoiceForge TTS Platform  ·  Windows Edition
=============================================
Run:   python app.py
Open:  http://127.0.0.1:8000

QUICK SETUP (Windows — one command):
  pip install flask numpy scipy edge-tts

Supported TTS engines (auto-detected, best quality first):
  1. edge-tts   → Microsoft Azure Neural voices (FREE, 400+ voices, 70+ languages) ★★★★★
  2. gTTS        → Google TTS (FREE, natural, 30+ languages)                         ★★★★
  3. pyttsx3     → Windows SAPI / macOS Say (offline, built-in voices)               ★★★
  4. Flite       → CMU Flite (Linux only, offline)                                   ★★★
  5. Formant     → Built-in fallback (always works, robotic quality)                 ★★
"""

import os, sys, io, uuid, hashlib, time, threading, tempfile, subprocess, asyncio
from flask import Flask, request, jsonify, send_file, Response

# ── Optional imports (degrade gracefully) ─────────────────────────────────────
try:
    import numpy as np
    from scipy import signal
    from scipy.io import wavfile
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

# ─────────────────────────────────────────────────────────────────────────────
#  ENGINE DETECTION
# ─────────────────────────────────────────────────────────────────────────────
HAS_EDGE_TTS  = False
HAS_GTTS      = False
HAS_PYTTSX3   = False
HAS_FLITE     = False

# 1. edge-tts (best quality on Windows)
try:
    import edge_tts
    HAS_EDGE_TTS = True
    print("✅ edge-tts detected  → Microsoft Azure Neural voices (400+ voices, 70+ languages)")
except ImportError:
    print("⚪ edge-tts not found  → Install: pip install edge-tts")

# 2. gTTS
try:
    from gtts import gTTS as _gTTS
    HAS_GTTS = True
    print("✅ gTTS detected      → Google TTS (30+ languages)")
except ImportError:
    print("⚪ gTTS not found     → Install: pip install gTTS")

# 3. pyttsx3 (Windows SAPI)
try:
    import pyttsx3 as _pyttsx3
    _e = _pyttsx3.init()
    _e.stop()
    HAS_PYTTSX3 = True
    print("✅ pyttsx3 detected   → Windows SAPI / System TTS")
except Exception:
    print("⚪ pyttsx3 not found  → Install: pip install pyttsx3")

# 4. Flite (Linux)
_flite_lib   = None
_flite_voices = {}
try:
    import ctypes
    _fl = ctypes.CDLL("/usr/lib/x86_64-linux-gnu/libflite.so.1")
    ctypes.CDLL("/usr/lib/x86_64-linux-gnu/libflite_usenglish.so.1")
    ctypes.CDLL("/usr/lib/x86_64-linux-gnu/libflite_cmulex.so.1")
    _fl.flite_init()
    _fl.flite_text_to_speech.restype  = ctypes.c_float
    _fl.flite_text_to_speech.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_char_p]
    _FLITE_VOICE_DEFS = {
        "slt":   ("/usr/lib/x86_64-linux-gnu/libflite_cmu_us_slt.so.1",   "register_cmu_us_slt"),
        "rms":   ("/usr/lib/x86_64-linux-gnu/libflite_cmu_us_rms.so.1",   "register_cmu_us_rms"),
        "awb":   ("/usr/lib/x86_64-linux-gnu/libflite_cmu_us_awb.so.1",   "register_cmu_us_awb"),
        "kal16": ("/usr/lib/x86_64-linux-gnu/libflite_cmu_us_kal16.so.1", "register_cmu_us_kal16"),
    }
    for vn, (path, fn) in _FLITE_VOICE_DEFS.items():
        try:
            vlib = ctypes.CDLL(path); reg = getattr(vlib, fn)
            reg.restype = ctypes.c_void_p
            ptr = reg(None)
            if ptr: _flite_voices[vn] = ptr
        except Exception: pass
    if _flite_voices:
        _flite_lib = _fl
        HAS_FLITE  = True
        print(f"✅ Flite detected     → CMU Flite voices: {list(_flite_voices.keys())}")
except Exception:
    pass

# Determine best available engine
if HAS_EDGE_TTS:
    ACTIVE_ENGINE = "edge-tts"
elif HAS_GTTS:
    ACTIVE_ENGINE = "gtts"
elif HAS_PYTTSX3:
    ACTIVE_ENGINE = "pyttsx3"
elif HAS_FLITE:
    ACTIVE_ENGINE = "flite"
else:
    ACTIVE_ENGINE = "formant"

print(f"\n🎙️  Active TTS engine: {ACTIVE_ENGINE.upper()}\n")

# ─────────────────────────────────────────────────────────────────────────────
#  EDGE-TTS VOICES (Microsoft Neural — 400+ voices)
# ─────────────────────────────────────────────────────────────────────────────
# Curated best voices per language (Natural reading style)
EDGE_VOICES = {
    "en": [
        ("en-US-AriaNeural",     "Aria (US Female) — warm, expressive"),
        ("en-US-GuyNeural",      "Guy (US Male) — professional"),
        ("en-US-JennyNeural",    "Jenny (US Female) — friendly"),
        ("en-GB-SoniaNeural",    "Sonia (UK Female) — clear British"),
        ("en-GB-RyanNeural",     "Ryan (UK Male) — smooth British"),
        ("en-AU-NatashaNeural",  "Natasha (AU Female) — Australian"),
        ("en-IN-NeerjaNeural",   "Neerja (IN Female) — Indian English"),
    ],
    "hi": [
        ("hi-IN-SwaraNeural",    "Swara (Hindi Female) — natural"),
        ("hi-IN-MadhurNeural",   "Madhur (Hindi Male) — clear"),
    ],
    "es": [
        ("es-ES-ElviraNeural",   "Elvira (Spain Female)"),
        ("es-MX-DaliaNeural",    "Dalia (Mexico Female)"),
        ("es-ES-AlvaroNeural",   "Alvaro (Spain Male)"),
    ],
    "fr": [
        ("fr-FR-DeniseNeural",   "Denise (France Female)"),
        ("fr-FR-HenriNeural",    "Henri (France Male)"),
        ("fr-CA-SylvieNeural",   "Sylvie (Canada Female)"),
    ],
    "de": [
        ("de-DE-KatjaNeural",    "Katja (Germany Female)"),
        ("de-DE-ConradNeural",   "Conrad (Germany Male)"),
    ],
    "it": [
        ("it-IT-ElsaNeural",     "Elsa (Italy Female)"),
        ("it-IT-DiegoNeural",    "Diego (Italy Male)"),
    ],
    "pt": [
        ("pt-BR-FranciscaNeural","Francisca (Brazil Female)"),
        ("pt-BR-AntonioNeural",  "Antonio (Brazil Male)"),
        ("pt-PT-RaquelNeural",   "Raquel (Portugal Female)"),
    ],
    "ja": [
        ("ja-JP-NanamiNeural",   "Nanami (Japan Female)"),
        ("ja-JP-KeitaNeural",    "Keita (Japan Male)"),
    ],
    "ko": [
        ("ko-KR-SunHiNeural",    "SunHi (Korea Female)"),
        ("ko-KR-InJoonNeural",   "InJoon (Korea Male)"),
    ],
    "zh": [
        ("zh-CN-XiaoxiaoNeural", "Xiaoxiao (China Female) — warm"),
        ("zh-CN-YunxiNeural",    "Yunxi (China Male) — lively"),
        ("zh-TW-HsiaoChenNeural","HsiaoChen (Taiwan Female)"),
    ],
    "ar": [
        ("ar-SA-ZariyahNeural",  "Zariyah (Saudi Female)"),
        ("ar-EG-SalmaNeural",    "Salma (Egypt Female)"),
    ],
    "ru": [
        ("ru-RU-SvetlanaNeural", "Svetlana (Russia Female)"),
        ("ru-RU-DmitryNeural",   "Dmitry (Russia Male)"),
    ],
    "nl": [
        ("nl-NL-FennaNeural",    "Fenna (Netherlands Female)"),
        ("nl-NL-MaartenNeural",  "Maarten (Netherlands Male)"),
    ],
    "pl": [
        ("pl-PL-AgnieszkaNeural","Agnieszka (Poland Female)"),
        ("pl-PL-MarekNeural",    "Marek (Poland Male)"),
    ],
    "tr": [
        ("tr-TR-EmelNeural",     "Emel (Turkey Female)"),
        ("tr-TR-AhmetNeural",    "Ahmet (Turkey Male)"),
    ],
    "sv": [
        ("sv-SE-SofieNeural",    "Sofie (Sweden Female)"),
        ("sv-SE-MattiasNeural",  "Mattias (Sweden Male)"),
    ],
    "da": [
        ("da-DK-ChristelNeural", "Christel (Denmark Female)"),
        ("da-DK-JeppeNeural",    "Jeppe (Denmark Male)"),
    ],
    "fi": [
        ("fi-FI-NooraNeural",    "Noora (Finland Female)"),
        ("fi-FI-HarriNeural",    "Harri (Finland Male)"),
    ],
    "id": [
        ("id-ID-GadisNeural",    "Gadis (Indonesia Female)"),
        ("id-ID-ArdiNeural",     "Ardi (Indonesia Male)"),
    ],
    "vi": [
        ("vi-VN-HoaiMyNeural",   "HoaiMy (Vietnam Female)"),
        ("vi-VN-NamMinhNeural",  "NamMinh (Vietnam Male)"),
    ],
    "uk": [
        ("uk-UA-PolinaNeural",   "Polina (Ukraine Female)"),
        ("uk-UA-OstapNeural",    "Ostap (Ukraine Male)"),
    ],
    "cs": [
        ("cs-CZ-VlastaNeural",   "Vlasta (Czech Female)"),
        ("cs-CZ-AntoninNeural",  "Antonin (Czech Male)"),
    ],
    "el": [
        ("el-GR-AthinaNeural",   "Athina (Greece Female)"),
        ("el-GR-NestorasNeural", "Nestoras (Greece Male)"),
    ],
    "he": [
        ("he-IL-HilaNeural",     "Hila (Israel Female)"),
        ("he-IL-AvriNeural",     "Avri (Israel Male)"),
    ],
    "th": [
        ("th-TH-PremwadeeNeural","Premwadee (Thailand Female)"),
        ("th-TH-NiwatNeural",    "Niwat (Thailand Male)"),
    ],
    "ro": [
        ("ro-RO-AlinaNeural",    "Alina (Romania Female)"),
        ("ro-RO-EmilNeural",     "Emil (Romania Male)"),
    ],
    "hu": [
        ("hu-HU-NoemiNeural",    "Noemi (Hungary Female)"),
        ("hu-HU-TamasNeural",    "Tamas (Hungary Male)"),
    ],
}

LANG_NAMES = {
    "en":"English","hi":"Hindi","es":"Spanish","fr":"French","de":"German",
    "it":"Italian","pt":"Portuguese","ja":"Japanese","ko":"Korean","zh":"Chinese",
    "ar":"Arabic","ru":"Russian","nl":"Dutch","pl":"Polish","tr":"Turkish",
    "sv":"Swedish","da":"Danish","fi":"Finnish","id":"Indonesian","vi":"Vietnamese",
    "uk":"Ukrainian","cs":"Czech","el":"Greek","he":"Hebrew","th":"Thai",
    "ro":"Romanian","hu":"Hungarian",
}

# ─────────────────────────────────────────────────────────────────────────────
#  SYNTHESIS FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def _mp3_to_wav(mp3_bytes: bytes) -> io.BytesIO:
    """Convert MP3 bytes to WAV using scipy (decode via ffmpeg if available, else return as-is)."""
    # Try writing mp3 to wav via subprocess ffmpeg
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        f.write(mp3_bytes); tmp_mp3 = f.name
    tmp_wav = tmp_mp3.replace(".mp3", ".wav")
    try:
        r = subprocess.run(
            ["ffmpeg", "-y", "-i", tmp_mp3, "-acodec", "pcm_s16le", "-ar", "22050", tmp_wav],
            capture_output=True, timeout=15
        )
        if r.returncode == 0:
            with open(tmp_wav, "rb") as f: data = f.read()
            return io.BytesIO(data)
    except Exception: pass
    finally:
        try: os.unlink(tmp_mp3)
        except: pass
        try: os.unlink(tmp_wav)
        except: pass
    return io.BytesIO(mp3_bytes)  # Return mp3 as fallback


def synth_edge_tts(text: str, voice: str = "en-US-AriaNeural", rate: str = "+0%", pitch: str = "+0Hz") -> io.BytesIO:
    """Synthesize with Microsoft Edge TTS — neural quality, completely free."""
    async def _run():
        communicate = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)
        audio_chunks = []
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_chunks.append(chunk["data"])
        return b"".join(audio_chunks)

    # Run async in thread-safe way
    try:
        loop = asyncio.new_event_loop()
        mp3_data = loop.run_until_complete(_run())
        loop.close()
    except Exception as e:
        raise RuntimeError(f"Edge TTS failed: {e}")

    # edge-tts returns MP3 — convert to WAV
    return _mp3_to_wav(mp3_data)


def synth_gtts(text: str, lang: str = "en") -> io.BytesIO:
    """Google TTS — natural voices, requires internet."""
    from gtts import gTTS
    tts = gTTS(text=text, lang=lang, slow=False)
    buf = io.BytesIO()
    tts.write_to_fp(buf)
    buf.seek(0)
    return _mp3_to_wav(buf.read())


def synth_pyttsx3(text: str, voice_id: str = None, rate: int = 175, volume: float = 1.0) -> io.BytesIO:
    """pyttsx3 — Windows SAPI / macOS Say / Linux espeak."""
    import pyttsx3
    engine = pyttsx3.init()
    engine.setProperty("rate", rate)
    engine.setProperty("volume", volume)
    if voice_id:
        engine.setProperty("voice", voice_id)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        tmp = f.name
    try:
        engine.save_to_file(text, tmp)
        engine.runAndWait()
        engine.stop()
        with open(tmp, "rb") as f: data = f.read()
        return io.BytesIO(data)
    finally:
        try: os.unlink(tmp)
        except: pass


_flite_lock = threading.Lock()

def synth_flite(text: str, voice: str = "slt") -> io.BytesIO:
    """CMU Flite — Linux offline TTS."""
    vptr = _flite_voices.get(voice, list(_flite_voices.values())[0])
    with _flite_lock:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f: tmp = f.name
        try:
            _flite_lib.flite_text_to_speech(text.encode(), vptr, tmp.encode())
            sr, data = wavfile.read(tmp)
        finally:
            try: os.unlink(tmp)
            except: pass
    if HAS_SCIPY and sr != 22050:
        data = signal.resample(data, int(len(data) * 22050 / sr)).astype(np.int16)
        sr = 22050
    if HAS_SCIPY:
        peak = np.max(np.abs(data.astype(np.float32)))
        if peak > 0: data = (data.astype(np.float32) / peak * 29000).astype(np.int16)
    buf = io.BytesIO()
    wavfile.write(buf, sr, data)
    buf.seek(0)
    return buf


def synth_formant(text: str, speed: float = 1.0, pitch: float = 1.0) -> io.BytesIO:
    """Built-in formant synthesizer — always works, robotic quality."""
    if not HAS_SCIPY:
        buf = io.BytesIO()
        import wave, struct, math
        SR = 22050
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR)
            n = SR // 2
            wf.writeframes(b"".join(
                struct.pack("<h", int(0.4 * math.sin(2*math.pi*200*i/SR)*32767)) for i in range(n)
            ))
        buf.seek(0); return buf

    SR = 22050
    PHONEMES = {
        "AA":(120,[(800,80),(1200,100),(2500,120)],0.13,True,0.05),
        "AE":(115,[(660,75),(1720,110),(2410,120)],0.12,True,0.05),
        "AH":(115,[(700,80),(1220,100),(2600,130)],0.11,True,0.05),
        "EH":(115,[(530,65),(1680,100),(2500,120)],0.11,True,0.05),
        "IH":(120,[(400,55),(1920,95),(2550,110)],0.10,True,0.05),
        "IY":(125,[(300,50),(2200,90),(3000,100)],0.11,True,0.04),
        "OW":(110,[(500,70),(900,80),(2500,120)],0.13,True,0.05),
        "UW":(110,[(300,60),(700,80),(2200,120)],0.11,True,0.04),
        "L" :(115,[(300,80),(1100,100),(2700,120)],0.09,True,0.08),
        "R" :(110,[(400,100),(1300,150),(1700,180)],0.09,True,0.10),
        "W" :(110,[(300,80),(700,90),(2200,120)],0.09,True,0.05),
        "M" :(115,[(300,60),(900,200),(2200,300)],0.09,True,0.10),
        "N" :(115,[(300,60),(1000,200),(2500,300)],0.08,True,0.10),
        "V" :(110,[(300,80),(1100,200),(2100,300)],0.09,True,0.50),
        "Z" :(110,[(300,80),(4800,500),(6000,600)],0.08,True,0.60),
        "F" :(0,[(1200,400),(3000,600),(5000,800)],0.09,False,1.00),
        "S" :(0,[(4800,500),(5800,600),(7000,700)],0.09,False,1.00),
        "SH":(0,[(2400,400),(3400,500),(4200,600)],0.09,False,1.00),
        "HH":(0,[(800,300),(1200,400),(2500,600)],0.07,False,0.90),
        "B" :(90,[(400,300),(1000,500)],0.06,True,0.30),
        "D" :(100,[(400,300),(1500,500),(2500,600)],0.06,True,0.30),
        "G" :(100,[(200,300),(1800,500),(2500,600)],0.06,True,0.30),
        "P" :(0,[(800,800),(1500,1000)],0.05,False,0.80),
        "T" :(0,[(2000,800),(3000,900),(4000,1000)],0.05,False,0.80),
        "K" :(0,[(1500,800),(3000,1000)],0.05,False,0.80),
        "SIL":(0,[],0.10,False,0.00),
    }
    LEXICON = {
        "the":["DH","AH"],"a":["AH"],"hello":["HH","EH","L","OW"],
        "world":["W","ER","L","D"],"this":["DH","IH","S"],"is":["IH","Z"],
        "voice":["V","OY","S"],"forge":["F","AO","R","JH"],"clear":["K","L","IH","R"],
        "speech":["S","P","IY","CH"],"welcome":["W","EH","L","K","AH","M"],
        "and":["AE","N","D"],"to":["T","UW"],"you":["Y","UW"],
    }
    import re
    def g2p(word):
        if word in LEXICON: return LEXICON[word]
        ph, i, w = [], 0, word.lower()
        while i < len(w):
            t, c = w[i:i+2], w[i]
            nc = w[i+1] if i+1 < len(w) else ""
            if t == "sh": ph.append("SH"); i += 2; continue
            if t in ("ee","ea"): ph.append("IY"); i += 2; continue
            if t == "oo": ph.append("UW"); i += 2; continue
            if c == "a": ph.append("AE")
            elif c == "e": ph.append("EH")
            elif c == "i": ph.append("IH")
            elif c == "o": ph.append("OW")
            elif c == "u": ph.append("AH")
            elif c == "b": ph.append("B"); 
            elif c == "d": ph.append("D")
            elif c == "f": ph.append("F")
            elif c == "g": ph.append("JH" if nc in "eiy" else "G")
            elif c == "h": ph.append("HH")
            elif c == "k": ph.append("K")
            elif c == "l": ph.append("L")
            elif c == "m": ph.append("M")
            elif c == "n": ph.append("N")
            elif c == "p": ph.append("P")
            elif c == "r": ph.append("R")
            elif c == "s": ph.append("Z" if i > 0 and w[i-1] in "aeiou" and nc in "aeiou" else "S")
            elif c == "t": ph.append("T")
            elif c == "v": ph.append("V")
            elif c == "w": ph.append("W")
            elif c == "z": ph.append("Z")
            i += 1
        return [p for p in ph if p] or ["AH"]

    def make_ph(ph, spd):
        if ph not in PHONEMES: ph = "SIL"
        f0, fmts, dur, voiced, nmix = PHONEMES[ph]
        dur = dur / max(spd, 0.3); n = max(int(SR * dur), 32)
        t = np.linspace(0, dur, n, endpoint=False)
        if ph == "SIL" or not fmts: return np.zeros(n, dtype=np.float32)
        src = (np.sin(2*np.pi*f0*t)*0.5 + signal.sawtooth(2*np.pi*f0*t)*0.3) if voiced and f0>0 else np.zeros(n)
        src = (1-nmix)*src + nmix*np.random.randn(n)*0.4
        out = src.copy()
        for fc, bw in fmts:
            fn = fc / (SR/2)
            if 0.01 < fn < 0.97:
                try: b, a = signal.iirpeak(fn, max(fc/max(bw,1), 0.5)); out = out*0.35+signal.lfilter(b,a,out)*0.65
                except: pass
        fade = min(int(SR*0.012), n//4)
        if fade > 0: out[:fade] *= np.linspace(0,1,fade); out[-fade:] *= np.linspace(1,0,fade)
        p = np.max(np.abs(out)); return (out/(p+1e-8)*0.7).astype(np.float32)

    words = re.findall(r"[a-z']+", text.lower())
    chunks = [make_ph(ph, speed) for w in words for ph in g2p(w)] + [make_ph("SIL", speed)]
    audio = np.concatenate(chunks) if chunks else np.zeros(SR//4, dtype=np.float32)
    if abs(pitch-1.0) > 0.05:
        s = signal.resample(audio, int(len(audio)/max(pitch,0.3)))
        audio = signal.resample(s, len(audio))
    b, a = signal.butter(1, 60/(SR/2), btype="high"); audio = signal.lfilter(b, a, audio)
    b2,a2 = signal.butter(4, 7500/(SR/2), btype="low"); audio = signal.lfilter(b2,a2,audio)
    peak = np.max(np.abs(audio))
    pcm = (audio/(peak+1e-8)*29000).astype(np.int16) if peak > 0.01 else np.zeros(len(audio), dtype=np.int16)
    buf = io.BytesIO(); wavfile.write(buf, SR, pcm); buf.seek(0); return buf


def synthesize(text: str, voice: str = None, language: str = "en",
               speed: float = 1.0, pitch: float = 1.0) -> io.BytesIO:
    """Master synthesis dispatcher — uses best available engine."""

    # ── 1. edge-tts ───────────────────────────────────────────────────────
    if HAS_EDGE_TTS:
        # Map speed/pitch to edge-tts format
        rate_pct  = int((speed - 1.0) * 100)
        rate_str  = f"{rate_pct:+d}%"
        pitch_hz  = int((pitch - 1.0) * 50)
        pitch_str = f"{pitch_hz:+d}Hz"
        # Default voice for language
        if not voice:
            voices = EDGE_VOICES.get(language, EDGE_VOICES["en"])
            voice = voices[0][0]
        return synth_edge_tts(text, voice=voice, rate=rate_str, pitch=pitch_str)

    # ── 2. gTTS ───────────────────────────────────────────────────────────
    if HAS_GTTS:
        lang_map = {"zh":"zh-CN","he":"iw","uk":"uk"}
        gtts_lang = lang_map.get(language, language)
        return synth_gtts(text, lang=gtts_lang)

    # ── 3. pyttsx3 ────────────────────────────────────────────────────────
    if HAS_PYTTSX3:
        rate_wpm = int(175 * speed)
        return synth_pyttsx3(text, rate=rate_wpm)

    # ── 4. Flite ──────────────────────────────────────────────────────────
    if HAS_FLITE:
        v = voice if voice in _flite_voices else "slt"
        return synth_flite(text, voice=v)

    # ── 5. Formant fallback ───────────────────────────────────────────────
    return synth_formant(text, speed=speed, pitch=pitch)


# ─────────────────────────────────────────────────────────────────────────────
#  FLASK APP
# ─────────────────────────────────────────────────────────────────────────────
app  = Flask(__name__, static_folder=None)
keys = {}   # api_key → record

@app.after_request
def cors(r):
    r.headers["Access-Control-Allow-Origin"]  = "*"
    r.headers["Access-Control-Allow-Headers"] = "Content-Type,X-Api-Key"
    r.headers["Access-Control-Allow-Methods"] = "GET,POST,OPTIONS"
    return r

@app.route("/", defaults={"p":""}, methods=["OPTIONS"])
@app.route("/<path:p>",            methods=["OPTIONS"])
def opt(p=""): return Response("", 204)

@app.route("/")
def tts_page(): return Response(TTS_HTML, mimetype="text/html")

@app.route("/stt")
def stt_page(): return Response(STT_HTML, mimetype="text/html")

@app.route("/docs")
def docs_page(): return Response(DOCS_HTML, mimetype="text/html")

@app.route("/api/status")
def api_status():
    return jsonify({
        "active_engine": ACTIVE_ENGINE,
        "engines": {
            "edge_tts":  HAS_EDGE_TTS,
            "gtts":      HAS_GTTS,
            "pyttsx3":   HAS_PYTTSX3,
            "flite":     HAS_FLITE,
            "formant":   True,
        },
        "quality": {
            "edge-tts": "neural-★★★★★",
            "gtts":     "neural-★★★★",
            "pyttsx3":  "system-★★★",
            "flite":    "synthesis-★★★",
            "formant":  "formant-★★",
        }.get(ACTIVE_ENGINE, "unknown"),
        "voices": {lang: [v[0] for v in vlist] for lang, vlist in EDGE_VOICES.items()} if HAS_EDGE_TTS else {},
        "languages_supported": list(EDGE_VOICES.keys()) if HAS_EDGE_TTS else ["en"],
    })

@app.route("/api/voices")
def api_voices():
    lang = request.args.get("lang", "en")
    if HAS_EDGE_TTS:
        voices = EDGE_VOICES.get(lang, EDGE_VOICES["en"])
        return jsonify({"voices": [{"id": v[0], "name": v[1]} for v in voices], "engine": "edge-tts"})
    return jsonify({"voices": [{"id":"default","name":"System Default"}], "engine": ACTIVE_ENGINE})

@app.route("/api/languages")
def api_languages():
    if HAS_EDGE_TTS:
        langs = [{"code": k, "name": LANG_NAMES.get(k,k), "voice_count": len(v)} for k,v in EDGE_VOICES.items()]
    else:
        langs = [{"code": "en", "name": "English", "voice_count": 1}]
    return jsonify({"languages": langs, "total": len(langs)})

def _do_synth(data):
    text     = data.get("text","").strip()
    language = data.get("language","en")
    voice    = data.get("voice") or None
    speed    = float(data.get("speed", 1.0))
    pitch    = float(data.get("pitch", 1.0))
    if not text: return None, "Text is required"
    try:
        buf = synthesize(text, voice=voice, language=language, speed=speed, pitch=pitch)
        return buf, None
    except Exception as e:
        return None, str(e)

@app.route("/api/synthesize/demo", methods=["POST"])
def synth_demo():
    data = request.get_json(force=True) or {}
    text = data.get("text","")
    if len(text) > 300:
        return jsonify({"error":"Demo limited to 300 characters. Generate an API key for full access."}), 400
    buf, err = _do_synth(data)
    if err: return jsonify({"error": err}), 400
    ct = "audio/wav"
    return send_file(buf, mimetype=ct, as_attachment=False, download_name="speech.wav")

@app.route("/api/synthesize", methods=["POST"])
def synth_full():
    key = request.headers.get("X-Api-Key","")
    if not key or key not in keys:
        return jsonify({"error":"Invalid or missing API key"}), 401
    data = request.get_json(force=True) or {}
    if len(data.get("text","")) > 5000:
        return jsonify({"error":"Text exceeds 5000 character limit"}), 400
    keys[key]["usage"] = keys[key].get("usage",0)+1
    buf, err = _do_synth(data)
    if err: return jsonify({"error": err}), 400
    return send_file(buf, mimetype="audio/wav", as_attachment=False, download_name="speech.wav")

@app.route("/api/keys/generate", methods=["POST"])
def gen_key():
    data  = request.get_json(force=True) or {}
    name  = data.get("name","").strip()
    email = data.get("email","")
    if not name: return jsonify({"error":"Name is required"}), 400
    raw = f"{name}-{time.time()}-{uuid.uuid4()}"
    key = "vf_" + hashlib.sha256(raw.encode()).hexdigest()[:40]
    keys[key] = {"name":name,"email":email,"created":time.time(),"usage":0,"limit":10000}
    return jsonify({"api_key":key,"name":name,"limit":10000,"usage":0})


# ─────────────────────────────────────────────────────────────────────────────
#  TTS PAGE HTML
# ─────────────────────────────────────────────────────────────────────────────
TTS_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>VoiceForge — Text to Speech</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet"/>
<style>
:root{
  --bg:#06060f;--s1:#0d0d1a;--s2:#131326;--s3:#1a1a30;
  --bd:#22223a;--bd2:#2e2e50;
  --ac:#6c63ff;--ac2:#ff6b47;--ac3:#00d68f;--ac4:#ffd166;
  --tx:#eeeef8;--mu:#7070a0;--mu2:#4a4a70;
  --glow:rgba(108,99,255,.15);--glow2:rgba(0,214,143,.12)
}
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
html{scroll-behavior:smooth}
body{font-family:'Inter',sans-serif;background:var(--bg);color:var(--tx);min-height:100vh;overflow-x:hidden}

/* Animated background */
body::before{content:'';position:fixed;inset:0;pointer-events:none;z-index:0;
  background:
    radial-gradient(circle 800px at 10% 20%, rgba(108,99,255,.06) 0%, transparent 60%),
    radial-gradient(circle 600px at 90% 80%, rgba(255,107,71,.04) 0%, transparent 60%),
    radial-gradient(circle 400px at 60% 40%, rgba(0,214,143,.03) 0%, transparent 60%)}

/* ── NAVBAR ── */
nav{position:sticky;top:0;z-index:100;
    display:flex;align-items:center;justify-content:space-between;
    padding:0 40px;height:60px;
    background:rgba(6,6,15,.9);backdrop-filter:blur(20px);
    border-bottom:1px solid var(--bd)}
.logo{font-size:1.25rem;font-weight:800;letter-spacing:-.5px;
      background:linear-gradient(135deg,#a78bfa,#6c63ff,#4fd1c5);
      -webkit-background-clip:text;-webkit-text-fill-color:transparent}
.nav-right{display:flex;align-items:center;gap:8px}
.btn{display:inline-flex;align-items:center;gap:6px;padding:7px 16px;
     border-radius:8px;font-family:inherit;font-size:.8rem;font-weight:600;
     cursor:pointer;transition:all .18s;border:1px solid transparent;text-decoration:none}
.btn-ghost{background:transparent;border-color:var(--bd);color:var(--mu)}
.btn-ghost:hover{border-color:var(--ac);color:var(--ac)}
.btn-ghost{background:transparent;border-color:var(--bd);color:var(--mu)}
.btn-ghost:hover{border-color:var(--ac);color:var(--ac)}
.btn-green{background:var(--ac3);color:#022;border-color:var(--ac3)}
.btn-green:hover{box-shadow:0 4px 18px rgba(0,214,143,.4);transform:translateY(-1px)}
.btn-orange{background:var(--ac2);color:#fff;border-color:var(--ac2)}
.btn-orange:hover{box-shadow:0 4px 18px rgba(255,107,71,.4);transform:translateY(-1px)}
.btn-primary{background:var(--ac);color:#fff;border-color:var(--ac)}
.btn-primary:hover{box-shadow:0 4px 18px rgba(108,99,255,.4);transform:translateY(-1px)}

/* ── ENGINE STATUS BANNER ── */
.engine-bar{position:relative;z-index:1;background:var(--s1);border-bottom:1px solid var(--bd);
            padding:10px 40px;display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.eng-label{font-size:.75rem;font-weight:600;color:var(--mu);text-transform:uppercase;letter-spacing:.8px}
.eng-chips{display:flex;gap:6px;flex-wrap:wrap}
.chip{padding:3px 10px;border-radius:100px;font-size:.7rem;font-weight:600;display:flex;align-items:center;gap:4px}
.chip-active{background:rgba(0,214,143,.15);border:1px solid rgba(0,214,143,.35);color:var(--ac3)}
.chip-inactive{background:rgba(70,70,100,.3);border:1px solid var(--bd);color:var(--mu2)}
.eng-install{margin-left:auto;font-size:.72rem;color:var(--mu);font-family:'JetBrains Mono',monospace}
.eng-install code{color:var(--ac4);background:rgba(255,209,102,.08);padding:2px 6px;border-radius:4px}

/* ── HERO ── */
.hero{text-align:center;padding:64px 20px 40px;position:relative;z-index:1}
.hero-eyebrow{display:inline-flex;align-items:center;gap:8px;margin-bottom:18px;
  padding:5px 14px;background:rgba(108,99,255,.1);border:1px solid rgba(108,99,255,.25);
  border-radius:100px;font-size:.72rem;font-weight:600;color:#a78bfa;letter-spacing:.8px;text-transform:uppercase}
.hero h1{font-size:clamp(2.4rem,5.5vw,4.5rem);font-weight:800;line-height:1.06;
  letter-spacing:-2.5px;margin-bottom:14px}
.grad{background:linear-gradient(135deg,#a78bfa 0%,#6c63ff 40%,#4fd1c5 100%);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent}
.hero-sub{font-size:1rem;color:var(--mu);max-width:440px;margin:0 auto 28px;line-height:1.75}
.hero-pills{display:flex;justify-content:center;gap:8px;flex-wrap:wrap}
.pill{padding:6px 14px;border-radius:100px;font-size:.78rem;font-weight:600;
  border:1px solid var(--bd2);color:var(--mu);background:var(--s1)}

/* ── STT PROMO ── */
.stt-promo{position:relative;z-index:1;max-width:680px;margin:0 auto 32px;padding:0 20px}
.stt-card{background:linear-gradient(135deg,rgba(0,214,143,.07),rgba(0,214,143,.02));
  border:1px solid rgba(0,214,143,.2);border-radius:14px;
  padding:18px 24px;display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap}
.stt-card h3{font-size:.95rem;font-weight:700;margin-bottom:3px}
.stt-card p{font-size:.78rem;color:var(--mu);line-height:1.5}
.stt-btn{padding:9px 22px;border:none;border-radius:8px;
  background:var(--ac3);color:#022;font-family:inherit;font-size:.82rem;font-weight:700;
  cursor:pointer;white-space:nowrap;transition:all .18s;text-decoration:none;display:inline-block}
.stt-btn:hover{transform:translateY(-1px);box-shadow:0 6px 20px rgba(0,214,143,.4)}

/* ── STUDIO ── */
.studio{max-width:1100px;margin:0 auto;padding:0 20px 80px;position:relative;z-index:1}

/* Language grid */
.lang-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(145px,1fr));gap:8px;margin-bottom:28px}
.lang-card{background:var(--s1);border:1px solid var(--bd);border-radius:10px;
  padding:10px 14px;cursor:pointer;transition:all .18s;position:relative}
.lang-card:hover{border-color:var(--ac);background:var(--s2)}
.lang-card.sel{border-color:var(--ac);background:rgba(108,99,255,.08);
  box-shadow:0 0 0 1px var(--ac)}
.lang-name{font-size:.84rem;font-weight:600}
.lang-count{font-size:.68rem;color:var(--mu);margin-top:1px}
.lang-flag{font-size:1.1rem;margin-bottom:4px}
.lang-chk{position:absolute;top:7px;right:7px;width:16px;height:16px;border-radius:50%;
  background:var(--ac);display:none;align-items:center;justify-content:center;font-size:.5rem;color:#fff}
.lang-card.sel .lang-chk{display:flex}

/* Main panel */
.main-panel{background:var(--s1);border:1px solid var(--bd);border-radius:18px;padding:28px}
.panel-title{font-size:.7rem;font-weight:700;letter-spacing:2px;text-transform:uppercase;color:var(--ac);margin-bottom:18px}

.row2{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:12px}
.fg{display:flex;flex-direction:column;gap:5px}
.fg label{font-size:.7rem;font-weight:600;color:var(--mu);text-transform:uppercase;letter-spacing:.8px}
.fc{background:var(--s2);border:1px solid var(--bd);border-radius:8px;padding:10px 13px;
  color:var(--tx);font-family:inherit;font-size:.89rem;width:100%;transition:border-color .18s}
.fc:focus{outline:none;border-color:var(--ac)}
.fc option{background:var(--s2)}
textarea.fc{resize:vertical;min-height:120px;line-height:1.65}
.cc{font-size:.69rem;color:var(--mu);text-align:right;margin-top:3px;font-family:'JetBrains Mono'}
.cc.w{color:var(--ac2)}

/* Sliders */
.sliders{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-bottom:12px}
.sl-wrap{display:flex;flex-direction:column;gap:5px}
.sl-wrap label{font-size:.7rem;font-weight:600;color:var(--mu);text-transform:uppercase;letter-spacing:.7px}
.sl-inner{display:flex;align-items:center;gap:8px}
.sl-inner input[type=range]{flex:1;accent-color:var(--ac);cursor:pointer}
.sl-val{font-size:.73rem;font-family:'JetBrains Mono';color:var(--ac);min-width:30px;text-align:right}

/* API Key */
.keyrow{display:flex;gap:10px;align-items:center;margin-bottom:12px;
  padding:10px 13px;border:1px solid var(--bd);border-radius:8px;background:var(--s2);flex-wrap:wrap}
.keylbl{font-size:.7rem;color:var(--mu);white-space:nowrap;font-weight:600}
.keyinp{flex:1;min-width:0;background:none;border:none;color:var(--tx);
  font-family:'JetBrains Mono';font-size:.82rem;outline:none}
.keynote{font-size:.69rem;color:var(--mu)}
.keynote a{color:var(--ac);cursor:pointer;text-decoration:underline}

/* Synth button */
.synth-btn{width:100%;padding:14px;border:none;border-radius:10px;
  background:linear-gradient(135deg,var(--ac),#5250e0);
  color:#fff;font-family:inherit;font-size:.93rem;font-weight:700;
  cursor:pointer;transition:all .2s;display:flex;align-items:center;justify-content:center;gap:8px}
.synth-btn:hover:not(:disabled){transform:translateY(-2px);box-shadow:0 10px 28px rgba(108,99,255,.5)}
.synth-btn:disabled{opacity:.45;cursor:not-allowed;transform:none}
.spin{width:16px;height:16px;border:2px solid rgba(255,255,255,.3);border-top-color:#fff;
  border-radius:50%;animation:spin .7s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}

/* Warn bar */
.wbar{background:rgba(255,107,71,.07);border:1px solid rgba(255,107,71,.25);
  border-radius:8px;padding:9px 13px;font-size:.8rem;color:var(--ac2);
  margin-bottom:12px;display:none}
.wbar.on{display:block}

/* Result */
.result{margin-top:14px;padding:18px;border:1px solid rgba(0,214,143,.3);
  border-radius:10px;background:rgba(0,214,143,.04);display:none}
.result.on{display:block}
.res-hdr{display:flex;align-items:center;justify-content:space-between;margin-bottom:12px;flex-wrap:wrap;gap:7px}
.res-title{font-size:.78rem;color:var(--ac3);font-weight:700;display:flex;align-items:center;gap:6px}
.res-engine{font-size:.66rem;color:var(--mu);font-family:'JetBrains Mono';
  padding:2px 7px;background:rgba(108,99,255,.1);border:1px solid var(--bd2);border-radius:100px}
.dl-btn{padding:6px 13px;border:1px solid var(--ac3);border-radius:6px;
  background:transparent;color:var(--ac3);font-family:inherit;font-size:.74rem;cursor:pointer;transition:all .16s}
.dl-btn:hover{background:var(--ac3);color:#022}
audio{width:100%;border-radius:7px;margin-bottom:10px}
.rmeta{display:flex;gap:12px;flex-wrap:wrap}
.rmi{font-size:.72rem;color:var(--mu);font-family:'JetBrains Mono'}
.rmi strong{color:var(--tx)}

/* Modal */
.overlay{position:fixed;inset:0;background:rgba(0,0,0,.8);backdrop-filter:blur(12px);
  z-index:200;display:none;align-items:center;justify-content:center;padding:16px}
.overlay.on{display:flex}
.modal{background:var(--s1);border:1px solid var(--bd);border-radius:16px;padding:30px;
  width:100%;max-height:86vh;overflow-y:auto;animation:mup .24s ease}
.msm{max-width:440px}
@keyframes mup{from{transform:translateY(14px);opacity:0}to{transform:translateY(0);opacity:1}}
.mhdr{display:flex;align-items:center;justify-content:space-between;margin-bottom:22px}
.mttl{font-size:1.1rem;font-weight:700}
.mcls{background:none;border:none;color:var(--mu);font-size:1.2rem;cursor:pointer;line-height:1}
.mcls:hover{color:var(--tx)}
.mform{display:flex;flex-direction:column;gap:12px}
.kres{padding:13px;background:var(--s2);border:1px solid var(--ac);border-radius:8px;display:none}
.kres.on{display:block}
.kres-lbl{font-size:.68rem;color:var(--ac);font-weight:700;text-transform:uppercase;letter-spacing:1px;margin-bottom:6px}
.kres-val{font-family:'JetBrains Mono';font-size:.79rem;word-break:break-all;color:var(--tx)}
.copy-btn{margin-top:8px;padding:6px 12px;border-radius:6px;border:1px solid var(--ac);
  background:transparent;color:var(--ac);font-family:inherit;font-size:.76rem;cursor:pointer;transition:all .16s}
.copy-btn:hover{background:var(--ac);color:#fff}
.submit-btn{padding:12px;border:none;border-radius:8px;background:var(--ac2);color:#fff;
  font-family:inherit;font-size:.89rem;font-weight:700;cursor:pointer;transition:all .16s}
.submit-btn:hover{background:#e5522f}

/* Section label */
.slabel{font-size:.68rem;font-weight:700;letter-spacing:2px;text-transform:uppercase;
  color:var(--mu);margin-bottom:10px;display:flex;align-items:center;gap:7px}
.slabel::after{content:'';flex:1;height:1px;background:var(--bd)}

/* Toast */
.toast{position:fixed;bottom:24px;right:24px;z-index:999;
  padding:10px 18px;border-radius:8px;font-size:.82rem;font-weight:600;
  background:var(--s2);border:1px solid var(--ac3);color:var(--ac3);
  transform:translateY(70px);opacity:0;transition:all .25s;max-width:280px;pointer-events:none}
.toast.on{transform:translateY(0);opacity:1}
.toast.err{border-color:var(--ac2);color:var(--ac2)}

footer{border-top:1px solid var(--bd);padding:20px 40px;display:flex;align-items:center;
  justify-content:space-between;color:var(--mu);font-size:.76rem;position:relative;z-index:1;flex-wrap:wrap;gap:8px}
footer a{color:var(--mu);text-decoration:none;margin-left:14px;cursor:pointer}
footer a:hover{color:var(--ac)}

@media(max-width:700px){
  nav{padding:0 14px}.hero{padding:44px 14px 30px}
  .engine-bar{padding:8px 14px}.studio{padding:0 12px 56px}
  .row2,.sliders{grid-template-columns:1fr}.lang-grid{grid-template-columns:repeat(auto-fill,minmax(120px,1fr))}
  .keyrow{flex-direction:column;align-items:flex-start}footer{padding:16px 14px}
}
</style>
</head>
<body>

<nav>
  <div class="logo">VoiceForge</div>
  <div class="nav-right">
    <a href="/docs" class="btn btn-ghost">📄 API Docs</a>
    <a href="/stt" class="btn btn-green">🎤 Speech to Text</a>
    <button class="btn btn-orange" onclick="openKey()">🔑 API Key</button>
  </div>
</nav>

<div class="engine-bar" id="engbar">
  <span class="eng-label">TTS Engine</span>
  <div class="eng-chips" id="engchips">Loading…</div>
  <span class="eng-install" id="enginstall"></span>
</div>

<section class="hero">
  <div class="hero-eyebrow">🎙️ Multi-Engine TTS Platform</div>
  <h1>Natural <span class="grad">Speech</span><br>from Any Text</h1>
  <p class="hero-sub">Free neural voices · 30+ languages · No API key needed for demo</p>
  <div class="hero-pills">
    <span class="pill">✅ Microsoft Neural</span>
    <span class="pill">✅ 400+ Voices</span>
    <span class="pill">✅ 70+ Languages</span>
    <span class="pill">✅ 100% Free</span>
  </div>
</section>

<div class="stt-promo">
  <div class="stt-card">
    <div>
      <h3>🎤 Need Speech to Text?</h3>
      <p>Speak into your mic → get text instantly → send it back to TTS with one click</p>
    </div>
    <a href="/stt" class="stt-btn">Open STT →</a>
  </div>
</div>

<main class="studio">

  <div class="slabel">Step 1 — Choose Language</div>
  <div class="lang-grid" id="lang-grid">Loading…</div>

  <div class="main-panel">
    <div class="panel-title">Step 2 — Configure &amp; Synthesize</div>
    <div class="wbar" id="wbar">⚠️ Please select a language above first.</div>

    <div class="row2">
      <div class="fg">
        <label>Voice</label>
        <select class="fc" id="voice-sel">
          <option value="">Select language first →</option>
        </select>
      </div>
      <div class="fg">
        <label>Selected Language</label>
        <select class="fc" id="lang-sel" onchange="onLangSelChange()">
          <option value="">— Pick language above —</option>
        </select>
      </div>
    </div>

    <div class="sliders">
      <div class="sl-wrap">
        <label>Speed</label>
        <div class="sl-inner">
          <input type="range" id="speed" min="0.5" max="2.0" step="0.05" value="1.0"
            oninput="document.getElementById('sv').textContent=parseFloat(this.value).toFixed(2)+'×'"/>
          <span class="sl-val" id="sv">1.00×</span>
        </div>
      </div>
      <div class="sl-wrap">
        <label>Pitch</label>
        <div class="sl-inner">
          <input type="range" id="pitch" min="0.5" max="2.0" step="0.05" value="1.0"
            oninput="document.getElementById('pv').textContent=parseFloat(this.value).toFixed(2)+'×'"/>
          <span class="sl-val" id="pv">1.00×</span>
        </div>
      </div>
      <div class="sl-wrap">
        <label>Volume</label>
        <div class="sl-inner">
          <input type="range" id="volume" min="0.1" max="1.0" step="0.05" value="1.0"
            oninput="document.getElementById('vv').textContent=Math.round(parseFloat(this.value)*100)+'%'"/>
          <span class="sl-val" id="vv">100%</span>
        </div>
      </div>
    </div>

    <div class="fg" style="margin-bottom:12px">
      <label>Text to Synthesize</label>
      <textarea class="fc" id="txt"
        placeholder="Type or paste your text here…&#10;&#10;Demo: up to 300 characters | With API key: up to 5000 characters&#10;&#10;Try: Hello, welcome to VoiceForge! This is a clear, natural neural voice."
        oninput="updateCC()"></textarea>
      <div class="cc" id="cc">0 / 300 (demo)</div>
    </div>

    <div class="keyrow">
      <span class="keylbl">🔑 API Key</span>
      <input class="keyinp" id="keyinp" type="text" placeholder="vf_xxxxxxxx… (optional — unlocks 5000 chars)"
        oninput="updateCC()"/>
      <span class="keynote">No key? <a onclick="openKey()">Generate free →</a></span>
    </div>

    <button class="synth-btn" id="sbtn" onclick="doSynth()">
      <span id="sico">🎙️</span>
      <span id="slbl">Convert to Speech</span>
    </button>

    <div class="result" id="result">
      <div class="res-hdr">
        <div class="res-title">
          ✅ Speech Ready
          <span class="res-engine" id="re">—</span>
        </div>
        <button class="dl-btn" onclick="dlAudio()">⬇ Download WAV</button>
      </div>
      <audio controls id="aplayer"></audio>
      <div class="rmeta">
        <div class="rmi">Voice: <strong id="rm-voice">—</strong></div>
        <div class="rmi">Language: <strong id="rm-lang">—</strong></div>
        <div class="rmi">Characters: <strong id="rm-chars">—</strong></div>
      </div>
    </div>
  </div>
</main>

<footer>
  <div>© 2024 VoiceForge — Free Neural TTS Platform</div>
  <div>
    <a href="/stt">Speech to Text</a>
    <a onclick="openKey()">API Key</a>
  </div>
</footer>

<!-- API Key Modal -->
<div class="overlay" id="koverlay" onclick="bgc(event,'koverlay')">
  <div class="modal msm">
    <div class="mhdr">
      <div class="mttl">🔑 Generate API Key</div>
      <button class="mcls" onclick="cm('koverlay')">✕</button>
    </div>
    <div class="mform">
      <div class="fg"><label>Your Name *</label>
        <input class="fc" id="kname" type="text" placeholder="Your name or app name"/></div>
      <div class="fg"><label>Email (optional)</label>
        <input class="fc" id="kemail" type="email" placeholder="you@example.com"/></div>
      <button class="submit-btn" onclick="genKey()">⚡ Generate Free API Key</button>
      <div class="kres" id="kresult">
        <div class="kres-lbl">Your API Key (copy and save it!)</div>
        <div class="kres-val" id="krval"></div>
        <button class="copy-btn" onclick="copyKey()">📋 Copy Key</button>
        <p style="font-size:.69rem;color:var(--mu);margin-top:8px">Paste this into the API Key field to unlock 5000-character synthesis.</p>
      </div>
    </div>
  </div>
</div>

<div class="toast" id="toast"></div>

<script>
const FLAGS = {en:'🇺🇸',hi:'🇮🇳',es:'🇪🇸',fr:'🇫🇷',de:'🇩🇪',it:'🇮🇹',pt:'🇧🇷',
  ja:'🇯🇵',ko:'🇰🇷',zh:'🇨🇳',ar:'🇸🇦',ru:'🇷🇺',nl:'🇳🇱',pl:'🇵🇱',
  tr:'🇹🇷',sv:'🇸🇪',da:'🇩🇰',fi:'🇫🇮',id:'🇮🇩',vi:'🇻🇳',
  uk:'🇺🇦',cs:'🇨🇿',el:'🇬🇷',he:'🇮🇱',th:'🇹🇭',ro:'🇷🇴',hu:'🇭🇺'};

let status={},allLangs=[],selLang=null,lastBlob=null,lastVoice='';

async function init(){
  const r = await fetch('/api/status');
  status = await r.json();
  renderEngineBar();
  const lr = await fetch('/api/languages');
  const ld = await lr.json();
  allLangs = ld.languages;
  renderLangGrid(allLangs);
  populateLangSel(allLangs);
  // Auto-select English
  selLang='en'; document.getElementById('lang-sel').value='en';
  await loadVoices('en');
  document.querySelectorAll('.lang-card').forEach(c=>{
    if(c.dataset.lang==='en'){c.classList.add('sel');}
  });
  // Handle STT redirect
  const p=new URLSearchParams(window.location.search);
  const tts=p.get('tts');
  if(tts){
    const ta=document.getElementById('txt');
    ta.value=decodeURIComponent(tts); updateCC();
    ta.scrollIntoView({behavior:'smooth',block:'center'});
    toast('📝 Text loaded from Speech-to-Text!');
    window.history.replaceState({},'','/');
  }
}

function renderEngineBar(){
  const chips=document.getElementById('engchips');
  const engines=[
    {key:'edge_tts',  label:'edge-tts (Neural ★★★★★)',    install:'pip install edge-tts'},
    {key:'gtts',      label:'gTTS (Google ★★★★)',          install:'pip install gTTS'},
    {key:'pyttsx3',   label:'pyttsx3 (System ★★★)',        install:'pip install pyttsx3'},
    {key:'flite',     label:'Flite (Offline ★★★)',          install:'Linux only'},
    {key:'formant',   label:'Formant (Fallback ★★)',        install:'built-in'},
  ];
  chips.innerHTML=engines.map(e=>{
    const active=e.key==='formant'||status.engines[e.key];
    const isActive=e.key.replace('_','-')===status.active_engine||
                   (e.key==='formant'&&status.active_engine==='formant');
    let cls=isActive?'chip chip-active':'chip chip-inactive';
    return `<span class="${cls}">${isActive?'●':''} ${e.label}</span>`;
  }).join('');
  const eng=status.active_engine||'formant';
  if(!status.engines.edge_tts){
    document.getElementById('enginstall').innerHTML=
      `Best quality: <code>pip install edge-tts</code> then restart`;
  } else {
    document.getElementById('enginstall').innerHTML=
      `<span style="color:var(--ac3)">✅ Microsoft Neural voices active</span>`;
  }
}

function renderLangGrid(langs){
  const g=document.getElementById('lang-grid');
  g.innerHTML=langs.map(l=>`
    <div class="lang-card${selLang===l.code?' sel':''}" data-lang="${l.code}" onclick="selLanguage('${l.code}')">
      <div class="lang-flag">${FLAGS[l.code]||'🌐'}</div>
      <div class="lang-name">${l.name}</div>
      <div class="lang-count">${l.voice_count||1} voice${l.voice_count!==1?'s':''}</div>
      <div class="lang-chk">✓</div>
    </div>`).join('');
}

function populateLangSel(langs){
  document.getElementById('lang-sel').innerHTML=
    '<option value="">— Pick language above —</option>'+
    langs.map(l=>`<option value="${l.code}">${FLAGS[l.code]||''} ${l.name}</option>`).join('');
}

async function selLanguage(code){
  selLang=code;
  document.querySelectorAll('.lang-card').forEach(c=>c.classList.remove('sel'));
  const c=document.querySelector(`.lang-card[data-lang="${code}"]`);
  if(c)c.classList.add('sel');
  document.getElementById('lang-sel').value=code;
  document.getElementById('wbar').classList.remove('on');
  await loadVoices(code);
}

async function onLangSelChange(){
  const v=document.getElementById('lang-sel').value;
  if(v) await selLanguage(v);
}

async function loadVoices(lang){
  const r=await fetch('/api/voices?lang='+lang);
  const d=await r.json();
  const vs=document.getElementById('voice-sel');
  vs.innerHTML=d.voices.map(v=>`<option value="${v.id}">${v.name}</option>`).join('');
  lastVoice=d.voices[0]?.id||'';
}

function updateCC(){
  const hk=document.getElementById('keyinp').value.trim().startsWith('vf_');
  const lim=hk?5000:300; const n=document.getElementById('txt').value.length;
  const el=document.getElementById('cc');
  el.textContent=`${n} / ${lim} (${hk?'API key':'demo'})`;
  el.className='cc'+(n>lim?' w':'');
}

async function doSynth(){
  const txt=document.getElementById('txt').value.trim();
  const lang=document.getElementById('lang-sel').value;
  const voice=document.getElementById('voice-sel').value;
  const key=document.getElementById('keyinp').value.trim();
  const speed=parseFloat(document.getElementById('speed').value);
  const pitch=parseFloat(document.getElementById('pitch').value);

  if(!lang){document.getElementById('wbar').classList.add('on');document.getElementById('lang-grid').scrollIntoView({behavior:'smooth'});return;}
  if(!txt){toast('Please enter some text',true);return;}
  const demo=!key.startsWith('vf_'), lim=demo?300:5000;
  if(txt.length>lim){toast(`Text too long (${txt.length}/${lim} chars)${demo?' — generate an API key':''}`  ,true);return;}

  const btn=document.getElementById('sbtn');
  btn.disabled=true;
  document.getElementById('sico').innerHTML='<div class="spin"></div>';
  document.getElementById('slbl').textContent='Synthesizing…';
  document.getElementById('result').classList.remove('on');
  lastBlob=null;

  try{
    const ep=demo?'/api/synthesize/demo':'/api/synthesize';
    const hdr={'Content-Type':'application/json'};
    if(!demo)hdr['X-Api-Key']=key;
    const res=await fetch(ep,{method:'POST',headers:hdr,
      body:JSON.stringify({text:txt,language:lang,voice,speed,pitch})});
    if(!res.ok){let e='Error';try{const j=await res.json();e=j.error||e;}catch(_){}throw new Error(e);}
    lastBlob=await res.blob();
    if(lastBlob.size<100)throw new Error('Audio too small — check server console');
    const url=URL.createObjectURL(lastBlob);
    const ap=document.getElementById('aplayer');
    ap.src=url; ap.load();
    document.getElementById('rm-voice').textContent=voice||'default';
    document.getElementById('rm-lang').textContent=lang;
    document.getElementById('rm-chars').textContent=txt.length;
    document.getElementById('re').textContent=status.active_engine||'';
    document.getElementById('result').classList.add('on');
    ap.play().catch(()=>{});
    toast('🎙️ Speech generated!');
  }catch(e){toast(e.message,true);}
  finally{
    btn.disabled=false;
    document.getElementById('sico').textContent='🎙️';
    document.getElementById('slbl').textContent='Convert to Speech';
  }
}

function dlAudio(){
  if(!lastBlob){toast('Generate audio first',true);return;}
  const a=document.createElement('a');
  a.href=URL.createObjectURL(lastBlob);
  a.download='voiceforge_speech.wav'; a.click();
}

async function genKey(){
  const name=document.getElementById('kname').value.trim();
  const email=document.getElementById('kemail').value.trim();
  if(!name){toast('Enter your name',true);return;}
  const r=await fetch('/api/keys/generate',{method:'POST',
    headers:{'Content-Type':'application/json'},body:JSON.stringify({name,email})});
  const d=await r.json();
  if(!r.ok){toast(d.error||'Failed',true);return;}
  document.getElementById('krval').textContent=d.api_key;
  document.getElementById('kresult').classList.add('on');
  toast('🔑 API key generated!');
}

function copyKey(){
  const k=document.getElementById('krval').textContent;
  navigator.clipboard.writeText(k).then(()=>toast('Copied!')).catch(()=>{
    const i=document.createElement('input');i.value=k;document.body.appendChild(i);
    i.select();document.execCommand('copy');document.body.removeChild(i);toast('Copied!');
  });
}

function openKey(){document.getElementById('koverlay').classList.add('on');}
function cm(id){document.getElementById(id).classList.remove('on');}
function bgc(e,id){if(e.target.id===id)cm(id);}

let _tt;
function toast(msg,err=false){
  const t=document.getElementById('toast');
  t.textContent=msg;t.className='toast'+(err?' err':'')+' on';
  clearTimeout(_tt);_tt=setTimeout(()=>t.className='toast',3800);
}

init();
</script>
</body>
</html>"""


# ─────────────────────────────────────────────────────────────────────────────
#  STT PAGE HTML
# ─────────────────────────────────────────────────────────────────────────────
STT_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>VoiceForge — Speech to Text</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet"/>
<style>
:root{--bg:#06060f;--s1:#0d0d1a;--s2:#131326;--bd:#22223a;--bd2:#2e2e50;
  --ac:#6c63ff;--ac2:#ff6b47;--ac3:#00d68f;--ac4:#ffd166;--tx:#eeeef8;--mu:#7070a0;--red:#ff4a6a}
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Inter',sans-serif;background:var(--bg);color:var(--tx);min-height:100vh;overflow-x:hidden}
body::before{content:'';position:fixed;inset:0;pointer-events:none;z-index:0;
  background:radial-gradient(circle 700px at 85% 15%,rgba(0,214,143,.07) 0%,transparent 60%),
             radial-gradient(circle 500px at 15% 80%,rgba(108,99,255,.05) 0%,transparent 60%)}
nav{position:sticky;top:0;z-index:100;display:flex;align-items:center;justify-content:space-between;
    padding:0 40px;height:60px;background:rgba(6,6,15,.9);backdrop-filter:blur(20px);border-bottom:1px solid var(--bd)}
.logo{font-size:1.25rem;font-weight:800;letter-spacing:-.5px;
      background:linear-gradient(135deg,#a78bfa,#6c63ff,#4fd1c5);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.btn{display:inline-flex;align-items:center;gap:6px;padding:7px 16px;border-radius:8px;
     font-family:inherit;font-size:.8rem;font-weight:600;cursor:pointer;transition:all .18s;
     border:1px solid transparent;text-decoration:none}
.btn-purple{background:var(--ac);color:#fff}
.btn-purple:hover{box-shadow:0 4px 18px rgba(108,99,255,.4);transform:translateY(-1px)}

.hero{text-align:center;padding:60px 20px 36px;position:relative;z-index:1}
.eyebrow{display:inline-flex;align-items:center;gap:8px;margin-bottom:16px;
  padding:5px 14px;background:rgba(0,214,143,.1);border:1px solid rgba(0,214,143,.25);
  border-radius:100px;font-size:.72rem;font-weight:600;color:var(--ac3);letter-spacing:.8px;text-transform:uppercase}
.hero h1{font-size:clamp(2.2rem,5vw,4rem);font-weight:800;line-height:1.06;letter-spacing:-2px;margin-bottom:12px}
.grad-g{background:linear-gradient(135deg,var(--ac3),#5aefc0);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.hero-sub{font-size:.97rem;color:var(--mu);max-width:420px;margin:0 auto 14px;line-height:1.72}
.compat-note{font-size:.75rem;color:var(--mu);padding:5px 12px;background:rgba(0,214,143,.05);
  border:1px solid rgba(0,214,143,.15);border-radius:6px;display:inline-block}

.main{max-width:780px;margin:0 auto;padding:28px 20px 80px;position:relative;z-index:1}

/* Config row */
.cfg-row{display:grid;grid-template-columns:1fr auto auto;gap:10px;align-items:end;margin-bottom:20px}
.fg{display:flex;flex-direction:column;gap:5px}
.fg label{font-size:.7rem;font-weight:600;color:var(--mu);text-transform:uppercase;letter-spacing:.8px}
.fc{background:var(--s2);border:1px solid var(--bd);border-radius:8px;padding:9px 12px;
  color:var(--tx);font-family:inherit;font-size:.88rem;transition:border-color .18s;width:100%}
.fc:focus{outline:none;border-color:var(--ac3)}
.fc option{background:var(--s2)}
.tog{display:flex;flex-direction:column;gap:5px;align-items:center}
.tog label{font-size:.68rem;font-weight:600;color:var(--mu);text-transform:uppercase;letter-spacing:.7px;white-space:nowrap}
.tog input[type=checkbox]{width:18px;height:18px;accent-color:var(--ac3);cursor:pointer}

/* Mic */
.mic-section{display:flex;flex-direction:column;align-items:center;gap:16px;margin-bottom:24px;padding:32px 20px}
.mic-outer{width:120px;height:120px;border-radius:50%;display:flex;align-items:center;justify-content:center;position:relative;cursor:pointer}
.mic-ring{position:absolute;inset:-6px;border-radius:50%;border:2px solid rgba(0,214,143,.2);transition:all .3s}
.mic-outer.listening .mic-ring{border-color:rgba(255,74,106,.4);animation:ringpulse 1.1s ease-in-out infinite}
@keyframes ringpulse{0%,100%{transform:scale(1);opacity:1}50%{transform:scale(1.15);opacity:.6}}
.mic-btn{width:100%;height:100%;border-radius:50%;border:none;cursor:pointer;transition:all .25s;
  font-size:2.8rem;display:flex;align-items:center;justify-content:center;
  background:linear-gradient(135deg,#00d68f,#00a86b);box-shadow:0 8px 28px rgba(0,214,143,.3)}
.mic-btn.listening{background:linear-gradient(135deg,#ff4a6a,#c4003a);box-shadow:0 8px 36px rgba(255,74,106,.5)}
.mic-btn:hover{transform:scale(1.05)}
.mic-status{font-size:.88rem;font-weight:600;color:var(--mu);text-align:center}
.mic-status.live{color:var(--red);display:flex;align-items:center;gap:6px}
.mic-status.live::before{content:'';width:8px;height:8px;border-radius:50%;background:var(--red);animation:blink .7s ease-in-out infinite}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.3}}
.mic-status.done{color:var(--ac3)}

/* Interim */
.interim{min-height:44px;padding:12px 16px;background:rgba(108,99,255,.05);
  border:1px dashed rgba(108,99,255,.2);border-radius:9px;
  font-size:.9rem;color:rgba(238,238,248,.4);font-style:italic;line-height:1.65;margin-bottom:14px}
.interim.live{border-color:rgba(255,74,106,.3);color:rgba(255,74,106,.6)}

/* Transcript */
.tp{background:var(--s1);border:1px solid var(--bd);border-radius:14px;padding:22px}
.tp-hdr{display:flex;align-items:center;justify-content:space-between;margin-bottom:14px;flex-wrap:wrap;gap:8px}
.tp-title{font-size:.93rem;font-weight:700;display:flex;align-items:center;gap:7px}
.tp-acts{display:flex;gap:7px}
.act{padding:6px 13px;border-radius:6px;border:1px solid var(--bd);background:transparent;
  color:var(--mu);font-family:inherit;font-size:.74rem;cursor:pointer;transition:all .16s}
.act:hover{border-color:var(--ac);color:var(--ac)}
.act.danger:hover{border-color:var(--red);color:var(--red)}
textarea.transcript{width:100%;min-height:190px;background:var(--s2);border:1px solid var(--bd);
  border-radius:8px;padding:14px;color:var(--tx);font-family:inherit;font-size:.93rem;
  line-height:1.7;resize:vertical;outline:none;transition:border-color .18s}
textarea.transcript:focus{border-color:var(--ac3)}
.wc{font-size:.69rem;color:var(--mu);margin-top:5px;text-align:right;font-family:'JetBrains Mono'}

/* Send to TTS */
.send-panel{background:linear-gradient(135deg,rgba(108,99,255,.07),rgba(108,99,255,.02));
  border:1px solid rgba(108,99,255,.2);border-radius:12px;
  padding:18px 22px;margin-top:18px;display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
.send-txt h3{font-size:.92rem;font-weight:700;margin-bottom:3px}
.send-txt p{font-size:.76rem;color:var(--mu)}
.send-btn{padding:10px 22px;border:none;border-radius:8px;
  background:linear-gradient(135deg,var(--ac),#5250e0);
  color:#fff;font-family:inherit;font-size:.84rem;font-weight:700;cursor:pointer;transition:all .18s}
.send-btn:hover{transform:translateY(-1px);box-shadow:0 6px 20px rgba(108,99,255,.5)}

/* History */
.hist{background:var(--s1);border:1px solid var(--bd);border-radius:12px;padding:18px;margin-top:16px}
.hist-title{font-size:.78rem;font-weight:700;color:var(--mu);margin-bottom:12px;text-transform:uppercase;letter-spacing:.8px}
.hi{padding:10px 12px;background:var(--s2);border-radius:7px;margin-bottom:7px;cursor:pointer;transition:background .16s}
.hi:hover{background:rgba(108,99,255,.08)}
.hi-time{font-size:.65rem;color:var(--mu);font-family:'JetBrains Mono';margin-bottom:3px}
.hi-text{font-size:.8rem;color:var(--tx);line-height:1.5}
.no-hist{font-size:.8rem;color:var(--mu);font-style:italic}

.unsup{text-align:center;padding:44px 20px;max-width:480px;margin:0 auto}
.unsup h2{font-size:1.3rem;font-weight:700;margin-bottom:10px;color:var(--ac2)}
.unsup p{color:var(--mu);line-height:1.7;margin-bottom:12px}

footer{border-top:1px solid var(--bd);padding:18px 40px;display:flex;align-items:center;
  justify-content:space-between;color:var(--mu);font-size:.75rem;position:relative;z-index:1;flex-wrap:wrap;gap:7px}
footer a{color:var(--mu);text-decoration:none;margin-left:12px}
footer a:hover{color:var(--ac)}

.toast{position:fixed;bottom:24px;right:24px;z-index:999;padding:10px 18px;border-radius:8px;
  font-size:.8rem;font-weight:600;background:var(--s2);border:1px solid var(--ac3);color:var(--ac3);
  transform:translateY(70px);opacity:0;transition:all .25s;pointer-events:none;max-width:270px}
.toast.on{transform:translateY(0);opacity:1}
.toast.err{border-color:var(--ac2);color:var(--ac2)}

@media(max-width:660px){nav{padding:0 14px}.hero{padding:40px 14px 28px}
  .main{padding:20px 12px 56px}.cfg-row{grid-template-columns:1fr}.send-panel{flex-direction:column}footer{padding:14px}}
</style>
</head>
<body>
<nav>
  <div class="logo">VoiceForge</div>
  <a href="/" class="btn btn-purple">🎙️ Text to Speech</a>
</nav>

<section class="hero">
  <div class="eyebrow">🎤 Speech Recognition</div>
  <h1>Speech to <span class="grad-g">Text</span></h1>
  <p class="hero-sub">Speak into your microphone. Text appears instantly. Send to TTS with one click.</p>
  <div class="compat-note">✅ Works in Chrome, Edge &amp; Safari — grant mic permission when prompted</div>
</section>

<main class="main" id="main"></main>

<footer>
  <div>© 2024 VoiceForge — Speech Recognition</div>
  <div><a href="/">Text to Speech</a></div>
</footer>
<div class="toast" id="toast"></div>

<script>
const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
const main = document.getElementById('main');

const LANGS = [
  ['en-US','🇺🇸 English (US)'],['en-GB','🇬🇧 English (UK)'],
  ['hi-IN','🇮🇳 Hindi'],['es-ES','🇪🇸 Spanish (Spain)'],['es-MX','🇲🇽 Spanish (Mexico)'],
  ['fr-FR','🇫🇷 French'],['de-DE','🇩🇪 German'],['it-IT','🇮🇹 Italian'],
  ['pt-BR','🇧🇷 Portuguese (Brazil)'],['pt-PT','🇵🇹 Portuguese (Portugal)'],
  ['ru-RU','🇷🇺 Russian'],['ja-JP','🇯🇵 Japanese'],['ko-KR','🇰🇷 Korean'],
  ['zh-CN','🇨🇳 Chinese (Simplified)'],['zh-TW','🇹🇼 Chinese (Traditional)'],
  ['ar-SA','🇸🇦 Arabic'],['nl-NL','🇳🇱 Dutch'],['pl-PL','🇵🇱 Polish'],
  ['tr-TR','🇹🇷 Turkish'],['sv-SE','🇸🇪 Swedish'],['da-DK','🇩🇰 Danish'],
  ['fi-FI','🇫🇮 Finnish'],['id-ID','🇮🇩 Indonesian'],['vi-VN','🇻🇳 Vietnamese'],
  ['uk-UA','🇺🇦 Ukrainian'],['cs-CZ','🇨🇿 Czech'],['ro-RO','🇷🇴 Romanian'],
  ['hu-HU','🇭🇺 Hungarian'],['el-GR','🇬🇷 Greek'],['th-TH','🇹🇭 Thai'],
  ['he-IL','🇮🇱 Hebrew'],
];

if(!SR){
  main.innerHTML=`<div class="unsup">
    <h2>⚠️ Browser Not Supported</h2>
    <p>Your browser doesn't support Web Speech API.<br>
    Please use <strong>Google Chrome</strong>, <strong>Microsoft Edge</strong>, or <strong>Safari</strong>.</p>
    <p><a href="/" style="color:var(--ac)">← Back to Text to Speech</a></p>
  </div>`;
}else{
  main.innerHTML=`
  <div class="cfg-row">
    <div class="fg">
      <label>Recognition Language</label>
      <select class="fc" id="lang">${LANGS.map(l=>`<option value="${l[0]}">${l[1]}</option>`).join('')}</select>
    </div>
    <div class="tog"><label>Continuous</label><input type="checkbox" id="cont" checked/></div>
    <div class="tog"><label>Punctuation</label><input type="checkbox" id="punct" checked/></div>
  </div>

  <div class="mic-section">
    <div class="mic-outer" id="micwrap" onclick="toggleMic()">
      <div class="mic-ring" id="ring"></div>
      <button class="mic-btn" id="micbtn">🎤</button>
    </div>
    <div class="mic-status" id="micstatus">Click mic to start recording</div>
  </div>

  <div class="interim" id="interim">Your live speech will preview here…</div>

  <div class="tp">
    <div class="tp-hdr">
      <div class="tp-title">📝 Transcript</div>
      <div class="tp-acts">
        <button class="act" onclick="copyT()">📋 Copy</button>
        <button class="act danger" onclick="clearT()">🗑 Clear</button>
      </div>
    </div>
    <textarea class="transcript" id="ta" placeholder="Your speech will appear here…&#10;&#10;Click the microphone button above and start speaking."></textarea>
    <div class="wc" id="wc">0 words · 0 characters</div>
  </div>

  <div class="send-panel">
    <div class="send-txt">
      <h3>🎙️ Send to Text-to-Speech</h3>
      <p>Click to open the TTS page with your transcript pre-filled — hear it spoken in any voice or language</p>
    </div>
    <button class="send-btn" onclick="sendTTS()">Send to TTS →</button>
  </div>

  <div class="hist" id="hist">
    <div class="hist-title">🕐 Session History</div>
    <div id="hist-list"><div class="no-hist">No recordings yet — start speaking!</div></div>
  </div>`;

  let recog=null, isOn=false, final_='', history=[];

  function build(){
    recog=new SR();
    recog.lang=document.getElementById('lang').value;
    recog.continuous=document.getElementById('cont').checked;
    recog.interimResults=true;
    recog.maxAlternatives=1;

    recog.onstart=()=>{
      isOn=true;
      document.getElementById('micwrap').classList.add('listening');
      document.getElementById('micbtn').classList.add('listening');
      document.getElementById('micbtn').textContent='⏹';
      document.getElementById('micstatus').textContent='Listening…';
      document.getElementById('micstatus').className='mic-status live';
      document.getElementById('interim').classList.add('live');
      document.getElementById('interim').textContent='Speak now…';
    };

    recog.onresult=(e)=>{
      let interim='';
      for(let i=e.resultIndex;i<e.results.length;i++){
        const t=e.results[i][0].transcript;
        if(e.results[i].isFinal) final_+=t+' ';
        else interim=t;
      }
      document.getElementById('interim').textContent=interim||'…';
      document.getElementById('ta').value=final_.trim();
      updWC();
    };

    recog.onerror=(e)=>{
      let m=e.error;
      if(m==='not-allowed')m='Mic access denied. Click the lock icon in your browser address bar.';
      else if(m==='no-speech')m='No speech detected. Try speaking louder.';
      else if(m==='network')m='Network error during recognition.';
      toast(m,true); stopMic();
    };

    recog.onend=()=>{
      if(isOn&&document.getElementById('cont').checked){try{recog.start();return;}catch(_){}}
      stopMic(true);
    };
  }

  function toggleMic(){isOn?stopMic(true):startMic();}

  function startMic(){
    final_=document.getElementById('ta').value+(document.getElementById('ta').value?' ':'');
    build();
    try{recog.start();}catch(e){toast('Cannot start mic: '+e.message,true);}
  }

  function stopMic(save=false){
    isOn=false;
    try{recog&&recog.stop();}catch(_){}
    document.getElementById('micwrap').classList.remove('listening');
    document.getElementById('micbtn').classList.remove('listening');
    document.getElementById('micbtn').textContent='🎤';
    document.getElementById('micstatus').textContent='Click mic to start again';
    document.getElementById('micstatus').className='mic-status done';
    document.getElementById('interim').classList.remove('live');
    document.getElementById('interim').textContent='Click mic to start recording…';
    const txt=document.getElementById('ta').value.trim();
    if(save&&txt){history.unshift({txt,time:new Date().toLocaleTimeString()});renderHist();}
  }

  function renderHist(){
    const el=document.getElementById('hist-list');
    if(!history.length){el.innerHTML='<div class="no-hist">No recordings yet.</div>';return;}
    el.innerHTML=history.slice(0,6).map((h,i)=>`
      <div class="hi" onclick="loadHist(${i})">
        <div class="hi-time">${h.time}</div>
        <div class="hi-text">${h.txt.substring(0,100)}${h.txt.length>100?'…':''}</div>
      </div>`).join('');
  }

  function loadHist(i){document.getElementById('ta').value=history[i].txt;final_=history[i].txt+' ';updWC();toast('Loaded from history');}
  function updWC(){const t=document.getElementById('ta').value;const w=t.trim()?t.trim().split(/\s+/).length:0;document.getElementById('wc').textContent=`${w} word${w!==1?'s':''} · ${t.length} characters`;}
  function copyT(){const t=document.getElementById('ta').value;if(!t){toast('Nothing to copy',true);return;}navigator.clipboard.writeText(t).then(()=>toast('Copied!')).catch(()=>{document.getElementById('ta').select();document.execCommand('copy');toast('Copied!');});}
  function clearT(){final_='';document.getElementById('ta').value='';updWC();toast('Cleared');}
  function sendTTS(){const t=document.getElementById('ta').value.trim();if(!t){toast('Transcript is empty',true);return;}window.location.href='/?tts='+encodeURIComponent(t);}
  document.getElementById('ta').addEventListener('input',updWC);
}

let _tt;
function toast(msg,err=false){const t=document.getElementById('toast');t.textContent=msg;t.className='toast'+(err?' err':'')+' on';clearTimeout(_tt);_tt=setTimeout(()=>t.className='toast',3800);}
</script>
</body>
</html>"""


# ─────────────────────────────────────────────────────────────────────────────
#  API DOCS PAGE
# ─────────────────────────────────────────────────────────────────────────────
DOCS_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>VoiceForge — API Documentation</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet"/>
<style>
:root{
  --bg:#06060f;--s1:#0d0d1a;--s2:#131326;--s3:#1a1a32;
  --bd:#22223a;--bd2:#2e2e50;
  --ac:#6c63ff;--ac2:#ff6b47;--ac3:#00d68f;--ac4:#ffd166;--ac5:#60b8ff;
  --tx:#eeeef8;--mu:#7070a0;--mu2:#4a4a70;
  --red:#ff4a6a;
}
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
html{scroll-behavior:smooth}
body{font-family:'Inter',sans-serif;background:var(--bg);color:var(--tx);min-height:100vh;overflow-x:hidden;display:flex;flex-direction:column}
body::before{content:'';position:fixed;inset:0;pointer-events:none;z-index:0;
  background:radial-gradient(circle 900px at 5% 10%,rgba(108,99,255,.07) 0%,transparent 60%),
             radial-gradient(circle 600px at 95% 90%,rgba(0,214,143,.05) 0%,transparent 60%)}

/* NAV */
nav{position:sticky;top:0;z-index:100;align-items:center;justify-content:space-between;
    padding:0 44px;height:60px;background:rgba(6,6,15,.94);backdrop-filter:blur(20px);
    border-bottom:1px solid var(--bd);flex-shrink:0}
.logo{font-size:1.2rem;font-weight:800;letter-spacing:-.5px;
      background:linear-gradient(135deg,#a78bfa,#6c63ff,#4fd1c5);
      -webkit-background-clip:text;-webkit-text-fill-color:transparent;text-decoration:none}
.nav-links{display:flex;gap:8px}
.nb{display:inline-flex;align-items:center;gap:6px;padding:7px 16px;border-radius:8px;
    font-family:inherit;font-size:.8rem;font-weight:600;cursor:pointer;transition:all .18s;
    border:1px solid transparent;text-decoration:none}
.nb-ghost{background:transparent;border-color:var(--bd);color:var(--mu)}
.nb-ghost:hover{border-color:var(--ac);color:var(--ac)}
.nb-green{background:var(--ac3);color:#022}
.nb-green:hover{box-shadow:0 4px 14px rgba(0,214,143,.35);transform:translateY(-1px)}
.nb-purple{background:var(--ac);color:#fff}
.nb-purple:hover{box-shadow:0 4px 14px rgba(108,99,255,.4);transform:translateY(-1px)}

/* LAYOUT */
.page{display:flex;flex:1;position:relative;z-index:1;max-width:1280px;margin:0 auto;width:100%;padding:0 20px}

/* SIDEBAR */
.sidebar{width:240px;flex-shrink:0;padding:28px 0 40px;position:sticky;top:60px;height:calc(100vh - 60px);overflow-y:auto}
.sidebar::-webkit-scrollbar{width:4px}.sidebar::-webkit-scrollbar-track{background:transparent}
.sidebar::-webkit-scrollbar-thumb{background:var(--bd2);border-radius:4px}
.sb-section{margin-bottom:24px}
.sb-head{font-size:.65rem;font-weight:700;color:var(--mu2);text-transform:uppercase;letter-spacing:1.5px;padding:0 12px;margin-bottom:8px}
.sb-link{display:block;padding:6px 12px;border-radius:7px;font-size:.8rem;color:var(--mu);text-decoration:none;transition:all .15s;border-left:2px solid transparent}
.sb-link:hover{color:var(--tx);background:var(--s1)}
.sb-link.active{color:var(--ac);background:rgba(108,99,255,.08);border-left-color:var(--ac)}

/* CONTENT */
.content{flex:1;padding:36px 0 36px 44px;min-width:0}
section{margin-bottom:56px;scroll-margin-top:80px}
.sec-eyebrow{font-size:.68rem;font-weight:700;color:var(--ac);text-transform:uppercase;letter-spacing:2px;margin-bottom:8px}
.sec-title{font-size:1.9rem;font-weight:800;letter-spacing:-1px;margin-bottom:12px;line-height:1.1}
.sec-sub{font-size:.97rem;color:var(--mu);line-height:1.75;max-width:680px;margin-bottom:24px}
.divider{height:1px;background:var(--bd);margin:40px 0}

/* HERO SECTION */
.hero-badges{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:20px}
.badge{padding:5px 13px;border-radius:100px;font-size:.75rem;font-weight:600;border:1px solid}
.badge-purple{background:rgba(108,99,255,.1);border-color:rgba(108,99,255,.3);color:#a78bfa}
.badge-green{background:rgba(0,214,143,.1);border-color:rgba(0,214,143,.3);color:var(--ac3)}
.badge-orange{background:rgba(255,107,71,.1);border-color:rgba(255,107,71,.3);color:var(--ac2)}
.badge-blue{background:rgba(96,184,255,.1);border-color:rgba(96,184,255,.3);color:var(--ac5)}

/* CARDS */
.card-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:14px;margin-bottom:8px}
.card{background:var(--s1);border:1px solid var(--bd);border-radius:14px;padding:20px;transition:border-color .18s}
.card:hover{border-color:var(--bd2)}
.card-icon{font-size:1.6rem;margin-bottom:10px}
.card-title{font-size:.92rem;font-weight:700;margin-bottom:5px}
.card-desc{font-size:.78rem;color:var(--mu);line-height:1.6}
.card-tag{display:inline-block;margin-top:9px;font-size:.67rem;font-weight:600;
  padding:2px 8px;border-radius:100px;background:rgba(108,99,255,.12);color:#a78bfa;border:1px solid rgba(108,99,255,.25)}

/* ENGINE TABLE */
.etable{width:100%;border-collapse:collapse;font-size:.83rem;margin-bottom:8px}
.etable th{padding:10px 14px;text-align:left;font-size:.7rem;font-weight:700;text-transform:uppercase;
  letter-spacing:.8px;color:var(--mu);border-bottom:1px solid var(--bd);background:var(--s1)}
.etable td{padding:11px 14px;border-bottom:1px solid rgba(34,34,58,.6);vertical-align:top;line-height:1.5}
.etable tr:last-child td{border-bottom:none}
.etable tr:hover td{background:rgba(108,99,255,.03)}
.stars{color:var(--ac4);letter-spacing:1px}
.status-pill{padding:2px 8px;border-radius:100px;font-size:.67rem;font-weight:700}
.sp-best{background:rgba(0,214,143,.15);color:var(--ac3)}
.sp-good{background:rgba(96,184,255,.15);color:var(--ac5)}
.sp-ok{background:rgba(255,209,102,.12);color:var(--ac4)}
.sp-fb{background:rgba(112,112,160,.15);color:var(--mu)}
em.free{color:var(--ac3);font-style:normal;font-weight:600}
em.req{color:var(--mu);font-style:normal;font-size:.74rem}

/* ENDPOINT BLOCKS */
.ep{border:1px solid var(--bd);border-radius:12px;overflow:hidden;margin-bottom:16px}
.ep-head{display:flex;align-items:center;gap:10px;padding:13px 18px;background:var(--s1);flex-wrap:wrap}
.mth{padding:3px 10px;border-radius:6px;font-family:'JetBrains Mono';font-size:.7rem;font-weight:700}
.GET{background:rgba(0,214,143,.15);color:var(--ac3)}
.POST{background:rgba(108,99,255,.15);color:#a78bfa}
.ep-path{font-family:'JetBrains Mono';font-size:.85rem;color:var(--tx)}
.ep-desc{font-size:.77rem;color:var(--mu)}
.auth-tag{margin-left:auto;padding:2px 8px;border-radius:100px;font-size:.67rem;font-weight:600;
  background:rgba(255,107,71,.12);color:var(--ac2);border:1px solid rgba(255,107,71,.25)}
.ep-body{padding:16px 18px;display:flex;flex-direction:column;gap:12px}
.ep-note{font-size:.78rem;color:var(--mu);line-height:1.6}
code{font-family:'JetBrains Mono';font-size:.82em;color:var(--ac5);background:rgba(96,184,255,.07);
     padding:1px 5px;border-radius:4px}

/* CODE BLOCKS */
.cb{background:#080816;border:1px solid var(--bd);border-radius:9px;overflow:hidden;margin-top:4px}
.cb-head{display:flex;align-items:center;justify-content:space-between;padding:8px 14px;
  background:var(--s1);border-bottom:1px solid var(--bd)}
.cb-lang{font-size:.67rem;font-weight:700;color:var(--mu);text-transform:uppercase;letter-spacing:1px;font-family:'JetBrains Mono'}
.cb-copy{padding:3px 9px;border-radius:5px;border:1px solid var(--bd);background:transparent;
  color:var(--mu);font-size:.67rem;cursor:pointer;font-family:'JetBrains Mono';transition:all .15s}
.cb-copy:hover{border-color:var(--ac);color:var(--ac)}
pre{padding:16px 18px;margin:0;font-family:'JetBrains Mono';font-size:.77rem;
    line-height:1.7;color:#a8d4f5;overflow-x:auto;white-space:pre}

/* PARAMS TABLE */
.ptbl{width:100%;border-collapse:collapse;font-size:.79rem;margin-top:4px}
.ptbl th{padding:7px 10px;text-align:left;font-size:.67rem;font-weight:700;color:var(--mu);
  text-transform:uppercase;letter-spacing:.7px;border-bottom:1px solid var(--bd)}
.ptbl td{padding:8px 10px;border-bottom:1px solid rgba(34,34,58,.5);vertical-align:top}
.ptbl td:first-child{font-family:'JetBrains Mono';color:#a78bfa;font-size:.77rem}
.ptbl td:nth-child(2){color:var(--ac4);font-family:'JetBrains Mono';font-size:.74rem}
.ptbl td:last-child{color:var(--mu);line-height:1.55}
.ptbl tr:last-child td{border-bottom:none}

/* RESPONSE BLOCK */
.resp-block{background:#080816;border:1px solid rgba(0,214,143,.2);border-radius:9px;padding:14px 18px;margin-top:4px}
.resp-label{font-size:.67rem;font-weight:700;color:var(--ac3);text-transform:uppercase;letter-spacing:1px;margin-bottom:8px}

/* STEP LIST */
.steps{display:flex;flex-direction:column;gap:14px}
.step{display:flex;gap:14px;align-items:flex-start}
.step-num{width:30px;height:30px;border-radius:50%;background:var(--ac);color:#fff;
  display:flex;align-items:center;justify-content:center;font-size:.8rem;font-weight:800;flex-shrink:0;margin-top:2px}
.step-body h4{font-size:.88rem;font-weight:700;margin-bottom:3px}
.step-body p{font-size:.8rem;color:var(--mu);line-height:1.6}

/* VOICE TABLE */
.vtable{width:100%;border-collapse:collapse;font-size:.8rem}
.vtable th{padding:8px 12px;text-align:left;font-size:.67rem;font-weight:700;color:var(--mu);
  text-transform:uppercase;letter-spacing:.7px;border-bottom:1px solid var(--bd);background:var(--s1)}
.vtable td{padding:9px 12px;border-bottom:1px solid rgba(34,34,58,.5);vertical-align:top}
.vtable td:first-child{font-family:'JetBrains Mono';font-size:.76rem;color:#a78bfa}
.vtable tr:last-child td{border-bottom:none}
.flag{font-size:1rem;margin-right:4px}

/* TOAST */
.toast{position:fixed;bottom:22px;right:22px;z-index:999;padding:9px 16px;border-radius:8px;
  font-size:.8rem;font-weight:600;background:var(--s2);border:1px solid var(--ac3);color:var(--ac3);
  transform:translateY(60px);opacity:0;transition:all .25s;pointer-events:none}
.toast.on{transform:translateY(0);opacity:1}

/* FOOTER */
footer{border-top:1px solid var(--bd);padding:18px 44px;display:flex;align-items:center;
  justify-content:space-between;color:var(--mu);font-size:.75rem;position:relative;z-index:1;flex-wrap:wrap;gap:7px;flex-shrink:0}
footer a{color:var(--mu);text-decoration:none;margin-left:12px}
footer a:hover{color:var(--ac)}

@media(max-width:860px){
  .sidebar{display:none}
  .content{padding:28px 0}
  nav{padding:0 16px}
  footer{padding:14px 16px}
}
@media(max-width:500px){.card-grid{grid-template-columns:1fr}}
</style>
</head>
<body>

<nav>
  <a href="/" class="logo">VoiceForge</a>
  <div class="nav-links">
    <a href="/" class="nb nb-ghost">🎙️ TTS Studio</a>
    <a href="/stt" class="nb nb-ghost">🎤 STT</a>
    <a href="/stt" class="nb nb-green">Try Live Demo →</a>
  </div>
</nav>

<div class="page">
  <!-- SIDEBAR -->
  <nav class="sidebar" id="sidebar">
    <div class="sb-section">
      <div class="sb-head">Overview</div>
      <a class="sb-link" href="#overview">What is VoiceForge</a>
      <a class="sb-link" href="#why-free">Why It's Free</a>
      <a class="sb-link" href="#quickstart">Quick Start</a>
    </div>
    <div class="sb-section">
      <div class="sb-head">Platform</div>
      <a class="sb-link" href="#engines">TTS Engines</a>
      <a class="sb-link" href="#voices">Voice Library</a>
      <a class="sb-link" href="#pages">Pages & Features</a>
    </div>
    <div class="sb-section">
      <div class="sb-head">API Reference</div>
      <a class="sb-link" href="#api-overview">Overview</a>
      <a class="sb-link" href="#api-status">GET /api/status</a>
      <a class="sb-link" href="#api-languages">GET /api/languages</a>
      <a class="sb-link" href="#api-voices">GET /api/voices</a>
      <a class="sb-link" href="#api-demo">POST /synthesize/demo</a>
      <a class="sb-link" href="#api-full">POST /synthesize</a>
      <a class="sb-link" href="#api-keygen">POST /keys/generate</a>
      <a class="sb-link" href="#api-usage">GET /keys/:key/usage</a>
    </div>
    <div class="sb-section">
      <div class="sb-head">Code Examples</div>
      <a class="sb-link" href="#ex-python">Python</a>
      <a class="sb-link" href="#ex-js">JavaScript</a>
      <a class="sb-link" href="#ex-curl">cURL</a>
    </div>
    <div class="sb-section">
      <div class="sb-head">Technology</div>
      <a class="sb-link" href="#tech-stack">Tech Stack</a>
      <a class="sb-link" href="#architecture">Architecture</a>
      <a class="sb-link" href="#interview">Interview Notes</a>
    </div>
  </nav>

  <!-- MAIN CONTENT -->
  <main class="content">

    <!-- ── OVERVIEW ── -->
    <section id="overview">
      <div class="sec-eyebrow">Introduction</div>
      <div class="sec-title">What is VoiceForge?</div>
      <div class="sec-sub">VoiceForge is a free, open-source Text-to-Speech and Speech-to-Text platform built with Python and Flask. It provides a unified API to access multiple TTS engines — from Microsoft's neural voices to Google TTS — all through a single interface with no vendor lock-in.</div>

      <div class="hero-badges">
        <span class="badge badge-green">✅ 100% Free</span>
        <span class="badge badge-purple">🎙️ 400+ Voices</span>
        <span class="badge badge-blue">🌍 70+ Languages</span>
        <span class="badge badge-orange">⚡ Real-time TTS</span>
      </div>

      <div class="card-grid">
        <div class="card">
          <div class="card-icon">🎙️</div>
          <div class="card-title">Text to Speech</div>
          <div class="card-desc">Convert any text into natural, clear speech using Microsoft Azure Neural voices or Google TTS. Supports speed, pitch, and voice selection.</div>
          <span class="card-tag">Page: /</span>
        </div>
        <div class="card">
          <div class="card-icon">🎤</div>
          <div class="card-title">Speech to Text</div>
          <div class="card-desc">Speak into your microphone and get a text transcript instantly using the browser's built-in Web Speech API. Supports 30+ languages.</div>
          <span class="card-tag">Page: /stt</span>
        </div>
        <div class="card">
          <div class="card-icon">🔌</div>
          <div class="card-title">REST API</div>
          <div class="card-desc">Full programmatic access to synthesis. Generate an API key and integrate VoiceForge into your own app, script, or service.</div>
          <span class="card-tag">Base: /api</span>
        </div>
        <div class="card">
          <div class="card-icon">🔄</div>
          <div class="card-title">Multi-Engine</div>
          <div class="card-desc">Auto-detects which TTS engine is installed and uses the best one available. Falls back gracefully so it always works.</div>
          <span class="card-tag">5 Engines</span>
        </div>
      </div>
    </section>

    <div class="divider"></div>

    <!-- ── WHY FREE ── -->
    <section id="why-free">
      <div class="sec-eyebrow">Pricing</div>
      <div class="sec-title">Why is VoiceForge Free?</div>
      <div class="sec-sub">VoiceForge is free because it uses free underlying services and libraries. Here is exactly why each engine costs nothing:</div>

      <table class="etable">
        <thead>
          <tr><th>Engine</th><th>Provider</th><th>Why Free</th><th>Limit</th><th>Quality</th></tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>edge-tts</strong></td>
            <td>Microsoft</td>
            <td><em class="free">Uses the same API as Microsoft Edge browser's built-in Read Aloud feature. Microsoft provides this publicly at no charge because it drives browser engagement.</em></td>
            <td>No official limit (fair use)</td>
            <td><span class="stars">★★★★★</span></td>
          </tr>
          <tr>
            <td><strong>gTTS</strong></td>
            <td>Google</td>
            <td><em class="free">Uses Google's unofficial TTS endpoint — the same one used by Google Translate's audio playback. No API key needed.</em></td>
            <td>No official limit</td>
            <td><span class="stars">★★★★</span></td>
          </tr>
          <tr>
            <td><strong>pyttsx3</strong></td>
            <td>OS Built-in</td>
            <td><em class="free">Uses voices already installed in Windows (Microsoft Anna, David, Zira), macOS (Alex, Samantha), or Linux. No internet needed.</em></td>
            <td>Unlimited, offline</td>
            <td><span class="stars">★★★</span></td>
          </tr>
          <tr>
            <td><strong>CMU Flite</strong></td>
            <td>Carnegie Mellon</td>
            <td><em class="free">Open-source BSD-licensed speech synthesizer from Carnegie Mellon University. Completely free, runs offline.</em></td>
            <td>Unlimited, offline</td>
            <td><span class="stars">★★★</span></td>
          </tr>
          <tr>
            <td><strong>Web Speech API (STT)</strong></td>
            <td>Browser</td>
            <td><em class="free">Built into Chrome, Edge, and Safari. Your browser handles the recognition using Google or Microsoft backend — at no cost to you.</em></td>
            <td>Free in browser</td>
            <td><span class="stars">★★★★</span></td>
          </tr>
        </tbody>
      </table>
    </section>

    <div class="divider"></div>

    <!-- ── QUICKSTART ── -->
    <section id="quickstart">
      <div class="sec-eyebrow">Setup</div>
      <div class="sec-title">Quick Start</div>
      <div class="sec-sub">Get VoiceForge running in under 2 minutes on Windows, Mac, or Linux.</div>

      <div class="steps">
        <div class="step">
          <div class="step-num">1</div>
          <div class="step-body">
            <h4>Install Python dependencies</h4>
            <p>Run this single command in your project folder:</p>
          </div>
        </div>
      </div>
      <div class="cb" style="margin:10px 0 18px 44px">
        <div class="cb-head"><span class="cb-lang">bash</span><button class="cb-copy" onclick="cp(this)">Copy</button></div>
        <pre>pip install flask numpy scipy edge-tts</pre>
      </div>

      <div class="steps">
        <div class="step">
          <div class="step-num">2</div>
          <div class="step-body">
            <h4>Start the server</h4>
            <p>Run the Flask app:</p>
          </div>
        </div>
      </div>
      <div class="cb" style="margin:10px 0 18px 44px">
        <div class="cb-head"><span class="cb-lang">bash</span><button class="cb-copy" onclick="cp(this)">Copy</button></div>
        <pre>python app.py</pre>
      </div>

      <div class="steps">
        <div class="step">
          <div class="step-num">3</div>
          <div class="step-body">
            <h4>Open in browser</h4>
            <p>Navigate to the platform:</p>
          </div>
        </div>
      </div>
      <div class="cb" style="margin:10px 0 18px 44px">
        <div class="cb-head"><span class="cb-lang">url</span><button class="cb-copy" onclick="cp(this)">Copy</button></div>
        <pre>http://127.0.0.1:8000          ← Text to Speech studio
http://127.0.0.1:8000/stt      ← Speech to Text page
http://127.0.0.1:8000/docs     ← This documentation page</pre>
      </div>

      <div class="steps">
        <div class="step">
          <div class="step-num">4</div>
          <div class="step-body">
            <h4>Try the demo API (no key needed)</h4>
            <p>Make a POST request to synthesize up to 300 characters:</p>
          </div>
        </div>
      </div>
      <div class="cb" style="margin:10px 0 0 44px">
        <div class="cb-head"><span class="cb-lang">bash — cURL</span><button class="cb-copy" onclick="cp(this)">Copy</button></div>
        <pre>curl -X POST http://127.0.0.1:8000/api/synthesize/demo ^
  -H "Content-Type: application/json" ^
  -d "{\"text\":\"Hello, this is VoiceForge!\",\"language\":\"en\"}" ^
  --output speech.wav</pre>
      </div>
    </section>

    <div class="divider"></div>

    <!-- ── ENGINES ── -->
    <section id="engines">
      <div class="sec-eyebrow">TTS Engines</div>
      <div class="sec-title">Which Model is Used & Why</div>
      <div class="sec-sub">VoiceForge auto-detects installed engines and picks the best one. The priority order is designed to give you the highest quality voice available on your system.</div>

      <table class="etable">
        <thead>
          <tr><th>#</th><th>Engine</th><th>Technology</th><th>Install</th><th>Offline?</th><th>Languages</th><th>Status</th></tr>
        </thead>
        <tbody>
          <tr>
            <td style="color:var(--ac4);font-weight:700">1</td>
            <td><strong>edge-tts</strong><br><em class="req">Microsoft Neural</em></td>
            <td>Deep learning neural TTS. Uses transformer models trained on thousands of hours of human speech. Same AI as Azure Cognitive Services.</td>
            <td><code>pip install edge-tts</code></td>
            <td>❌ Needs internet</td>
            <td>70+</td>
            <td><span class="status-pill sp-best">★★★★★ Best</span></td>
          </tr>
          <tr>
            <td style="color:var(--ac4);font-weight:700">2</td>
            <td><strong>gTTS</strong><br><em class="req">Google TTS</em></td>
            <td>Google's WaveNet-based TTS, accessed via the same endpoint Google Translate uses. Natural prosody and pronunciation.</td>
            <td><code>pip install gTTS</code></td>
            <td>❌ Needs internet</td>
            <td>30+</td>
            <td><span class="status-pill sp-good">★★★★ Great</span></td>
          </tr>
          <tr>
            <td style="color:var(--ac4);font-weight:700">3</td>
            <td><strong>pyttsx3</strong><br><em class="req">System SAPI</em></td>
            <td>Wrapper around the OS speech engine. On Windows uses Microsoft SAPI5 voices (Anna, David, Zira). Works completely offline.</td>
            <td><code>pip install pyttsx3</code></td>
            <td>✅ Offline</td>
            <td>System voices</td>
            <td><span class="status-pill sp-ok">★★★ Good</span></td>
          </tr>
          <tr>
            <td style="color:var(--ac4);font-weight:700">4</td>
            <td><strong>CMU Flite</strong><br><em class="req">Linux only</em></td>
            <td>Open-source formant synthesizer from Carnegie Mellon University. Compact, fast, offline. 5 voices (SLT, RMS, AWB, KAL16, KAL).</td>
            <td>Auto-detected on Linux</td>
            <td>✅ Offline</td>
            <td>English</td>
            <td><span class="status-pill sp-ok">★★★ Good</span></td>
          </tr>
          <tr>
            <td style="color:var(--ac4);font-weight:700">5</td>
            <td><strong>Formant Synth</strong><br><em class="req">Built-in fallback</em></td>
            <td>Pure Python/NumPy formant synthesizer. Always works with zero extra installs. Produces robotic but intelligible speech.</td>
            <td>Built-in — no install</td>
            <td>✅ Offline</td>
            <td>English</td>
            <td><span class="status-pill sp-fb">★★ Fallback</span></td>
          </tr>
        </tbody>
      </table>
    </section>

    <div class="divider"></div>

    <!-- ── VOICES ── -->
    <section id="voices">
      <div class="sec-eyebrow">Voice Library</div>
      <div class="sec-title">Available Voices (edge-tts)</div>
      <div class="sec-sub">When edge-tts is installed, VoiceForge gives you access to 400+ Microsoft Azure Neural voices. Below are the curated best voices per language available on this platform.</div>

      <table class="vtable">
        <thead><tr><th>Language</th><th>Voice ID</th><th>Description</th></tr></thead>
        <tbody>
          <tr><td><span class="flag">🇺🇸</span>English (US)</td><td>en-US-AriaNeural</td><td>Warm, expressive female — best for general use</td></tr>
          <tr><td></td><td>en-US-GuyNeural</td><td>Professional American male</td></tr>
          <tr><td></td><td>en-US-JennyNeural</td><td>Friendly female, great for assistants</td></tr>
          <tr><td><span class="flag">🇬🇧</span>English (UK)</td><td>en-GB-SoniaNeural</td><td>Clear British female</td></tr>
          <tr><td></td><td>en-GB-RyanNeural</td><td>Smooth British male</td></tr>
          <tr><td><span class="flag">🇮🇳</span>Hindi</td><td>hi-IN-SwaraNeural</td><td>Natural Hindi female</td></tr>
          <tr><td></td><td>hi-IN-MadhurNeural</td><td>Clear Hindi male</td></tr>
          <tr><td><span class="flag">🇪🇸</span>Spanish</td><td>es-ES-ElviraNeural</td><td>Spain Spanish female</td></tr>
          <tr><td></td><td>es-MX-DaliaNeural</td><td>Mexico Spanish female</td></tr>
          <tr><td><span class="flag">🇫🇷</span>French</td><td>fr-FR-DeniseNeural</td><td>France French female</td></tr>
          <tr><td><span class="flag">🇩🇪</span>German</td><td>de-DE-KatjaNeural</td><td>Germany German female</td></tr>
          <tr><td><span class="flag">🇯🇵</span>Japanese</td><td>ja-JP-NanamiNeural</td><td>Japan female — natural prosody</td></tr>
          <tr><td><span class="flag">🇰🇷</span>Korean</td><td>ko-KR-SunHiNeural</td><td>Korea female</td></tr>
          <tr><td><span class="flag">🇨🇳</span>Chinese</td><td>zh-CN-XiaoxiaoNeural</td><td>Warm, expressive Mandarin female</td></tr>
          <tr><td><span class="flag">🇸🇦</span>Arabic</td><td>ar-SA-ZariyahNeural</td><td>Saudi Arabic female</td></tr>
          <tr><td><span class="flag">🇷🇺</span>Russian</td><td>ru-RU-SvetlanaNeural</td><td>Russia female</td></tr>
          <tr><td colspan="3" style="color:var(--mu);font-size:.75rem;font-style:italic;padding-top:10px">… and 25+ more languages including Portuguese, Dutch, Polish, Turkish, Swedish, Thai, Hebrew, Greek, Vietnamese, Indonesian, Ukrainian, Czech, Romanian, Hungarian, Danish, Finnish</td></tr>
        </tbody>
      </table>
    </section>

    <div class="divider"></div>

    <!-- ── PAGES ── -->
    <section id="pages">
      <div class="sec-eyebrow">Platform Pages</div>
      <div class="sec-title">Pages & Features</div>
      <div class="sec-sub">VoiceForge has three main pages. Each page is a fully inlined single-file HTML page served by Flask — no separate frontend build needed.</div>

      <div class="card-grid">
        <div class="card">
          <div class="card-icon">🎙️</div>
          <div class="card-title">Text to Speech — <code>/</code></div>
          <div class="card-desc">Main studio with language selector grid (27 languages with flags), voice dropdown, speed slider (0.5×–2.0×), pitch slider, API key input, and audio player with download button. Detects active engine and shows it in a status bar.</div>
        </div>
        <div class="card">
          <div class="card-icon">🎤</div>
          <div class="card-title">Speech to Text — <code>/stt</code></div>
          <div class="card-desc">Microphone recording page using the browser Web Speech API. Shows live interim results as you speak, saves session history, and has a "Send to TTS →" button that redirects to the TTS page with your transcript pre-filled.</div>
        </div>
        <div class="card">
          <div class="card-icon">📄</div>
          <div class="card-title">API Docs — <code>/docs</code></div>
          <div class="card-desc">This page. Full documentation of all endpoints, engine comparison, voice library, code examples in Python / JS / cURL, and tech stack overview.</div>
        </div>
      </div>
    </section>

    <div class="divider"></div>

    <!-- ── API OVERVIEW ── -->
    <section id="api-overview">
      <div class="sec-eyebrow">API Reference</div>
      <div class="sec-title">API Overview</div>
      <div class="sec-sub">All API endpoints are served under <code>http://127.0.0.1:8000</code>. Responses are JSON for metadata endpoints and <code>audio/wav</code> for synthesis endpoints.</div>

      <div class="card-grid">
        <div class="card">
          <div class="card-title">Base URL</div>
          <div class="card-desc"><code style="font-size:.85rem">http://127.0.0.1:8000</code></div>
        </div>
        <div class="card">
          <div class="card-title">Authentication</div>
          <div class="card-desc">Demo endpoint: <strong>no auth needed</strong>.<br>Full endpoint: pass header <code>X-Api-Key: vf_...</code></div>
        </div>
        <div class="card">
          <div class="card-title">Response Format</div>
          <div class="card-desc">Metadata: <code>application/json</code><br>Audio: <code>audio/wav</code> (22 050 Hz, 16-bit PCM)</div>
        </div>
        <div class="card">
          <div class="card-title">CORS</div>
          <div class="card-desc">All origins allowed. <code>Access-Control-Allow-Origin: *</code></div>
        </div>
      </div>
    </section>

    <!-- ── ENDPOINT: STATUS ── -->
    <section id="api-status">
      <div class="ep">
        <div class="ep-head"><span class="mth GET">GET</span><span class="ep-path">/api/status</span><span class="ep-desc">Returns active engine, installed engines, and supported languages</span></div>
        <div class="ep-body">
          <div class="cb"><div class="cb-head"><span class="cb-lang">bash</span><button class="cb-copy" onclick="cp(this)">Copy</button></div>
<pre>curl http://127.0.0.1:8000/api/status</pre></div>
          <div class="resp-block"><div class="resp-label">Response</div>
<pre style="padding:0;background:transparent;color:#9ecff5;font-size:.75rem">{
  "active_engine": "edge-tts",
  "engines": { "edge_tts": true, "gtts": false, "pyttsx3": false, "flite": false, "formant": true },
  "quality": "neural-★★★★★",
  "languages_supported": ["en", "hi", "es", "fr", "de", ...],
  "voices": { "en": ["en-US-AriaNeural", "en-US-GuyNeural", ...], ... }
}</pre></div>
        </div>
      </div>
    </section>

    <!-- ── ENDPOINT: LANGUAGES ── -->
    <section id="api-languages">
      <div class="ep">
        <div class="ep-head"><span class="mth GET">GET</span><span class="ep-path">/api/languages</span><span class="ep-desc">List all supported languages with voice counts</span></div>
        <div class="ep-body">
          <div class="cb"><div class="cb-head"><span class="cb-lang">bash</span><button class="cb-copy" onclick="cp(this)">Copy</button></div>
<pre>curl http://127.0.0.1:8000/api/languages</pre></div>
          <div class="resp-block"><div class="resp-label">Response</div>
<pre style="padding:0;background:transparent;color:#9ecff5;font-size:.75rem">{
  "total": 27,
  "languages": [
    { "code": "en", "name": "English", "voice_count": 7 },
    { "code": "hi", "name": "Hindi",   "voice_count": 2 },
    ...
  ]
}</pre></div>
        </div>
      </div>
    </section>

    <!-- ── ENDPOINT: VOICES ── -->
    <section id="api-voices">
      <div class="ep">
        <div class="ep-head"><span class="mth GET">GET</span><span class="ep-path">/api/voices?lang={code}</span><span class="ep-desc">List available voices for a specific language</span></div>
        <div class="ep-body">
          <p class="ep-note">Query parameter: <code>lang</code> — ISO language code, e.g. <code>en</code>, <code>hi</code>, <code>fr</code></p>
          <div class="cb"><div class="cb-head"><span class="cb-lang">bash</span><button class="cb-copy" onclick="cp(this)">Copy</button></div>
<pre>curl "http://127.0.0.1:8000/api/voices?lang=hi"</pre></div>
          <div class="resp-block"><div class="resp-label">Response</div>
<pre style="padding:0;background:transparent;color:#9ecff5;font-size:.75rem">{
  "engine": "edge-tts",
  "voices": [
    { "id": "hi-IN-SwaraNeural",  "name": "Swara (Hindi Female) — natural" },
    { "id": "hi-IN-MadhurNeural", "name": "Madhur (Hindi Male) — clear"    }
  ]
}</pre></div>
        </div>
      </div>
    </section>

    <!-- ── ENDPOINT: DEMO SYNTH ── -->
    <section id="api-demo">
      <div class="ep">
        <div class="ep-head"><span class="mth POST">POST</span><span class="ep-path">/api/synthesize/demo</span><span class="ep-desc">Synthesize speech — no auth, max 300 characters</span></div>
        <div class="ep-body">
          <p class="ep-note">No API key needed. Returns <code>audio/wav</code> binary. Perfect for testing and demos.</p>
          <table class="ptbl">
            <tr><th>Field</th><th>Type</th><th>Description</th></tr>
            <tr><td>text</td><td>string</td><td>Text to synthesize (max 300 chars in demo mode)</td></tr>
            <tr><td>language</td><td>string</td><td>ISO code: <code>en</code>, <code>hi</code>, <code>es</code>, <code>fr</code>, <code>de</code>, … (default: <code>en</code>)</td></tr>
            <tr><td>voice</td><td>string?</td><td>Voice ID e.g. <code>en-US-AriaNeural</code>. If omitted, uses best voice for language.</td></tr>
            <tr><td>speed</td><td>float</td><td>0.5 = slow, 1.0 = normal, 2.0 = fast (default: 1.0)</td></tr>
            <tr><td>pitch</td><td>float</td><td>0.5 = low, 1.0 = normal, 2.0 = high (default: 1.0)</td></tr>
          </table>
          <div class="cb"><div class="cb-head"><span class="cb-lang">bash — Windows</span><button class="cb-copy" onclick="cp(this)">Copy</button></div>
<pre>curl -X POST http://127.0.0.1:8000/api/synthesize/demo ^
  -H "Content-Type: application/json" ^
  -d "{\"text\":\"Hello, this is VoiceForge!\",\"language\":\"en\",\"speed\":1.0}" ^
  --output speech.wav</pre></div>
          <div class="cb"><div class="cb-head"><span class="cb-lang">bash — Linux/Mac</span><button class="cb-copy" onclick="cp(this)">Copy</button></div>
<pre>curl -X POST http://127.0.0.1:8000/api/synthesize/demo \
  -H "Content-Type: application/json" \
  -d '{"text":"नमस्ते, यह VoiceForge है!","language":"hi"}' \
  --output hindi_speech.wav</pre></div>
        </div>
      </div>
    </section>

    <!-- ── ENDPOINT: FULL SYNTH ── -->
    <section id="api-full">
      <div class="ep">
        <div class="ep-head"><span class="mth POST">POST</span><span class="ep-path">/api/synthesize</span><span class="ep-desc">Full synthesis — max 5000 characters</span><span class="auth-tag">🔐 API Key Required</span></div>
        <div class="ep-body">
          <p class="ep-note">Requires <code>X-Api-Key</code> header. Generate a key at <code>/api/keys/generate</code> or via the UI. Same parameters as the demo endpoint.</p>
          <div class="cb"><div class="cb-head"><span class="cb-lang">bash — Windows</span><button class="cb-copy" onclick="cp(this)">Copy</button></div>
<pre>curl -X POST http://127.0.0.1:8000/api/synthesize ^
  -H "Content-Type: application/json" ^
  -H "X-Api-Key: vf_your_key_here" ^
  -d "{\"text\":\"Your long text up to 5000 characters...\",\"language\":\"en\",\"voice\":\"en-GB-SoniaNeural\",\"speed\":1.1,\"pitch\":1.0}" ^
  --output output.wav</pre></div>
        </div>
      </div>
    </section>

    <!-- ── ENDPOINT: KEY GENERATE ── -->
    <section id="api-keygen">
      <div class="ep">
        <div class="ep-head"><span class="mth POST">POST</span><span class="ep-path">/api/keys/generate</span><span class="ep-desc">Generate a free API key</span></div>
        <div class="ep-body">
          <table class="ptbl">
            <tr><th>Field</th><th>Type</th><th>Description</th></tr>
            <tr><td>name</td><td>string</td><td>Your name or application name (required)</td></tr>
            <tr><td>email</td><td>string?</td><td>Your email address (optional)</td></tr>
          </table>
          <div class="cb"><div class="cb-head"><span class="cb-lang">bash</span><button class="cb-copy" onclick="cp(this)">Copy</button></div>
<pre>curl -X POST http://127.0.0.1:8000/api/keys/generate \
  -H "Content-Type: application/json" \
  -d '{"name":"MyApp","email":"you@example.com"}'</pre></div>
          <div class="resp-block"><div class="resp-label">Response</div>
<pre style="padding:0;background:transparent;color:#9ecff5;font-size:.75rem">{
  "api_key": "vf_a3f8c2d1e4b7...",
  "name": "MyApp",
  "limit": 10000,
  "usage": 0
}</pre></div>
        </div>
      </div>
    </section>

    <!-- ── ENDPOINT: KEY USAGE ── -->
    <section id="api-usage">
      <div class="ep">
        <div class="ep-head"><span class="mth GET">GET</span><span class="ep-path">/api/keys/{api_key}/usage</span><span class="ep-desc">Check API key usage</span></div>
        <div class="ep-body">
          <div class="cb"><div class="cb-head"><span class="cb-lang">bash</span><button class="cb-copy" onclick="cp(this)">Copy</button></div>
<pre>curl http://127.0.0.1:8000/api/keys/vf_your_key_here/usage</pre></div>
          <div class="resp-block"><div class="resp-label">Response</div>
<pre style="padding:0;background:transparent;color:#9ecff5;font-size:.75rem">{
  "api_key": "vf_...",
  "usage": 42,
  "limit": 10000,
  "model": "default"
}</pre></div>
        </div>
      </div>
    </section>

    <div class="divider"></div>

    <!-- ── PYTHON EXAMPLES ── -->
    <section id="ex-python">
      <div class="sec-eyebrow">Code Examples</div>
      <div class="sec-title">Python</div>

      <div class="cb" style="margin-bottom:16px">
        <div class="cb-head"><span class="cb-lang">python — demo (no key)</span><button class="cb-copy" onclick="cp(this)">Copy</button></div>
<pre>import requests

r = requests.post("http://127.0.0.1:8000/api/synthesize/demo", json={
    "text": "Hello! Welcome to VoiceForge.",
    "language": "en",
    "voice": "en-US-AriaNeural",
    "speed": 1.0,
    "pitch": 1.0
})

if r.ok:
    with open("output.wav", "wb") as f:
        f.write(r.content)
    print("Saved output.wav")
else:
    print("Error:", r.json())</pre></div>

      <div class="cb" style="margin-bottom:16px">
        <div class="cb-head"><span class="cb-lang">python — Hindi with API key</span><button class="cb-copy" onclick="cp(this)">Copy</button></div>
<pre>import requests

API_KEY = "vf_your_key_here"

r = requests.post("http://127.0.0.1:8000/api/synthesize",
    headers={"X-Api-Key": API_KEY},
    json={
        "text": "नमस्ते! VoiceForge में आपका स्वागत है।",
        "language": "hi",
        "voice": "hi-IN-SwaraNeural",
        "speed": 0.95
    }
)
open("hindi.wav", "wb").write(r.content)
print("Done!")</pre></div>

      <div class="cb">
        <div class="cb-head"><span class="cb-lang">python — batch convert multiple texts</span><button class="cb-copy" onclick="cp(this)">Copy</button></div>
<pre>import requests, os

texts = [
    ("en", "Hello world"),
    ("hi", "नमस्ते दुनिया"),
    ("es", "Hola mundo"),
    ("fr", "Bonjour le monde"),
    ("de", "Hallo Welt"),
]

for i, (lang, text) in enumerate(texts):
    r = requests.post("http://127.0.0.1:8000/api/synthesize/demo",
        json={"text": text, "language": lang})
    if r.ok:
        fname = f"output_{lang}_{i}.wav"
        open(fname, "wb").write(r.content)
        print(f"✅ Saved {fname}")
    else:
        print(f"❌ Failed {lang}: {r.json()}")</pre></div>
    </section>

    <!-- ── JS EXAMPLES ── -->
    <section id="ex-js">
      <div class="sec-title" style="font-size:1.4rem;margin-top:28px">JavaScript</div>
      <div class="cb" style="margin-bottom:16px">
        <div class="cb-head"><span class="cb-lang">javascript — fetch + play audio</span><button class="cb-copy" onclick="cp(this)">Copy</button></div>
<pre>async function speak(text, language = "en") {
  const res = await fetch("http://127.0.0.1:8000/api/synthesize/demo", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, language, speed: 1.0, pitch: 1.0 })
  });

  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.error);
  }

  const blob = await res.blob();
  const url  = URL.createObjectURL(blob);
  const audio = new Audio(url);
  audio.play();
}

// Usage
speak("Hello from VoiceForge!", "en");
speak("नमस्ते!", "hi");</pre></div>

      <div class="cb">
        <div class="cb-head"><span class="cb-lang">javascript — download WAV file</span><button class="cb-copy" onclick="cp(this)">Copy</button></div>
<pre>async function downloadSpeech(text, language, filename = "speech.wav") {
  const res = await fetch("http://127.0.0.1:8000/api/synthesize/demo", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, language })
  });
  const blob = await res.blob();
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
}

downloadSpeech("Good morning!", "en", "morning.wav");</pre></div>
    </section>

    <!-- ── CURL EXAMPLES ── -->
    <section id="ex-curl">
      <div class="sec-title" style="font-size:1.4rem;margin-top:28px">cURL (Windows)</div>
      <div class="cb" style="margin-bottom:12px">
        <div class="cb-head"><span class="cb-lang">English — female voice</span><button class="cb-copy" onclick="cp(this)">Copy</button></div>
<pre>curl -X POST http://127.0.0.1:8000/api/synthesize/demo ^
  -H "Content-Type: application/json" ^
  -d "{\"text\":\"Welcome to VoiceForge!\",\"language\":\"en\",\"voice\":\"en-US-AriaNeural\"}" ^
  --output english.wav</pre></div>
      <div class="cb" style="margin-bottom:12px">
        <div class="cb-head"><span class="cb-lang">Hindi</span><button class="cb-copy" onclick="cp(this)">Copy</button></div>
<pre>curl -X POST http://127.0.0.1:8000/api/synthesize/demo ^
  -H "Content-Type: application/json" ^
  -d "{\"text\":\"नमस्ते, यह VoiceForge है!\",\"language\":\"hi\",\"voice\":\"hi-IN-SwaraNeural\"}" ^
  --output hindi.wav</pre></div>
      <div class="cb">
        <div class="cb-head"><span class="cb-lang">Check status</span><button class="cb-copy" onclick="cp(this)">Copy</button></div>
<pre>curl http://127.0.0.1:8000/api/status
curl http://127.0.0.1:8000/api/languages
curl "http://127.0.0.1:8000/api/voices?lang=es"</pre></div>
    </section>

    <div class="divider"></div>

    <!-- ── TECH STACK ── -->
    <section id="tech-stack">
      <div class="sec-eyebrow">Technology</div>
      <div class="sec-title">Tech Stack</div>
      <div class="sec-sub">Every component was chosen to be free, open-source, cross-platform, and require minimal setup.</div>

      <div class="card-grid">
        <div class="card">
          <div class="card-icon">🐍</div>
          <div class="card-title">Python 3.8+</div>
          <div class="card-desc">Core language. Handles routing, synthesis, audio processing, and the API layer. Chosen for its rich TTS ecosystem and ease of setup.</div>
        </div>
        <div class="card">
          <div class="card-icon">🌶️</div>
          <div class="card-title">Flask 3.x</div>
          <div class="card-desc">Lightweight WSGI web framework. Serves both HTML pages and the REST API. Chosen over Django for its simplicity and minimal overhead.</div>
        </div>
        <div class="card">
          <div class="card-icon">🔢</div>
          <div class="card-title">NumPy + SciPy</div>
          <div class="card-desc">Audio signal processing: resampling, filtering, normalisation. Used for the formant synthesizer and post-processing Flite/pyttsx3 output.</div>
        </div>
        <div class="card">
          <div class="card-icon">🗣️</div>
          <div class="card-title">edge-tts</div>
          <div class="card-desc">Python library wrapping Microsoft Edge's TTS WebSocket API. Provides neural-quality voices for free. Async by default — wrapped in asyncio for Flask compatibility.</div>
        </div>
        <div class="card">
          <div class="card-icon">🌐</div>
          <div class="card-title">Web Speech API</div>
          <div class="card-desc">Browser-native STT — no server-side component needed. Used in the /stt page. Supported in Chrome, Edge, and Safari.</div>
        </div>
        <div class="card">
          <div class="card-icon">🎨</div>
          <div class="card-title">Pure HTML/CSS/JS</div>
          <div class="card-desc">All pages are inlined in app.py — zero build tools, no React, no webpack. Loaded once from Flask. Designed with CSS custom properties, smooth animations, and responsive layout.</div>
        </div>
      </div>
    </section>

    <!-- ── ARCHITECTURE ── -->
    <section id="architecture">
      <div class="sec-title" style="font-size:1.4rem;margin-top:28px">Architecture</div>
      <div class="sec-sub">VoiceForge is a single-file Python application. Everything — routing, HTML, TTS engines, API — lives in <code>app.py</code>.</div>

      <div class="cb">
        <div class="cb-head"><span class="cb-lang">architecture diagram</span></div>
<pre style="color:#a8d4f5">Browser
  │
  ├── GET  /          → TTS Studio page (HTML inlined in app.py)
  ├── GET  /stt       → Speech-to-Text page (HTML inlined)
  ├── GET  /docs      → This documentation page (HTML inlined)
  │
  ├── POST /api/synthesize/demo   ──┐
  ├── POST /api/synthesize        ──┤──→ synthesize()
  │                                │        ├── edge-tts  (if installed) ── Microsoft servers
  ├── GET  /api/status            ─┤        ├── gTTS      (if installed) ── Google servers
  ├── GET  /api/languages         ─┤        ├── pyttsx3   (if installed) ── OS SAPI
  ├── GET  /api/voices?lang=xx   ──┘        ├── Flite     (Linux auto)   ── local .so libs
  │                                         └── Formant   (always)       ── NumPy/SciPy
  ├── POST /api/keys/generate    ──→ in-memory dict (restart clears keys)
  └── GET  /api/keys/:key/usage  ──→ in-memory dict</pre></div>
    </section>

    <div class="divider"></div>

    <!-- ── INTERVIEW NOTES ── -->
    <section id="interview">
      <div class="sec-eyebrow">Project Overview</div>
      <div class="sec-title">Interview Speech — Project Overview</div>
      <div class="sec-sub">A concise explanation of what this project is, what was built, and why each decision was made. Suitable for a technical interview or presentation.</div>

      <div style="background:var(--s1);border:1px solid var(--bd);border-radius:14px;padding:28px;line-height:1.9;font-size:.88rem">
        <p style="margin-bottom:14px"><strong style="color:var(--ac3)">What I built:</strong><br>
        VoiceForge is a full-stack Text-to-Speech and Speech-to-Text web platform. It provides a clean web UI and a REST API that allows any developer to convert text to natural-sounding speech in 70+ languages and 400+ voices — completely free of charge.</p>

        <p style="margin-bottom:14px"><strong style="color:var(--ac3)">How it works:</strong><br>
        The backend is a single Python file using Flask. When a user submits text, the server dispatches it to the best available TTS engine. I built an engine priority system: if Microsoft's edge-tts library is installed, that is used first because it gives neural-quality voices. If not, it falls back to Google TTS, then Windows SAPI, then CMU Flite on Linux, and finally a built-in formant synthesizer written entirely in NumPy as a last resort.</p>

        <p style="margin-bottom:14px"><strong style="color:var(--ac3)">Why edge-tts is the best free option:</strong><br>
        Microsoft's edge-tts Python library uses the same WebSocket API that the Edge browser uses for its Read Aloud feature. Microsoft exposes this publicly because it serves their browser product. The voices are genuine Azure Neural voices — the exact same technology that Azure charges $4 per million characters for — but accessible for free via this route. The quality is indistinguishable from paid Azure TTS.</p>

        <p style="margin-bottom:14px"><strong style="color:var(--ac3)">Why multiple engines:</strong><br>
        Different users run on different operating systems and have different constraints. Someone on Linux offline needs Flite. Someone who just wants to test can use the formant fallback. Someone on Windows who has installed edge-tts gets the best possible quality. The auto-detection means users never have to configure anything — it just works.</p>

        <p style="margin-bottom:14px"><strong style="color:var(--ac3)">Speech to Text:</strong><br>
        The STT page uses the browser's built-in Web Speech API — a standard W3C API supported in Chrome, Edge, and Safari. No audio is sent to my server at all; the browser itself handles recognition using Google or Microsoft's backend. This means the STT feature is also free, zero-infrastructure, and handles 30+ languages automatically. The page includes a "Send to TTS" button so users can transcribe speech and then immediately hear it read back in a different voice or language.</p>

        <p style="margin-bottom:14px"><strong style="color:var(--ac3)">API design:</strong><br>
        I designed a REST API with two tiers: a free demo endpoint (up to 300 characters, no auth) and a full endpoint (up to 5000 characters, requires an API key). The API key system uses SHA-256 hashing of a UUID and is stored in memory. In a production environment, this would be persisted to a database. All endpoints return standard HTTP status codes and JSON error messages.</p>

        <p style="margin-bottom:14px"><strong style="color:var(--ac3)">Frontend:</strong><br>
        All three HTML pages are inlined directly in app.py — no separate HTML files, no build step, no npm, no React. The pages use modern CSS custom properties, glass-morphism styling, responsive grid layouts, and smooth transitions. The STT page uses the browser's built-in SpeechRecognition API with live interim results, session history, and a redirect flow to the TTS page.</p>

        <p style="margin-bottom:0"><strong style="color:var(--ac3)">Tech summary:</strong><br>
        Python 3 · Flask · NumPy · SciPy · edge-tts · Web Speech API · HTML5 Audio · CSS Custom Properties · Vanilla JavaScript. No database (in-memory). No frontend build tool. No paid API. One command to install, one command to run.</p>
      </div>
    </section>

  </main>
</div>

<footer>
  <div>© 2024 VoiceForge — Free Neural TTS Platform</div>
  <div><a href="/">TTS Studio</a><a href="/stt">STT Page</a></div>
</footer>

<div class="toast" id="toast"></div>

<script>
// ── Sidebar active link tracking ──────────────────────────────────────────
const sections = document.querySelectorAll('section[id]');
const links    = document.querySelectorAll('.sb-link');

const io = new IntersectionObserver(entries => {
  entries.forEach(e => {
    if(e.isIntersecting){
      links.forEach(l => l.classList.remove('active'));
      const a = document.querySelector(`.sb-link[href="#${e.target.id}"]`);
      if(a) a.classList.add('active');
    }
  });
}, {rootMargin: '-20% 0px -70% 0px'});

sections.forEach(s => io.observe(s));

// ── Copy buttons ──────────────────────────────────────────────────────────
function cp(btn){
  const pre = btn.closest('.cb').querySelector('pre');
  navigator.clipboard.writeText(pre.textContent.trim())
    .then(() => {
      btn.textContent = 'Copied!';
      btn.style.color = 'var(--ac3)';
      setTimeout(() => { btn.textContent = 'Copy'; btn.style.color = ''; }, 1800);
    })
    .catch(() => {
      const r = document.createRange(); r.selectNode(pre);
      window.getSelection().removeAllRanges();
      window.getSelection().addRange(r);
      document.execCommand('copy');
      window.getSelection().removeAllRanges();
      btn.textContent = 'Copied!';
      setTimeout(() => btn.textContent = 'Copy', 1800);
    });
}

let _tt;
function toast(msg,err=false){
  const t=document.getElementById('toast');
  t.textContent=msg; t.className='toast'+(err?' err':'')+' on';
  clearTimeout(_tt); _tt=setTimeout(()=>t.className='toast',3200);
}
</script>
</body>
</html>"""


# ─────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "═"*50)
    print("  VoiceForge TTS Platform")
    print("═"*50)
    print(f"  TTS:  http://127.0.0.1:8000")
    print(f"  STT:  http://127.0.0.1:8000/stt")
    print(f"  Docs: http://127.0.0.1:8000/docs")
    print(f"  Engine: {ACTIVE_ENGINE.upper()}")
    print("═"*50)
    if not HAS_EDGE_TTS:
        print("\n  ⚡ For BEST quality neural voices:")
        print("     pip install edge-tts")
        print("     (then restart the server)\n")
    app.run(host="0.0.0.0", port=8000, debug=False)
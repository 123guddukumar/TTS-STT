"""
VoiceForge Formant TTS Engine
Pure Python/NumPy/SciPy — no external TTS libraries needed.
Produces real speech-like audio using formant synthesis.
"""

import numpy as np
from scipy import signal
from scipy.io import wavfile
import io, re

SR = 22050  # sample rate

# ─── Phoneme Database ──────────────────────────────────────────────────────
# Each entry: (f0_hz, [(formant_hz, bandwidth_hz), ...], duration_s, voiced, noise_mix)
# Formants: F1, F2, F3 — the resonances that define vowel quality

PHONEMES = {
    # ── Vowels ──
    'AA': (120, [(800,  80), (1200,100), (2500,120)], 0.13, True,  0.05),  # 'a' as in "father"
    'AE': (115, [(660,  75), (1720,110), (2410,120)], 0.12, True,  0.05),  # 'a' as in "cat"
    'AH': (115, [(700,  80), (1220,100), (2600,130)], 0.11, True,  0.05),  # 'u' as in "but"
    'AO': (110, [(570,  70), (840, 80),  (2410,120)], 0.12, True,  0.05),  # 'o' as in "bought"
    'EH': (115, [(530,  65), (1680,100), (2500,120)], 0.11, True,  0.05),  # 'e' as in "bed"
    'IH': (120, [(400,  55), (1920,95),  (2550,110)], 0.10, True,  0.05),  # 'i' as in "bit"
    'IY': (125, [(300,  50), (2200,90),  (3000,100)], 0.11, True,  0.04),  # 'ee' as in "beet"
    'OW': (110, [(500,  70), (900, 80),  (2500,120)], 0.13, True,  0.05),  # 'o' as in "boat"
    'UH': (110, [(400,  60), (950, 90),  (2400,120)], 0.11, True,  0.05),  # 'u' as in "book"
    'UW': (110, [(300,  60), (700, 80),  (2200,120)], 0.11, True,  0.04),  # 'oo' as in "boot"

    # ── Semivowels / Liquids ──
    'L':  (115, [(300,  80), (1100,100), (2700,120)], 0.09, True,  0.08),
    'R':  (110, [(400, 100), (1300,150), (1700,180)], 0.09, True,  0.10),
    'W':  (110, [(300,  80), (700, 90),  (2200,120)], 0.09, True,  0.05),
    'Y':  (120, [(300,  60), (2000,100), (3000,120)], 0.08, True,  0.05),

    # ── Nasals ──
    'M':  (115, [(300,  60), (900, 200), (2200,300)], 0.09, True,  0.10),
    'N':  (115, [(300,  60), (1000,200), (2500,300)], 0.08, True,  0.10),
    'NG': (110, [(300,  60), (2300,300), (3000,400)], 0.09, True,  0.10),

    # ── Voiced fricatives ──
    'V':  (110, [(300,  80), (1100,200), (2100,300)], 0.09, True,  0.50),
    'Z':  (110, [(300,  80), (4800,500), (6000,600)], 0.08, True,  0.60),
    'DH': (110, [(300,  80), (1800,300), (2600,400)], 0.07, True,  0.50),  # 'th' in "the"
    'ZH': (110, [(300,  80), (2400,400), (3200,500)], 0.08, True,  0.55),

    # ── Unvoiced fricatives ──
    'F':  (0,   [(1200,400), (3000,600), (5000,800)], 0.09, False, 1.00),
    'S':  (0,   [(4800,500), (5800,600), (7000,700)], 0.09, False, 1.00),
    'SH': (0,   [(2400,400), (3400,500), (4200,600)], 0.09, False, 1.00),
    'TH': (0,   [(1400,400), (2800,600), (5000,800)], 0.07, False, 1.00),  # 'th' in "think"
    'HH': (0,   [(800, 300), (1200,400), (2500,600)], 0.07, False, 0.90),

    # ── Voiced stops ──
    'B':  (90,  [(400, 300), (1000,500)             ], 0.06, True,  0.30),
    'D':  (100, [(400, 300), (1500,500), (2500,600)  ], 0.06, True,  0.30),
    'G':  (100, [(200, 300), (1800,500), (2500,600)  ], 0.06, True,  0.30),

    # ── Unvoiced stops ──
    'P':  (0,   [(800, 800), (1500,1000)             ], 0.05, False, 0.80),
    'T':  (0,   [(2000,800), (3000,900), (4000,1000) ], 0.05, False, 0.80),
    'K':  (0,   [(1500,800), (3000,1000)             ], 0.05, False, 0.80),

    # ── Affricates ──
    'CH': (0,   [(2400,400), (3400,600), (4500,700)  ], 0.09, False, 0.90),  # 'ch' in "chair"
    'JH': (100, [(300, 100), (2400,400), (3400,600)  ], 0.09, True,  0.70),  # 'j' in "judge"

    # ── Silence ──
    'SIL':(0,   [],                                   0.10, False, 0.00),
}

# ─── Letter-to-Phoneme Rules (English) ────────────────────────────────────
def text_to_phonemes(text):
    """Convert text to list of phoneme codes using rule-based G2P."""
    text = text.lower().strip()
    phonemes = []

    # Word-level rules via small lexicon for common words
    LEXICON = {
        'the': ['DH','AH'], 'a': ['AH'], 'an': ['AE','N'], 'and': ['AE','N','D'],
        'is': ['IH','Z'], 'it': ['IH','T'], 'in': ['IH','N'], 'of': ['AH','V'],
        'to': ['T','UW'], 'i': ['AY'], 'we': ['W','IY'], 'he': ['HH','IY'],
        'she': ['SH','IY'], 'you': ['Y','UW'], 'are': ['AA','R'], 'was': ['W','AH','Z'],
        'for': ['F','AO','R'], 'on': ['AO','N'], 'at': ['AE','T'], 'be': ['B','IY'],
        'this': ['DH','IH','S'], 'that': ['DH','AE','T'], 'with': ['W','IH','TH'],
        'have': ['HH','AE','V'], 'from': ['F','R','AH','M'], 'or': ['AO','R'],
        'by': ['B','AY'], 'not': ['N','AO','T'], 'but': ['B','AH','T'],
        'what': ['W','AH','T'], 'all': ['AO','L'], 'your': ['Y','AO','R'],
        'my': ['M','AY'], 'can': ['K','AE','N'], 'his': ['HH','IH','Z'],
        'her': ['HH','ER'], 'they': ['DH','EY'], 'their': ['DH','EH','R'],
        'hello': ['HH','EH','L','OW'], 'hi': ['HH','AY'],
        'name': ['N','EY','M'], 'voice': ['V','OY','S'],
        'forge': ['F','AO','R','JH'], 'speak': ['S','P','IY','K'],
        'clear': ['K','L','IH','R'], 'clearly': ['K','L','IH','R','L','IY'],
        'text': ['T','EH','K','S','T'], 'speech': ['S','P','IY','CH'],
        'welcome': ['W','EH','L','K','AH','M'],
        'please': ['P','L','IY','Z'], 'thank': ['TH','AE','NG','K'],
        'thanks': ['TH','AE','NG','K','S'], 'good': ['G','UH','D'],
        'great': ['G','R','EY','T'], 'yes': ['Y','EH','S'], 'no': ['N','OW'],
        'now': ['N','AW'], 'here': ['HH','IH','R'], 'there': ['DH','EH','R'],
        'where': ['W','EH','R'], 'when': ['W','EH','N'], 'how': ['HH','AW'],
        'who': ['HH','UW'], 'why': ['W','AY'],
        'time': ['T','AY','M'], 'day': ['D','EY'], 'year': ['Y','IH','R'],
        'new': ['N','UW'], 'first': ['F','ER','S','T'],
        'world': ['W','ER','L','D'], 'will': ['W','IH','L'],
        'up': ['AH','P'], 'out': ['AW','T'], 'about': ['AH','B','AW','T'],
        'know': ['N','OW'], 'get': ['G','EH','T'], 'like': ['L','AY','K'],
        'just': ['JH','AH','S','T'], 'come': ['K','AH','M'],
        'make': ['M','EY','K'], 'see': ['S','IY'], 'use': ['Y','UW','Z'],
        'two': ['T','UW'], 'more': ['M','AO','R'], 'long': ['L','AO','NG'],
        'look': ['L','UH','K'], 'well': ['W','EH','L'], 'also': ['AO','L','S','OW'],
        'back': ['B','AE','K'], 'after': ['AE','F','T','ER'],
        'over': ['OW','V','ER'], 'think': ['TH','IH','NG','K'],
        'go': ['G','OW'], 'say': ['S','EY'], 'give': ['G','IH','V'],
        'most': ['M','OW','S','T'], 'us': ['AH','S'], 'into': ['IH','N','T','UW'],
        'only': ['OW','N','L','IY'], 'some': ['S','AH','M'],
        'could': ['K','UH','D'], 'would': ['W','UH','D'],
        'should': ['SH','UH','D'], 'people': ['P','IY','P','AH','L'],
        'than': ['DH','AE','N'], 'then': ['DH','EH','N'],
        'so': ['S','OW'], 'do': ['D','UW'], 'if': ['IH','F'],
        'up': ['AH','P'], 'its': ['IH','T','S'],
        'system': ['S','IH','S','T','AH','M'],
        'open': ['OW','P','AH','N'], 'source': ['S','AO','R','S'],
        'model': ['M','AO','D','AH','L'], 'models': ['M','AO','D','AH','L','Z'],
        'language': ['L','AE','NG','G','W','AH','JH'],
        'audio': ['AO','D','IY','OW'],
        'platform': ['P','L','AE','T','F','AO','R','M'],
        'generate': ['JH','EH','N','ER','EY','T'],
        'convert': ['K','AH','N','V','ER','T'],
        'api': ['EY','P','IY','AY'],
    }

    # Split into words and punctuation
    words = re.findall(r"[a-z']+|[^a-z'\s]", text)

    for word in words:
        if not word.isalpha():
            phonemes.append('SIL')
            continue

        if word in LEXICON:
            phonemes.extend(LEXICON[word])
        else:
            phonemes.extend(word_to_phonemes(word))

        phonemes.append('SIL')  # short pause between words

    return phonemes


def word_to_phonemes(word):
    """Rule-based letter-to-phoneme for unknown words."""
    phonemes = []
    i = 0
    w = word.lower()
    n = len(w)

    while i < n:
        c = w[i]
        next_c = w[i+1] if i+1 < n else ''
        prev_c = w[i-1] if i > 0 else ''

        # Digraphs first
        two = w[i:i+2]
        three = w[i:i+3]

        if three == 'tch':
            phonemes.append('CH'); i += 3; continue
        if three == 'igh':
            phonemes.append('AY'); i += 3; continue
        if three == 'tion':
            phonemes.extend(['SH','AH','N']); i += 4; continue

        if two == 'sh':
            phonemes.append('SH'); i += 2; continue
        if two == 'ch':
            phonemes.append('CH'); i += 2; continue
        if two == 'th':
            # voiced 'th' before vowels usually, unvoiced otherwise
            phonemes.append('DH' if next_c in 'aeiou' else 'TH'); i += 2; continue
        if two == 'ng':
            phonemes.append('NG'); i += 2; continue
        if two == 'ph':
            phonemes.append('F'); i += 2; continue
        if two == 'wh':
            phonemes.append('W'); i += 2; continue
        if two == 'ck':
            phonemes.append('K'); i += 2; continue
        if two == 'kn':
            phonemes.append('N'); i += 2; continue
        if two == 'wr':
            phonemes.append('R'); i += 2; continue
        if two == 'oo':
            phonemes.append('UW'); i += 2; continue
        if two == 'ee':
            phonemes.append('IY'); i += 2; continue
        if two == 'ea':
            phonemes.append('IY' if next_c not in 'rd' else 'EH'); i += 2; continue
        if two == 'ai' or two == 'ay':
            phonemes.append('EY'); i += 2; continue
        if two == 'oa':
            phonemes.append('OW'); i += 2; continue
        if two == 'ou':
            phonemes.append('AW'); i += 2; continue
        if two == 'ow':
            phonemes.append('OW' if i == n-2 else 'AW'); i += 2; continue
        if two == 'oi' or two == 'oy':
            phonemes.append('OY'); i += 2; continue
        if two == 'au' or two == 'aw':
            phonemes.append('AO'); i += 2; continue
        if two == 'ie':
            phonemes.append('IY'); i += 2; continue
        if two == 'ue':
            phonemes.append('UW'); i += 2; continue
        if two == 'er' or two == 'ir' or two == 'ur' or two == 'or':
            phonemes.append('ER'); i += 2; continue
        if two == 'ar':
            phonemes.append('AA'); i += 2; continue  # simplified

        # Silent e rule
        if c == 'e' and i == n-1 and n > 2:
            i += 1; continue  # silent final e

        # Single vowels
        if c == 'a':
            if next_c in 'ei':
                phonemes.append('EY')
            elif next_c == 'l' and i+2 < n and w[i+2] in 'lk':
                phonemes.append('AO')
            else:
                phonemes.append('AE')
        elif c == 'e':
            phonemes.append('EH')
        elif c == 'i':
            phonemes.append('IH' if next_c else 'AY')
        elif c == 'o':
            phonemes.append('AH' if next_c in 'nu' else 'OW')
        elif c == 'u':
            phonemes.append('AH')
        elif c == 'y':
            if i == 0:
                phonemes.append('Y')
            elif next_c == '':
                phonemes.append('IY')
            else:
                phonemes.append('IH')

        # Consonants
        elif c == 'b': phonemes.append('B')
        elif c == 'c':
            if next_c in 'eiy':
                phonemes.append('S')
            else:
                phonemes.append('K')
        elif c == 'd': phonemes.append('D')
        elif c == 'f': phonemes.append('F')
        elif c == 'g':
            if next_c in 'eiy':
                phonemes.append('JH')
            else:
                phonemes.append('G')
        elif c == 'h': phonemes.append('HH')
        elif c == 'j': phonemes.append('JH')
        elif c == 'k': phonemes.append('K')
        elif c == 'l': phonemes.append('L')
        elif c == 'm': phonemes.append('M')
        elif c == 'n': phonemes.append('N')
        elif c == 'p': phonemes.append('P')
        elif c == 'q': phonemes.append('K')
        elif c == 'r': phonemes.append('R')
        elif c == 's':
            if prev_c in 'aeiou' and next_c in 'aeiou':
                phonemes.append('Z')
            else:
                phonemes.append('S')
        elif c == 't': phonemes.append('T')
        elif c == 'v': phonemes.append('V')
        elif c == 'w': phonemes.append('W')
        elif c == 'x': phonemes.extend(['K','S'])
        elif c == 'z': phonemes.append('Z')
        elif c == "'":
            pass  # skip apostrophe

        i += 1

    return phonemes if phonemes else ['AH']


# ─── Formant Synthesizer ──────────────────────────────────────────────────

def synth_phoneme(ph_code, speed=1.0):
    """Synthesize a single phoneme as a numpy array."""
    if ph_code not in PHONEMES:
        ph_code = 'SIL'
    f0, formants, base_dur, voiced, noise_mix = PHONEMES[ph_code]

    dur = base_dur / max(speed, 0.3)
    n = max(int(SR * dur), 64)
    t = np.linspace(0, dur, n, endpoint=False)

    if ph_code == 'SIL' or not formants:
        return np.zeros(n)

    # ── Source signal ──
    if voiced and f0 > 0:
        # Glottal pulse: blend sawtooth + sine for more natural quality
        src_saw = signal.sawtooth(2 * np.pi * f0 * t, width=0.0) * 0.6
        src_sin = np.sin(2 * np.pi * f0 * t) * 0.4
        src_voiced = src_saw + src_sin
    else:
        src_voiced = np.zeros(n)

    # Noise source (fricatives, aspiration)
    src_noise = np.random.randn(n) * 0.5

    # Mix voiced and noise
    src = (1 - noise_mix) * src_voiced + noise_mix * src_noise

    # ── Formant filtering ──
    out = src.copy()
    for (fc, bw) in formants:
        fc_norm = fc / (SR / 2)
        if 0.01 < fc_norm < 0.98:
            Q = max(fc / max(bw, 1), 0.5)
            try:
                b, a = signal.iirpeak(fc_norm, Q)
                filtered = signal.lfilter(b, a, out)
                out = out * 0.3 + filtered * 0.7
            except Exception:
                pass

    # ── Amplitude envelope ──
    fade_samples = min(int(SR * 0.015), n // 4)
    if fade_samples > 0:
        out[:fade_samples] *= np.linspace(0, 1, fade_samples)
        out[-fade_samples:] *= np.linspace(1, 0, fade_samples)

    # Normalize
    peak = np.max(np.abs(out))
    if peak > 1e-8:
        out = out / peak * 0.7

    return out.astype(np.float32)


def synthesize_text(text, speed=1.0, pitch=1.0):
    """
    Full TTS: text → WAV bytes.
    speed: 0.5 (slow) – 2.0 (fast)
    pitch: 0.5 (low) – 2.0 (high) — implemented via resampling
    """
    if not text or not text.strip():
        silence = np.zeros(SR // 4, dtype=np.float32)
        return _to_wav(silence)

    # Apply pitch by modifying f0 in PHONEMES temporarily
    pitch_scale = max(0.5, min(2.0, pitch))
    original_f0 = {}
    if pitch_scale != 1.0:
        for k, v in PHONEMES.items():
            original_f0[k] = v[0]
            PHONEMES[k] = (int(v[0] * pitch_scale), v[1], v[2], v[3], v[4])

    # Convert text to phonemes
    ph_list = text_to_phonemes(text)

    # Synthesize each phoneme
    chunks = []
    for ph in ph_list:
        chunk = synth_phoneme(ph, speed=speed)
        chunks.append(chunk)

    # Restore original f0
    if pitch_scale != 1.0:
        for k, v in PHONEMES.items():
            PHONEMES[k] = (original_f0[k], v[1], v[2], v[3], v[4])

    if not chunks:
        audio = np.zeros(SR // 4, dtype=np.float32)
    else:
        audio = np.concatenate(chunks)

    # Global normalization
    peak = np.max(np.abs(audio))
    if peak > 1e-8:
        audio = audio / peak * 0.85

    # Gentle high-pass to remove DC offset
    b, a = signal.butter(1, 60 / (SR / 2), btype='high')
    audio = signal.lfilter(b, a, audio)

    # Light low-pass to smooth harshness
    b2, a2 = signal.butter(4, 7500 / (SR / 2), btype='low')
    audio = signal.lfilter(b2, a2, audio)

    # Final clip
    audio = np.clip(audio, -1.0, 1.0)

    return _to_wav(audio)


def _to_wav(audio_float32):
    """Convert float32 numpy array to WAV bytes."""
    pcm = (audio_float32 * 32767).astype(np.int16)
    buf = io.BytesIO()
    wavfile.write(buf, SR, pcm)
    buf.seek(0)
    return buf


# ─── Quick test ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    import sys
    text = sys.argv[1] if len(sys.argv) > 1 else "Hello, this is VoiceForge speaking clearly."
    print(f"Synthesizing: {text!r}")
    wav_buf = synthesize_text(text)
    with open('/tmp/voiceforge_test.wav', 'wb') as f:
        f.write(wav_buf.read())
    print("Written to /tmp/voiceforge_test.wav")
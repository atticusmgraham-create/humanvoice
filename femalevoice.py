import asyncio
import os
import re
import subprocess
import edge_tts
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, filtfilt

HOME = os.path.expanduser("~")
WORK_DIR = os.path.join(HOME, "piper")

AVA_MP3 = os.path.join(WORK_DIR, "ava_playful.mp3")
AVA_WAV = os.path.join(WORK_DIR, "ava_24k.wav")
STEREO_WAV = os.path.join(WORK_DIR, "human_playful_stereo.wav")
FINAL_WAV = os.path.join(WORK_DIR, "human_playful_asmr.wav")

AVA_VOICE = "en-US-AvaNeural"

def split_into_phrases(text):
    parts = re.split(r'\s*\.\.\.\s*', text.strip())
    return [p.strip() for p in parts if p.strip()]

def zero_phase_bandpass(data, lowcut, highcut, fs, order=2):
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype='band')
    return filtfilt(b, a, data)

def zero_phase_lowpass(data, cutoff, fs, order=2):
    nyq = 0.5 * fs
    b, a = butter(order, cutoff / nyq, btype='low')
    return filtfilt(b, a, data)

def make_voice_toned_breath(fs, duration=0.45, level=0.055, is_exhale=False):
    # Generates warm, low-mid vocal-tract air (240 - 1,350 Hz) — zero high-frequency fizz!
    n = int(fs * duration)
    t = np.linspace(0, 1, n, dtype=np.float32)
    rng = np.random.default_rng(18 if not is_exhale else 36)
    air = rng.standard_normal(n).astype(np.float32)

    # Shape strictly into warm throat/mouth resonance (no hiss above 1.35 kHz)
    low, high = (210, 1150) if is_exhale else (250, 1350)
    warm_air = zero_phase_bandpass(air, low, high, fs, order=3)
    warm_air = zero_phase_lowpass(warm_air, 1400, fs, order=2)
    warm_air = warm_air / (np.max(np.abs(warm_air)) + 1e-6)

    if is_exhale:
        env = np.clip((1.0 - t) ** 1.7 * np.sin(np.pi * np.clip(t * 1.35, 0, 1)), 0.0, 1.0)
    else:
        env = np.clip(np.sin(np.pi * t), 0.0, 1.0) ** 1.9
    return warm_air * env * level

def apply_clean_fade(audio, fs, fade_ms=25):
    fade_len = min(len(audio) // 2, int(fs * (fade_ms / 1000.0)))
    if fade_len > 0:
        fade_in = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        fade_out = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
        audio[:fade_len] *= fade_in
        audio[-fade_len:] *= fade_out
    return audio

async def _fetch_ava_mp3(text, rate="-10%", pitch="+10Hz"):
    communicate = edge_tts.Communicate(text, AVA_VOICE, rate=rate, pitch=pitch)
    await communicate.save(AVA_MP3)

def synthesize_clean_phrase(text, is_bookend=False, is_lingering=False):
    if is_bookend and not text.endswith("?"):
        ava_text = text.rstrip(".") + "?"
    elif not text.endswith((".", "!", "?", ",")):
        ava_text = text + "."
    else:
        ava_text = text

    ava_rate = "-22%" if is_lingering else "-10%"
    ava_pitch = "+16Hz" if is_bookend else "+10Hz"

    asyncio.run(_fetch_ava_mp3(ava_text, rate=ava_rate, pitch=ava_pitch))
    subprocess.run(["sox", AVA_MP3, "-r", "24000", "-c", "1", AVA_WAV], check=True)
    fs, ava_raw = wavfile.read(AVA_WAV)
    ava = ava_raw.astype(np.float32) / 32768.0
    ava = ava / (np.max(np.abs(ava)) + 1e-6)
    return fs, apply_clean_fade(ava, fs, fade_ms=25)

def create_warm_breath_mix(phrases, output_wav, lean_side="right"):
    segments = []
    fs = 24000

    for idx, phrase in enumerate(phrases):
        is_first = (idx == 0)
        is_last = (idx == len(phrases) - 1)
        is_bookend = is_first or is_last
        is_lingering = is_last and (len(phrase.split()) <= 2)

        fs, phrase_audio = synthesize_clean_phrase(
            phrase,
            is_bookend=is_bookend,
            is_lingering=is_lingering
        )

        if is_first:
            # Soft, warm vocal-tract inhale before speaking
            segments.append(make_voice_toned_breath(fs, duration=0.45, level=0.055))
            segments.append(np.zeros(int(fs * 0.12), dtype=np.float32))
        else:
            prev_phrase = phrases[idx - 1].lower()
            pause_sec = 0.45 if "relax" in prev_phrase else 0.18
            segments.append(np.zeros(int(fs * pause_sec), dtype=np.float32))
            segments.append(make_voice_toned_breath(fs, duration=0.36, level=0.04))
            segments.append(np.zeros(int(fs * 0.12), dtype=np.float32))

        segments.append(phrase_audio)

        if is_last:
            # Gentle warm vocal-tract exhale fade-out after "okay?"
            segments.append(make_voice_toned_breath(fs, duration=0.65, level=0.05, is_exhale=True))

    audio = np.concatenate(segments)
    audio = audio / (np.max(np.abs(audio)) + 1e-6)

    # Wideband gate keeps soft breaths and final "x" in "relax" intact while silencing floor
    speech_energy = zero_phase_bandpass(audio, 180, 7500, fs, order=2)
    envelope = zero_phase_lowpass(np.abs(speech_energy), 14, fs, order=2)
    envelope = np.clip(envelope / (np.max(envelope) + 1e-6), 0.0, 1.0)

    gate = np.clip((envelope - 0.002) / 0.018, 0.0, 1.0)
    gate = np.clip(zero_phase_lowpass(gate, 12, fs, order=1), 0.0, 1.0)

    # Layer warm vocal-range breath air (260 - 1,400 Hz) from the voice itself (zero high-end fizz!)
    voice_range_breath = zero_phase_bandpass(audio, 260, 1400, fs, order=2)
    intimate_mono = ((audio * 0.90) + (voice_range_breath * 0.18)) * gate
    intimate_mono = np.tanh(intimate_mono * 1.12)
    intimate_mono = np.nan_to_num(intimate_mono, nan=0.0)
    intimate_mono = (intimate_mono / (np.max(np.abs(intimate_mono)) + 1e-6)) * 0.80

    # Smooth cosine S-curve stereo lean-in
    n = len(intimate_mono)
    lean_duration = min(n, int(fs * 2.0))
    t = np.linspace(0.0, 1.0, lean_duration, dtype=np.float32)
    lean_curve = 0.5 - 0.5 * np.cos(np.pi * t)
    if n > lean_duration:
        lean_curve = np.concatenate([lean_curve, np.ones(n - lean_duration, dtype=np.float32)])

    near_ear = intimate_mono.copy()
    far_ear = zero_phase_lowpass(intimate_mono, 2800, fs, order=2) * 0.74

    near_mix = (intimate_mono * (1.0 - 0.80 * lean_curve)) + (near_ear * (0.80 * lean_curve))
    far_mix = (intimate_mono * (1.0 - 0.80 * lean_curve)) + (far_ear * (0.80 * lean_curve))

    if lean_side == "right":
        stereo = np.column_stack((far_mix, near_mix))
    else:
        stereo = np.column_stack((near_mix, far_mix))

    wavfile.write(output_wav, fs, (stereo * 32767).astype(np.int16))

def speak_human_playful_asmr(text, lean_side="right"):
    os.makedirs(WORK_DIR, exist_ok=True)
    phrases = split_into_phrases(text)
    create_warm_breath_mix(phrases, STEREO_WAV, lean_side=lean_side)

    subprocess.run([
        "sox", STEREO_WAV, FINAL_WAV,
        "pitch", "45",
        "highpass", "90",
        "equalizer", "175", "1.1q", "+4.0",
        "equalizer", "600", "1.0q", "-2.5",
        "equalizer", "5500", "1.0q", "-2.5",
        "lowpass", "8200",
        "compand", "0.01,0.25", "6:-55,-38,-18", "-2", "-90", "0.07",
        "norm", "-6"
    ], check=True)

    subprocess.run(["aplay", "-q", FINAL_WAV], check=True)

speak_human_playful_asmr(
    "Hey there... look who finally decided to relax... Come here... take a slow, deep breath for me... okay?",
    lean_side="right"
)


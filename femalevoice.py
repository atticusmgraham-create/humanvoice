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

MIC_SAMPLE_WAV = os.path.join(WORK_DIR, "mic_ambient.wav")
AVA_MP3 = os.path.join(WORK_DIR, "ava_playful.mp3")
AVA_WAV = os.path.join(WORK_DIR, "ava_24k.wav")
STEREO_WAV = os.path.join(WORK_DIR, "human_playful_stereo.wav")
FINAL_WAV = os.path.join(WORK_DIR, "human_playful_asmr.wav")

AVA_VOICE = "en-US-AvaNeural"

def are_headphones_connected():
    # Checks ALSA sound cards & PipeWire/PulseAudio sinks for wired or Bluetooth headphones
    try:
        for card in os.listdir("/proc/asound"):
            if card.startswith("card"):
                card_dir = os.path.join("/proc/asound", card)
                for fname in os.listdir(card_dir):
                    if fname.startswith("codec"):
                        with open(os.path.join(card_dir, fname), "r", errors="ignore") as f:
                            content = f.read()
                            if "Headphone" in content and "Pin-ctls: 0x40: OUT" in content:
                                return True

        pactl = subprocess.run(["pactl", "list", "sinks"], capture_output=True, text=True)
        if pactl.returncode == 0:
            out = pactl.stdout.lower()
            for line in out.splitlines():
                if "active port:" in line and ("headphone" in line or "headset" in line or "a2dp" in line):
                    return True
    except Exception:
        pass
    return False

def find_logitech_mic_device():
    # Auto-detects the ALSA capture device ID (e.g. plughw:1,0) for your USB Logitech webcam mic
    try:
        res = subprocess.run(["arecord", "-l"], capture_output=True, text=True)
        if res.returncode == 0:
            for line in res.stdout.splitlines():
                if "card " in line and ("logitech" in line.lower() or "webcam" in line.lower() or "usb" in line.lower()):
                    # Extract card number and device number
                    card_match = re.search(r"card\s+(\d+):", line)
                    dev_match = re.search(r"device\s+(\d+):", line)
                    if card_match and dev_match:
                        return f"plughw:{card_match.group(1)},{dev_match.group(1)}"
    except Exception:
        pass
    return "default"

def get_mic_ambient_volume(min_vol=48, max_vol=95):
    """
    Captures 0.6s of room audio from the Logitech webcam's microphone (video off)
    and scales speaker volume to match ambient room noise.
    """
    mic_dev = find_logitech_mic_device()
    record = subprocess.run(
        ["arecord", "-D", mic_dev, "-d", "1", "-f", "S16_LE", "-r", "16000", "-c", "1", "-q", MIC_SAMPLE_WAV],
        capture_output=True
    )

    if record.returncode != 0 or not os.path.exists(MIC_SAMPLE_WAV):
        print("Logitech mic unavailable — using default speaker volume (75%).")
        return 75

    _, samples = wavfile.read(MIC_SAMPLE_WAV)
    if len(samples) == 0:
        return 75

    # Skip first 0.15s to avoid USB mic click on open
    trimmed = samples[int(16000 * 0.15):].astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(trimmed ** 2) + 1e-10))
    db = 20.0 * np.log10(rms)

    # Map quiet room (-55 dBFS -> min_vol 48%) to noisy room (-25 dBFS -> max_vol 95%)
    noise_norm = np.clip((db - (-55.0)) / ((-25.0) - (-55.0)), 0.0, 1.0)
    target_vol = int(round(min_vol + noise_norm * (max_vol - min_vol)))

    print(f"Logitech Mic ({mic_dev}) ambient level: {db:.1f} dBFS -> Speaker volume: {target_vol}%")
    return target_vol

def set_system_volume(percent):
    subprocess.run(["amixer", "-q", "sset", "Master", f"{percent}%"], check=False)
    subprocess.run(["amixer", "-q", "sset", "PCM", f"{percent}%"], check=False)
    subprocess.run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{percent}%"], check=False)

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
    n = int(fs * duration)
    t = np.linspace(0, 1, n, dtype=np.float32)
    rng = np.random.default_rng(18 if not is_exhale else 36)
    air = rng.standard_normal(n).astype(np.float32)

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
            segments.append(make_voice_toned_breath(fs, duration=0.65, level=0.05, is_exhale=True))

    audio = np.concatenate(segments)
    audio = audio / (np.max(np.abs(audio)) + 1e-6)

    speech_energy = zero_phase_bandpass(audio, 180, 7500, fs, order=2)
    envelope = zero_phase_lowpass(np.abs(speech_energy), 14, fs, order=2)
    envelope = np.clip(envelope / (np.max(envelope) + 1e-6), 0.0, 1.0)

    gate = np.clip((envelope - 0.002) / 0.018, 0.0, 1.0)
    gate = np.clip(zero_phase_lowpass(gate, 12, fs, order=1), 0.0, 1.0)

    voice_range_breath = zero_phase_bandpass(audio, 260, 1400, fs, order=2)
    intimate_mono = ((audio * 0.90) + (voice_range_breath * 0.18)) * gate
    intimate_mono = np.tanh(intimate_mono * 1.12)
    intimate_mono = np.nan_to_num(intimate_mono, nan=0.0)
    intimate_mono = (intimate_mono / (np.max(np.abs(intimate_mono)) + 1e-6)) * 0.80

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

    # Read Logitech webcam microphone only (camera video never opens) if headphones are unplugged
    if are_headphones_connected():
        print("Headphones connected — keeping current headphone volume.")
        norm_level = "-6"
    else:
        vol_percent = get_mic_ambient_volume(min_vol=48, max_vol=95)
        set_system_volume(vol_percent)
        norm_level = "-2"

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
        "norm", norm_level
    ], check=True)

    subprocess.run(["aplay", "-q", FINAL_WAV], check=True)

speak_human_playful_asmr(
    "Hey there... look who finally decided to relax... Come here... take a slow, deep breath for me... okay?",
    lean_side="right"
)


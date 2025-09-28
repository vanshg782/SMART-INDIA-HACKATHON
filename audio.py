# utils/audio.py
import os, uuid
import soundfile as sf
import librosa
import numpy as np
from pydub import AudioSegment

TMP_DIR = "tmp_audio"
os.makedirs(TMP_DIR, exist_ok=True)

def save_temp_wav(file_bytes: bytes, suffix=".wav"):
    fname = os.path.join(TMP_DIR, f"{uuid.uuid4().hex}{suffix}")
    with open(fname, "wb") as f:
        f.write(file_bytes)
    # convert to wav if needed
    if not fname.lower().endswith(".wav"):
        wav_path = fname + ".wav"
        audio = AudioSegment.from_file(fname)
        audio.export(wav_path, format="wav")
        os.remove(fname)
        fname = wav_path
    return fname

def load_wave_16k(wav_path, target_sr=16000):
    y, sr = librosa.load(wav_path, sr=target_sr, mono=True)
    return y, target_sr

def save_wave(y, sr, out_path):
    sf.write(out_path, y, sr)

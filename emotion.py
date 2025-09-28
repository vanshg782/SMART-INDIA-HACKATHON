# core/emotion.py
import torch
import torchaudio
import numpy as np

# We'll use a speechbrain pretrained emotion model if available; fallback to a trivial neutral predictor
_MODEL = None
def load_emotion_model():
    global _MODEL
    if _MODEL is None:
        try:
            from speechbrain.pretrained import EncoderClassifier
            _MODEL = EncoderClassifier.from_hparams(source="speechbrain/emotion-recognition-wav2vec2-IEMOCAP", savedir="tmp_models/emotion")
        except Exception as e:
            print("SpeechBrain emotion model unavailable:", e)
            _MODEL = None
    return _MODEL

def predict_emotion_for_segments(wav_path, diarization):
    model = load_emotion_model()
    out = []
    if model is None:
        # fallback: label everything neutral with low confidence
        for sp in diarization:
            out.append({"speaker": sp["speaker"], "label": "neutral", "confidence": 0.25})
        return out

    waveform, sr = torchaudio.load(wav_path)
    for sp in diarization:
        s_frame = int(sp["start"] * sr)
        e_frame = int(sp["end"] * sr)
        seg = waveform[:, s_frame:e_frame]
        if seg.numel() == 0:
            out.append({"speaker": sp["speaker"], "label": "neutral", "confidence": 0.0})
            continue
        try:
            scores, index, text_lab = model.classify_batch(seg)
            # scores shape: (batch, n_classes)
            scores = scores.squeeze().cpu().numpy()
            idx = int(index.squeeze().cpu().numpy())
            label = text_lab[idx]
            conf = float(scores[idx])
            out.append({"speaker": sp["speaker"], "label": label, "confidence": conf})
        except Exception as e:
            out.append({"speaker": sp["speaker"], "label": "neutral", "confidence": 0.0})
    return out

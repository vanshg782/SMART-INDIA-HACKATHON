# app.py
import os
import tempfile
import traceback
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import uvicorn
from utils.audio import save_temp_wav, load_wave_16k
from core.vad import get_speech_segments
from core.diarization import diarize_audio
from core.asr import transcribe_segments, transcribe_whole
from core.language import detect_language_from_text
from core.emotion import predict_emotion_for_segments
from core.events import detect_audio_events_and_scene
from core.location_inference import infer_location
from datetime import datetime

app = FastAPI(title="ALM Audio Intelligence Prototype")

@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    try:
        # write uploaded file to temp wav (preserve extension if not wav)
        tmp_wav = save_temp_wav(await file.read(), suffix=os.path.splitext(file.filename)[1] or ".wav")
        # ensure consistent sampling
        y, sr = load_wave_16k(tmp_wav)

        duration_s = len(y) / sr

        # 1. VAD -> coarse speech segments
        speech_segments = get_speech_segments(tmp_wav)  # list of (start, end) in seconds

        # 2. Diarization -> speaker segments (fallback to VAD segments if diarizer not available)
        diarization = diarize_audio(tmp_wav)  # list of {"speaker": "S0", "start":, "end":}

        # 3. ASR -> per speaker segment (and whole)
        asr_whole = transcribe_whole(tmp_wav)
        asr_segments = transcribe_segments(tmp_wav, diarization)

        # 4. Language detection (from ASR whole)
        language, lang_conf = detect_language_from_text(asr_whole.get("text",""))

        # 5. Emotion -> per speaker segment
        emotions = predict_emotion_for_segments(tmp_wav, diarization)

        # 6. Audio events & scene
        events, scene = detect_audio_events_and_scene(tmp_wav)

        # 7. Location inference
        location_label, evidence, loc_conf = infer_location(scene, events, asr_whole.get("text",""))

        # build response
        response = {
            "file": file.filename,
            "analyzed_at": datetime.utcnow().isoformat() + "Z",
            "duration_s": duration_s,
            "language": {"detected": language, "confidence": lang_conf},
            "acoustic_scene": {"label": scene.get("label"), "confidence": scene.get("confidence")},
            "location_inference": {"label": location_label, "evidence": evidence, "confidence": loc_conf},
            "audio_events": events,
            "asr": asr_whole,
            "speakers": []
        }

        # attach per-speaker info
        for sp in diarization:
            sp_id = sp["speaker"]
            segs = [s for s in asr_segments if s["speaker"] == sp_id]
            emotion = next((e for e in emotions if e["speaker"]==sp_id), None)
            response["speakers"].append({
                "speaker_id": sp_id,
                "segments": segs,
                "emotion": emotion or {"label":"unknown","confidence":0.0},
            })

        return JSONResponse(response)

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)

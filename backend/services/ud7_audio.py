"""Servicio UD7 — Detección de eventos acústicos (AST) + transcripción de comandos (Whisper)."""
import subprocess
import tempfile
import time
from pathlib import Path

import librosa
import numpy as np
import torch
from transformers import ASTForAudioClassification, AutoFeatureExtractor, pipeline

SR = 16000
AST_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"
WHISPER_ID = "openai/whisper-small"
CLASES_AUDIOSET = {
    "siren": ["Siren", "Civil defense siren", "Police car (siren)", "Ambulance (siren)",
              "Fire engine, fire truck (siren)", "Emergency vehicle"],
    "car_horn": ["Vehicle horn, car horn, honking", "Air horn, truck horn"],
    "engine_idling": ["Idling", "Engine", "Medium engine (mid frequency)",
                      "Heavy engine (low frequency)", "Light engine (high frequency)"],
}
EVENTOS = ("siren", "car_horn")
_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_modelos = {}


def _cargar_ast():
    if "ast" not in _modelos:
        _modelos["fe"] = AutoFeatureExtractor.from_pretrained(AST_ID)
        _modelos["ast"] = ASTForAudioClassification.from_pretrained(AST_ID).to(_DEVICE).eval()
        n2i = {n: i for i, n in _modelos["ast"].config.id2label.items()}
        _modelos["grupos"] = {c: [n2i[n] for n in ns] for c, ns in CLASES_AUDIOSET.items()}
    return _modelos


def _cargar_whisper():
    if "whisper" not in _modelos:
        _modelos["whisper"] = pipeline("automatic-speech-recognition", model=WHISPER_ID,
                                       device=0 if _DEVICE == "cuda" else -1,
                                       generate_kwargs={"language": "spanish", "task": "transcribe"})
    return _modelos["whisper"]


def _leer_audio(ruta):
    """Lee un WAV directamente o extrae el audio de un video con FFmpeg."""
    ruta = Path(ruta)
    if ruta.suffix.lower() in {".mp4", ".mov", ".mkv", ".avi"}:
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "audio.wav"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(ruta),
                            "-vn", "-ac", "1", "-ar", str(SR), str(wav)], check=True)
            y, _ = librosa.load(wav, sr=SR)
    else:
        y, _ = librosa.load(ruta, sr=SR)
    return y


def run_ud7(audio_path, comando_path=None, ventana_s=4.0, paso_s=2.0, umbral=0.1):
    m = _cargar_ast()
    y = _leer_audio(audio_path)

    # Ventanas deslizantes (si el audio es más corto que una ventana, se usa completo)
    v, p = int(ventana_s * SR), int(paso_s * SR)
    inicios = list(range(0, max(len(y) - v, 0) + 1, p))
    trozos = [y[i:i + v] for i in inicios]

    t0 = time.perf_counter()
    entrada = m["fe"](trozos, sampling_rate=SR, return_tensors="pt").to(_DEVICE)
    with torch.no_grad():
        probs = torch.sigmoid(m["ast"](**entrada).logits).cpu().numpy()
    lat_ast = (time.perf_counter() - t0) * 1000

    ventanas = []
    for i, pr in zip(inicios, probs):
        punt = {c: round(float(pr[ids].max()), 3) for c, ids in m["grupos"].items()}
        ventanas.append({"t_s": round(i / SR, 1), **punt})

    # Evento principal: la clase de evento con el puntaje más alto en cualquier ventana
    mejor = max(EVENTOS, key=lambda c: max(w[c] for w in ventanas))
    score = max(w[mejor] for w in ventanas)
    hay_evento = score >= umbral
    t_evento = next((w["t_s"] for w in ventanas if w[mejor] >= umbral), None) if hay_evento else None

    dto = {
        "unidad": "UD7",
        "evento": mejor if hay_evento else "ninguno",
        "tipo": "evento" if hay_evento else "normal",
        "score": round(score, 3),
        "t_evento_s": t_evento,
        "ventana_s": ventana_s,
        "ventanas": ventanas,
        "lat_ast_ms": round(lat_ast, 1),
        "transcripcion": None,
        "lat_whisper_ms": None,
    }
    if comando_path is not None:
        wsp = _cargar_whisper()
        yc = _leer_audio(comando_path)
        t0 = time.perf_counter()
        dto["transcripcion"] = wsp({"raw": yc, "sampling_rate": SR})["text"].strip()
        dto["lat_whisper_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return dto

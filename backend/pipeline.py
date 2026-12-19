"""Orquestador de Capa 2 — une UD6, UD7, UD8 y UD9 y fusiona las alertas.
No importa gradio ni streamlit. Devuelve un DTO/JSON limpio hacia la Capa 3."""
import tempfile
from pathlib import Path

import cv2

from backend.services.ud6_3d_vlm import run_ud6
from backend.services.ud7_audio import run_ud7
from backend.services.ud8_video import run_ud8
from backend.services.ud9_genai_edge import run_ud9


def _frame_central(video_path):
    """Extrae el frame de la mitad del video y lo guarda en una carpeta temporal."""
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // 2)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"No se pudo leer un frame de {video_path}")
    ruta = Path(tempfile.gettempdir()) / f"{Path(video_path).stem}_frame_central.jpg"
    cv2.imwrite(str(ruta), frame)
    return ruta


def ejecutar_pipeline(video_path, audio_path=None, frame_path=None, comando_path=None,
                      prompts=None, modo_stress=None, device="cpu",
                      devolver_mapa=False, devolver_tracks=False):
    frame_path = frame_path or _frame_central(video_path)
    audio_path = audio_path or video_path

    r6 = run_ud6(frame_path, prompts=prompts, devolver_mapa=devolver_mapa)
    r7 = run_ud7(audio_path, comando_path=comando_path)
    r8 = run_ud8(video_path, devolver_tracks=devolver_tracks)

    evento_critico = (r7.get("tipo") == "evento")
    vehiculo_cercano = (r6.get("proximidad", 0) >= 0.4)
    if evento_critico and vehiculo_cercano:
        alerta = "EMERGENCIA"
    elif evento_critico or vehiculo_cercano:
        alerta = "ATENCION"
    else:
        alerta = "NORMAL"

    dto = {
        "estado": "OK",
        "alerta_fusionada": alerta,
        "motivo": {
            "evento_acustico": r7.get("evento"),
            "tipo_evento": r7.get("tipo"),
            "t_evento_s": r7.get("t_evento_s"),
            "proximidad_visual": r6.get("proximidad"),
            "vehiculos_en_escena": r8.get("vehiculos_por_frame"),
        },
        "frame_usado": str(frame_path),
        "ud6_3d_vlm": r6,
        "ud7_audio": r7,
        "ud8_video": r8,
    }

    # Conexion opcional con UD9: prueba de robustez con un frame degradado
    if modo_stress:
        gen = run_ud9(frame_path, modo=modo_stress, device=device)
        r6_stress = run_ud6(gen["imagen_generada"], prompts=prompts)
        dto["ud9_genai"] = {
            "modo": modo_stress,
            "imagen_generada": gen["imagen_generada"],
            "proximidad_original": r6.get("proximidad"),
            "proximidad_degradada": r6_stress.get("proximidad"),
            "clip_original": r6.get("clip_label"),
            "clip_degradado": r6_stress.get("clip_label"),
        }
    return dto

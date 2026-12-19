"""Capa 3 — Interfaz Gradio del Monitor Multimodal de Movilidad y Seguridad Vial Urbana.
Solo llama a ejecutar_pipeline() (Capa 2) y dibuja sus resultados: no carga modelos ni hace inferencia."""
import copy
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd

from backend.pipeline import ejecutar_pipeline

RAIZ = Path(__file__).resolve().parents[1]
EDGE_CSV = RAIZ / "benchmarks" / "edge_benchmark_results.csv"
EJEMPLOS = [RAIZ / "data" / "synced" / f"escena_0{i}.mp4" for i in (1, 2)]
COLOR_ALERTA = {"EMERGENCIA": "#C0392B", "ATENCION": "#E67E22", "NORMAL": "#27AE60"}


# ---------------- Utilidades de dibujo (sin inferencia) ----------------
def _color(tid):
    rng = np.random.default_rng(int(tid))
    return tuple(int(c) for c in rng.integers(60, 255, 3))


def _video_anotado(video_path, trayectorias, escala=0.5, cola=30):
    """Dibuja el ID y la estela de cada vehículo sobre el video, a la mitad de resolución."""
    por_frame = {}
    for tid, puntos in trayectorias.items():
        for f, x, y in puntos:
            por_frame.setdefault(int(f), []).append((tid, x, y))

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) * escala)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) * escala)
    tmp = Path(tempfile.mkdtemp())
    crudo, final = tmp / "crudo.mp4", tmp / "video_anotado.mp4"
    out = cv2.VideoWriter(str(crudo), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    estelas, k = {}, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (w, h))
        for tid, x, y in por_frame.get(k, []):
            p = (int(x * escala), int(y * escala))
            estelas[tid] = (estelas.get(tid, []) + [p])[-cola:]
            col = _color(tid)
            cv2.polylines(frame, [np.array(estelas[tid], np.int32)], False, col, 2, cv2.LINE_AA)
            cv2.circle(frame, p, 5, col, -1, cv2.LINE_AA)
            cv2.putText(frame, f"ID {tid}", (p[0] + 6, p[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        out.write(frame)
        k += 1
    cap.release()
    out.release()
    # H.264 para que el navegador lo pueda reproducir
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(crudo), "-c:v", "libx264",
                    "-preset", "veryfast", "-pix_fmt", "yuv420p", str(final)], check=True)
    return str(final)


def _mapa_color(depth_u8):
    return cv2.cvtColor(cv2.applyColorMap(depth_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)


def _banner(alerta, motivo):
    col, glow = _ALERTA.get(str(alerta).upper(), ("#9a9ba6", "rgba(154,155,166,.22)"))
    partes = []
    if isinstance(motivo, dict):
        ev = motivo.get("evento_acustico")
        if ev and str(ev).lower() not in ("normal", "none", ""):
            partes.append(f"{ev}")
        if motivo.get("t_evento_s") is not None:
            partes.append(f"a los {motivo['t_evento_s']} s")
        if motivo.get("proximidad_visual") is not None:
            partes.append(f"proximidad {motivo['proximidad_visual']}")
    sub = " · ".join(partes) if partes else "sin evento critico en la escena"
    return (
        f"<div class='mv-alert' style='--glow:{glow}'>"
        f"<div class='mv-alert-top'><span class='mv-dot' style='background:{col}'></span>Alerta fusionada</div>"
        f"<div class='mv-alert-lv' style='color:{col}'>{alerta}</div>"
        f"<div class='mv-alert-why'>{sub}</div></div>"
    )
def _json_limpio(dto):
    d = copy.deepcopy(dto)
    d["ud6_3d_vlm"].pop("depth_map", None)
    d["ud8_video"].pop("trayectorias", None)
    d["ud7_audio"].pop("ventanas", None)
    return json.dumps(d, indent=2, ensure_ascii=False)


# ---------------- Función principal de la UI ----------------
def analizar(video, comando):
    if not video:
        raise gr.Error("Sube un video o elige uno de los ejemplos.")
    dto = ejecutar_pipeline(video, comando_path=comando or None, devolver_mapa=True, devolver_tracks=True)
    r6, r7, r8 = dto["ud6_3d_vlm"], dto["ud7_audio"], dto["ud8_video"]

    resumen = pd.DataFrame([
        ["Evento acústico (AST)", f"{r7['evento']} (puntaje {r7['score']})"],
        ["Momento del evento", f"{r7['t_evento_s']} s" if r7["t_evento_s"] is not None else "—"],
        ["Proximidad visual (Depth)", r6["proximidad"]],
        ["Escena (CLIP)", f"{r6['clip_label']} ({r6['clip_score']:.0%})"],
        ["Vehículos seguidos (ByteTrack)", r8["ids_unicos"]],
        ["ID switches estimados", r8["id_switches_estimados"]],
        ["Flujo óptico medio (RAFT)", f"{r8['flujo_medio_px']} px/frame"],
        ["Comando de voz (Whisper)", r7["transcripcion"] or "—"],
    ], columns=["Indicador", "Resultado"])

    latencias = pd.DataFrame([
        ["Depth Anything V2", r6["lat_depth_ms"], "por frame"],
        ["CLIP ViT-B/32", r6["lat_clip_ms"], "por frame"],
        ["AST", r7["lat_ast_ms"], "escena completa"],
        ["Whisper small", r7["lat_whisper_ms"] or "—", "por comando"],
        ["YOLO11n + ByteTrack", r8["lat_yolo_ms_frame"], "por frame"],
        ["RAFT Small", r8["lat_raft_ms_par"], "por par de frames"],
    ], columns=["Modelo", "Latencia (ms)", "Unidad"])

    edge = pd.read_csv(EDGE_CSV) if EDGE_CSV.exists() else pd.DataFrame({"Aviso": ["Aún no hay benchmark Edge"]})

    audio = (pd.DataFrame(r7["ventanas"])
             .melt(id_vars="t_s", var_name="clase", value_name="puntaje"))

    frame = cv2.cvtColor(cv2.imread(dto["frame_usado"]), cv2.COLOR_BGR2RGB)
    return (_banner(dto["alerta_fusionada"], dto["motivo"]), resumen,
            _video_anotado(video, r8["trayectorias"]), frame, _mapa_color(r6["depth_map"]),
            audio, latencias, edge, _json_limpio(dto))


# ---------------- Interfaz ----------------
_ALERTA = {
    "EMERGENCIA": ("#ff5a5a", "rgba(255,90,90,.28)"),
    "ATENCION": ("#f5a524", "rgba(245,165,36,.28)"),
    "NORMAL": ("#39d98a", "rgba(57,217,138,.22)"),
}

THEME = gr.themes.Base(primary_hue="teal", neutral_hue="gray")

CSS = """
@import url('https://cdn.jsdelivr.net/npm/@fontsource/space-grotesk@5.0.0/500.css');
@import url('https://cdn.jsdelivr.net/npm/@fontsource/inter@5.0.0/400.css');
@import url('https://cdn.jsdelivr.net/npm/@fontsource/inter@5.0.0/600.css');
.gradio-container{max-width:1180px!important;margin:0 auto!important;font-family:'Inter',system-ui,sans-serif!important}
gradio-app,body{background:
 radial-gradient(900px 600px at 12% -10%,rgba(95,208,200,.10),transparent 60%),
 radial-gradient(900px 700px at 100% 0%,rgba(88,180,230,.08),transparent 55%),
 radial-gradient(1200px 800px at 50% 120%,rgba(245,165,36,.06),transparent 60%),
 linear-gradient(180deg,#0a0b0e,#0c0d12 60%,#090a0d)!important}
#mv-header{display:flex;align-items:center;gap:14px;padding:16px 20px;
 border:1px solid rgba(255,255,255,.09);border-radius:20px;background:rgba(255,255,255,.045);backdrop-filter:blur(22px)}
#mv-header .logo{width:40px;height:40px;border-radius:12px;display:grid;place-items:center;
 background:linear-gradient(145deg,#5fd0c8,#58b4e6);color:#07130f;font-weight:700;font-size:20px}
#mv-header h1{font-family:'Space Grotesk',sans-serif;font-size:18px;margin:0;color:#edeef2}
#mv-header p{font-size:12px;color:#9a9ba6;margin:2px 0 0}
.mv-card{background:rgba(255,255,255,.045)!important;border:1px solid rgba(255,255,255,.09)!important;
 border-radius:20px!important;padding:18px!important;backdrop-filter:blur(22px)}
.mv-label{font-family:'Space Grotesk',sans-serif;font-size:11px;letter-spacing:2px;text-transform:uppercase;color:#9a9ba6}
.mv-btn button,button.primary{background:linear-gradient(145deg,#5fd0c8,#58b4e6)!important;color:#06120f!important;
 border:none!important;font-weight:600!important;border-radius:13px!important;box-shadow:0 14px 34px -14px rgba(95,208,200,.7)!important}
.mv-alert{border-radius:18px;padding:22px;border:1px solid rgba(255,255,255,.09);
 background:radial-gradient(500px 240px at 80% -20%,var(--glow),transparent 60%),rgba(255,255,255,.045)}
.mv-alert-top{display:flex;align-items:center;gap:10px;font-size:11px;letter-spacing:2px;text-transform:uppercase;color:#9a9ba6}
.mv-dot{width:11px;height:11px;border-radius:50%;display:inline-block}
.mv-alert-lv{font-family:'Space Grotesk',sans-serif;font-size:40px;font-weight:700;margin:8px 0 4px}
.mv-alert-why{color:#edeef2;font-size:14px;opacity:.9}
label span{color:#c9cad3!important}
footer{display:none!important}
"""

HEADER = ("<div id='mv-header'><div class='logo'>&#9673;</div>"
          "<div><h1>MOVIA</h1><p>Monitor Multimodal de Movilidad y Seguridad Vial Urbana &#183; Capa 3</p></div></div>")

with gr.Blocks(theme=THEME, css=CSS, title="MOVIA - Monitor Multimodal") as demo:
    gr.HTML(HEADER)
    with gr.Row():
        with gr.Column(scale=1, elem_classes="mv-card"):
            gr.HTML("<div class='mv-label'>Entrada</div>")
            in_video = gr.Video(label="Clip de trafico (con audio)")
            in_cmd = gr.Audio(label="Comando de voz (opcional)", type="filepath",
                              sources=["microphone", "upload"])
            boton = gr.Button("Analizar escena", variant="primary", elem_classes="mv-btn")
            gr.Examples([[str(e), None] for e in EJEMPLOS if e.exists()], inputs=[in_video, in_cmd])
        with gr.Column(scale=1, elem_classes="mv-card"):
            out_alerta = gr.HTML()
            out_resumen = gr.Dataframe(label="Resumen", interactive=False)
    with gr.Row():
        out_video = gr.Video(label="Video anotado (IDs y trayectorias)")
        out_frame = gr.Image(label="Frame analizado")
        out_depth = gr.Image(label="Mapa de profundidad (claro = cerca)")
    out_audio = gr.LinePlot(x="t_s", y="puntaje", color="clase",
                            label="Eventos acusticos en el tiempo",
                            x_title="Tiempo (s)", y_title="Puntaje AST")
    with gr.Row():
        out_lat = gr.Dataframe(label="Latencias de esta ejecucion", interactive=False)
        out_edge = gr.Dataframe(label="Benchmark Edge (FP32 vs INT8)", interactive=False)
    with gr.Accordion("JSON devuelto por la Capa 2", open=False):
        out_json = gr.Code(language="json")

    boton.click(analizar, inputs=[in_video, in_cmd],
                outputs=[out_alerta, out_resumen, out_video, out_frame, out_depth,
                         out_audio, out_lat, out_edge, out_json])

if __name__ == "__main__":
    demo.launch()

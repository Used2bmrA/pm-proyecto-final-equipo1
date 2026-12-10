"""
get_data.py — Ingesta reproducible del mini-benchmark (Equipo 1 · Seguridad Vial Urbana)
Protocolo: SEED = 42 · cuota total de /data <= 300 MB.

Uso (desde la raíz del repositorio):
    python data/get_data.py                  # descarga y procesa todo + manifest
    python data/get_data.py --solo-manifest  # solo regenera manifest.csv y revisa la cuota

Requisitos: kaggle (con KAGGLE_API_TOKEN configurado), datasets, librosa, soundfile, opencv-python y ffmpeg.
Los comandos de voz (data/audio/comandos) son grabaciones propias del equipo y NO se descargan:
ya vienen incluidos en el repositorio junto con transcripciones_ref.csv.
Las etiquetas de los frames (data/frames/etiquetas.csv) se hicieron a mano y también vienen incluidas.
"""
import io
import shutil
import subprocess
import zipfile
from pathlib import Path

import cv2
import librosa
import numpy as np
import soundfile as sf
from datasets import Audio, load_dataset

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
VIDEO_DIR, AUDIO_DIR = DATA / "video", DATA / "audio"
FRAMES_DIR, SYNC_DIR = DATA / "frames", DATA / "synced"
RAW_VIDEO = Path("/tmp/raw_video")

# ---------------- Video (UD8) ----------------
DATASET_VIDEO = "robikscube/driving-video-with-object-tracking"
CARPETA_KAGGLE = "bdd100k_videos_train_00/bdd100k/videos/train"
CLIPS = ["0000f77c-6257be58.mov", "00067cfb-5443fe39.mov", "00091078-59817bb0.mov"]
INICIO_S, DURACION_S = 5, 25

# ---------------- Audio (UD7) ----------------
SR = 16000
CUOTAS = {"siren": 7, "car_horn": 6, "engine_idling": 12}

# ---------------- Frames (UD6) ----------------
FRAMES_POR_CLIP = 9

# ---------------- Sincronización A/V ----------------
ESCENAS = [
    {"salida": "escena_01.mp4", "video": "clip_01.mp4", "fondo": "engine_idling_01_16k.wav",
     "evento": "siren_01_16k.wav", "t_evento_s": 5.0},
    {"salida": "escena_02.mp4", "video": "clip_02.mp4", "fondo": "engine_idling_02_16k.wav",
     "evento": "car_horn_01_16k.wav", "t_evento_s": 10.0},
]


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


def bajar_videos():
    RAW_VIDEO.mkdir(parents=True, exist_ok=True)
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    for clip in CLIPS:
        subprocess.run(["kaggle", "datasets", "download", "-d", DATASET_VIDEO,
                        "-f", f"{CARPETA_KAGGLE}/{clip}", "-p", str(RAW_VIDEO), "-q"], check=True)
    for z in RAW_VIDEO.rglob("*.zip"):
        with zipfile.ZipFile(z) as zf:
            zf.extractall(RAW_VIDEO)
        z.unlink()
    for i, clip in enumerate(CLIPS, start=1):
        origen = next(RAW_VIDEO.rglob(clip))
        ffmpeg("-ss", str(INICIO_S), "-t", str(DURACION_S), "-i", str(origen),
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-r", "30", "-an",
               str(VIDEO_DIR / f"clip_{i:02d}.mp4"))
    shutil.rmtree(RAW_VIDEO, ignore_errors=True)
    print(f"[VIDEO] {len(CLIPS)} clips listos en {VIDEO_DIR}")


def bajar_audios():
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("danavery/urbansound8K", split="train", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False)).shuffle(seed=SEED, buffer_size=1000)
    conteo = {c: 0 for c in CUOTAS}
    for ej in ds:
        clase = ej["class"]
        if clase not in CUOTAS or conteo[clase] >= CUOTAS[clase]:
            continue
        y, sr_orig = sf.read(io.BytesIO(ej["audio"]["bytes"]), always_2d=True)
        y = librosa.resample(y.mean(axis=1), orig_sr=sr_orig, target_sr=SR)
        conteo[clase] += 1
        sf.write(AUDIO_DIR / f"{clase}_{conteo[clase]:02d}_16k.wav", y, SR, subtype="PCM_16")
        if all(conteo[c] >= CUOTAS[c] for c in CUOTAS):
            break
    print(f"[AUDIO] {sum(conteo.values())} clips listos: {conteo}")


def extraer_frames():
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    for clip in sorted(VIDEO_DIR.glob("clip_*.mp4")):
        cap = cv2.VideoCapture(str(clip))
        fps = cap.get(cv2.CAP_PROP_FPS)
        for k, t in enumerate(np.linspace(1, DURACION_S - 1, FRAMES_POR_CLIP), start=1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
            ok, frame = cap.read()
            if ok:
                nombre = f"{clip.stem.replace('_', '')}_f{k:02d}.jpg"
                cv2.imwrite(str(FRAMES_DIR / nombre), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        cap.release()
    print(f"[FRAMES] {len(list(FRAMES_DIR.glob('*.jpg')))} frames en {FRAMES_DIR}")


def sincronizar_escenas():
    SYNC_DIR.mkdir(parents=True, exist_ok=True)
    for e in ESCENAS:
        ms = int(e["t_evento_s"] * 1000)
        ffmpeg("-i", str(VIDEO_DIR / e["video"]),
               "-stream_loop", "-1", "-i", str(AUDIO_DIR / e["fondo"]),
               "-i", str(AUDIO_DIR / e["evento"]),
               "-filter_complex",
               f"[1:a]volume=0.5[bg];[2:a]adelay={ms}:all=1[ev];"
               f"[bg][ev]amix=inputs=2:duration=first:normalize=0[a]",
               "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-ar", str(SR),
               "-t", str(DURACION_S), str(SYNC_DIR / e["salida"]))
    print(f"[SYNC] {len(ESCENAS)} escenas sincronizadas en {SYNC_DIR}")


# ---------------- Manifest y cuota ----------------
LIC_BDD = "BDD100K (UC Berkeley) vía Kaggle robikscube — CC0-1.0 según Kaggle; uso académico"
LIC_US8K = "UrbanSound8K — CC BY-NC (uso no comercial)"
COLUMNAS = ["ruta", "modalidad", "tamano_kb", "fuente_open_data", "licencia",
            "ground_truth", "origen_sincronizacion"]


def generar_manifest():
    import pandas as pd
    filas = []

    def fila(p, modalidad, fuente, licencia, gt, origen):
        filas.append({"ruta": p.relative_to(ROOT).as_posix(), "modalidad": modalidad,
                      "tamano_kb": round(p.stat().st_size / 1024, 1), "fuente_open_data": fuente,
                      "licencia": licencia, "ground_truth": gt, "origen_sincronizacion": origen})

    for p in sorted(VIDEO_DIR.glob("*.mp4")):
        fila(p, "video", "BDD100K — Driving Video with Object Tracking (Kaggle)", LIC_BDD,
             "trafico_urbano (IDs de vehículos verificados manualmente)", "nativa_sin_audio")

    for p in sorted(AUDIO_DIR.glob("*_16k.wav")):
        clase = p.name.rsplit("_", 2)[0]
        tipo = "normal" if clase == "engine_idling" else "evento"
        fila(p, "audio", "UrbanSound8K (Hugging Face danavery/urbansound8K)", LIC_US8K,
             f"{clase} ({tipo})", "no_aplica")

    ref_cmd = AUDIO_DIR / "comandos" / "transcripciones_ref.csv"
    if ref_cmd.exists():
        trans = pd.read_csv(ref_cmd).set_index("archivo")["transcripcion_ref"].to_dict()
        for p in sorted((AUDIO_DIR / "comandos").glob("cmd_*.wav")):
            fila(p, "voz", "Grabación propia del equipo (con consentimiento)",
                 "Propia del equipo", trans.get(p.name, "SIN_TRANSCRIPCION"), "no_aplica")

    etq_path = FRAMES_DIR / "etiquetas.csv"
    etq = pd.read_csv(etq_path).set_index("archivo")["etiqueta"].to_dict() if etq_path.exists() else {}
    for p in sorted(FRAMES_DIR.glob("*.jpg")):
        fila(p, "imagen", "BDD100K — frame extraído de data/video", LIC_BDD,
             etq.get(p.name, "SIN_ETIQUETA"), f"frame_de_clip_{p.stem[4:6]}")

    for e in ESCENAS:
        p = SYNC_DIR / e["salida"]
        if p.exists():
            evento = e["evento"].rsplit("_", 2)[0]
            fila(p, "video+audio", "BDD100K + UrbanSound8K (mezcla FFmpeg)",
                 f"{LIC_BDD} / {LIC_US8K}", f"{evento} en t={e['t_evento_s']}s",
                 f"ffmpeg_mix: video={e['video']} fondo={e['fondo']} "
                 f"evento={e['evento']} t={e['t_evento_s']}s")

    df = pd.DataFrame(filas, columns=COLUMNAS)
    df.to_csv(DATA / "manifest.csv", index=False, encoding="utf-8-sig")
    print(f"[MANIFEST] {len(df)} archivos registrados en {DATA / 'manifest.csv'}")
    print(df["modalidad"].value_counts().to_string())
    return df


def verificar_cuota(max_mb=300.0):
    total_mb = sum(p.stat().st_size for p in DATA.rglob("*") if p.is_file()) / (1024 * 1024)
    estado = "CUMPLE" if total_mb <= max_mb else "EXCEDE"
    print(f"[CUOTA /data] {total_mb:.2f} MB / {max_mb:.0f} MB -> {estado}")
    return total_mb


if __name__ == "__main__":
    import sys
    if "--solo-manifest" not in sys.argv:
        bajar_videos()
        bajar_audios()
        extraer_frames()
        sincronizar_escenas()
    generar_manifest()
    verificar_cuota()

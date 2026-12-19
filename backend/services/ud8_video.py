"""Servicio UD8 — Tracking (YOLO + ByteTrack) + flujo óptico (RAFT).
Capa 2: no importa Gradio/Streamlit ni usa rutas fijas. Devuelve un diccionario (DTO)."""
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
from ultralytics import YOLO

RAIZ = Path(__file__).resolve().parents[2]
YOLO_PESOS = RAIZ / "models" / "fp32" / "yolo11n.pt"
VEHICULOS = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
W, H = 640, 360
_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_modelos = {}


def _cargar():
    if not _modelos:
        _modelos["yolo"] = YOLO(str(YOLO_PESOS) if YOLO_PESOS.exists() else "yolo11n.pt")
        pesos = Raft_Small_Weights.DEFAULT
        _modelos["raft"] = raft_small(weights=pesos).to(_DEVICE).eval()
        _modelos["tf_raft"] = pesos.transforms()
    return _modelos


def _id_switches(df, max_gap=15, max_dist=80):
    tr = df.sort_values("frame").groupby("id").agg(
        ini=("frame", "first"), fin=("frame", "last"), cls=("cls", "first"),
        x0=("cx", "first"), y0=("cy", "first"), x1=("cx", "last"), y1=("cy", "last"))
    usados, sw = set(), 0
    for _, B in tr.sort_values("ini").iterrows():
        cand = tr[(tr.fin < B.ini) & (tr.fin >= B.ini - max_gap) & (tr.cls == B.cls) & (~tr.index.isin(usados))]
        dist = np.hypot(cand.x1 - B.x0, cand.y1 - B.y0)
        if (dist < max_dist).any():
            usados.add(dist.idxmin())
            sw += 1
    return sw, tr


def _flujo(video_path, df, paso):
    m = _modelos
    cap = cv2.VideoCapture(str(video_path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ancho = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    escala = W / ancho
    mags, rels, tiempos = [], [], []
    for k in range(0, n - 1, paso):
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok1, a = cap.read()
        ok2, b = cap.read()
        if not (ok1 and ok2):
            continue
        i1, i2 = [torch.from_numpy(cv2.resize(cv2.cvtColor(x, cv2.COLOR_BGR2RGB), (W, H)))
                  .permute(2, 0, 1).unsqueeze(0) for x in (a, b)]
        i1, i2 = m["tf_raft"](i1, i2)
        t0 = time.perf_counter()
        with torch.no_grad():
            fl = m["raft"](i1.to(_DEVICE), i2.to(_DEVICE))[-1][0].cpu()
        tiempos.append((time.perf_counter() - t0) * 1000)
        mags.append(fl.norm(dim=0).mean().item())
        mediana = fl.flatten(1).median(dim=1).values
        for _, v in df[df.frame == k].iterrows():
            x, y = int(v.cx * escala), int(v.cy * escala)
            parche = fl[:, max(y - 2, 0):y + 3, max(x - 2, 0):x + 3].mean(dim=(1, 2))
            rels.append((parche - mediana).norm().item())
    cap.release()
    return mags, rels, tiempos


def run_ud8(video_path, raft_paso=30, devolver_tracks=False):
    m = _cargar()
    filas, t_yolo, k = [], [], -1
    for k, r in enumerate(m["yolo"].track(str(video_path), tracker="bytetrack.yaml",
                                          classes=list(VEHICULOS), persist=False, stream=True,
                                          verbose=False, device=_DEVICE)):
        t_yolo.append(sum(r.speed.values()))
        if r.boxes.id is None:
            continue
        for (x1, y1, x2, y2), tid, c in zip(r.boxes.xyxy.tolist(), r.boxes.id.int().tolist(),
                                             r.boxes.cls.int().tolist()):
            filas.append({"frame": k, "id": tid, "cls": VEHICULOS[c], "cx": (x1 + x2) / 2, "cy": (y1 + y2) / 2})
    df = pd.DataFrame(filas, columns=["frame", "id", "cls", "cx", "cy"])

    sw, tr = _id_switches(df) if len(df) else (0, pd.DataFrame())
    largo = (tr.fin - tr.ini + 1) if len(tr) else pd.Series(dtype=float)
    mags, rels, t_raft = _flujo(video_path, df, raft_paso)

    dto = {
        "unidad": "UD8",
        "frames": k + 1,
        "ids_unicos": int(df.id.nunique()),
        "conteo_por_clase": df.groupby("cls").id.nunique().to_dict(),
        "vehiculos_por_frame": round(float(df.groupby("frame").size().mean()), 1) if len(df) else 0.0,
        "largo_medio_track_frames": round(float(largo.mean()), 1) if len(largo) else 0.0,
        "id_switches_estimados": int(sw),
        "flujo_medio_px": round(float(np.mean(mags)), 2) if mags else None,
        "vel_relativa_vehiculos_px": round(float(np.mean(rels)), 2) if rels else None,
        "lat_yolo_ms_frame": round(float(np.mean(t_yolo[1:])), 1) if len(t_yolo) > 1 else None,
        "lat_raft_ms_par": round(float(np.mean(t_raft[1:])), 1) if len(t_raft) > 1 else None,
    }
    if devolver_tracks:
        dto["trayectorias"] = {int(i): g[["frame", "cx", "cy"]].round(1).values.tolist()
                               for i, g in df.groupby("id")}
    return dto

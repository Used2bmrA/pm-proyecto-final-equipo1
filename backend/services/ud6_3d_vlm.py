"""Servicio UD6 — Profundidad monocular (Depth Anything V2) + CLIP zero-shot."""
import time
import numpy as np
import torch
from PIL import Image
from transformers import pipeline, CLIPModel, CLIPProcessor

PROMPTS = {
    "trafico_denso":  "a photo of heavy traffic congestion",
    "trafico_fluido": "a photo of a street with light traffic",
    "interseccion":   "a photo of a road intersection",
    "via_libre":      "a photo of an empty road",
}
DEPTH_ID = "depth-anything/Depth-Anything-V2-Small-hf"
CLIP_ID = "openai/clip-vit-base-patch32"
_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_modelos = {}


def _cargar():
    """Carga los modelos una sola vez y los deja en memoria."""
    if not _modelos:
        _modelos["depth"] = pipeline("depth-estimation", model=DEPTH_ID,
                                     device=0 if _DEVICE == "cuda" else -1)
        _modelos["clip"] = CLIPModel.from_pretrained(CLIP_ID).to(_DEVICE).eval()
        _modelos["proc"] = CLIPProcessor.from_pretrained(CLIP_ID)
    return _modelos


def _a_pil(frame):
    if isinstance(frame, Image.Image):
        return frame.convert("RGB")
    if isinstance(frame, np.ndarray):            # se asume RGB
        return Image.fromarray(frame).convert("RGB")
    return Image.open(frame).convert("RGB")      # ruta a archivo


def _proximidad(depth_norm):
    h, w = depth_norm.shape
    return float(depth_norm[int(h * 0.55):int(h * 0.85), int(w * 0.30):int(w * 0.70)].mean())


def run_ud6(frame, prompts=None, devolver_mapa=False):
    m = _cargar()
    prompts = prompts or PROMPTS
    img = _a_pil(frame)

    t0 = time.perf_counter()
    d = m["depth"](img)["predicted_depth"].squeeze().cpu().numpy()
    d = (d - d.min()) / (d.max() - d.min() + 1e-8)
    lat_depth = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    entrada = m["proc"](text=list(prompts.values()), images=img,
                        return_tensors="pt", padding=True).to(_DEVICE)
    with torch.no_grad():
        probs = m["clip"](**entrada).logits_per_image.softmax(dim=1)[0].cpu().numpy()
    lat_clip = (time.perf_counter() - t0) * 1000

    clases = list(prompts)
    dto = {
        "unidad": "UD6",
        "proximidad": round(_proximidad(d), 3),
        "clip_label": clases[int(probs.argmax())],
        "clip_score": round(float(probs.max()), 3),
        "clip_probs": {c: round(float(p), 3) for c, p in zip(clases, probs)},
        "lat_depth_ms": round(lat_depth, 1),
        "lat_clip_ms": round(lat_clip, 1),
    }
    if devolver_mapa:
        dto["depth_map"] = (d * 255).astype(np.uint8)    # para que la Capa 3 lo dibuje
    return dto

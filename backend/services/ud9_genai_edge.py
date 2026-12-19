# Servicio UD9: sintesis condicionada (ControlNet Depth + SD1.5) para stress-test de robustez.
# Devuelve DTOs limpios. NO importa gradio ni streamlit (Capa 2 desacoplada).
from pathlib import Path
import numpy as np
from PIL import Image

_PIPE = None
_DEPTH = None

PROMPTS = {
    "lluvia": "a photo of a city street in heavy rain, wet road, rain drops, overcast sky, realistic",
    "noche":  "a photo of a city street at night, dark, street lights on, low light, realistic",
}
NEGATIVO = "blurry, distorted, low quality, deformed, cartoon, text"


def _cargar_pipeline(device="cuda"):
    global _PIPE, _DEPTH
    if _PIPE is not None:
        return
    import torch
    from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, UniPCMultistepScheduler
    from transformers import pipeline as hf_pipeline
    dtype = torch.float16 if device == "cuda" else torch.float32
    controlnet = ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-depth", torch_dtype=dtype)
    _PIPE = StableDiffusionControlNetPipeline.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        controlnet=controlnet, torch_dtype=dtype, safety_checker=None)
    _PIPE.scheduler = UniPCMultistepScheduler.from_config(_PIPE.scheduler.config)
    _PIPE = _PIPE.to(device)
    _DEPTH = hf_pipeline("depth-estimation", model="Intel/dpt-hybrid-midas",
                         device=0 if device == "cuda" else -1)


def _mapa_profundidad(img):
    d = np.array(_DEPTH(img)["depth"])
    d = np.concatenate([d[:, :, None]] * 3, axis=2)
    return Image.fromarray(d)


def run_ud9(frame_path, modo="lluvia", out_dir="data/generated",
            device="cuda", steps=20, seed=42):
    """Genera una version con lluvia o noche de un frame. Devuelve un DTO."""
    import torch
    _cargar_pipeline(device)
    img = Image.open(frame_path).convert("RGB").resize((512, 512))
    control = _mapa_profundidad(img)
    gen = torch.Generator(device=device).manual_seed(seed)
    salida = _PIPE(prompt=PROMPTS[modo], image=control, negative_prompt=NEGATIVO,
                   num_inference_steps=steps, generator=gen).images[0]
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    ruta = out_dir / f"{Path(frame_path).stem}_{modo}.jpg"
    salida.save(ruta)
    return {
        "unidad": "UD9",
        "modo": modo,
        "frame_original": str(frame_path),
        "imagen_generada": str(ruta),
        "motor": "ControlNet-Depth + SD1.5 (fp16)",
        "device": device,
    }

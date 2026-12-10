# Monitor Multimodal de Movilidad y Seguridad Vial Urbana

Proyecto final de **Procesamiento Multimedia** (UNITEC, Q4-2026)
Profesor: Ing. Kevin Fúnez
Integrantes: Mía Elvir y Luis Henríquez

El sistema detecta incidentes viales y vehículos de emergencia combinando cuatro fuentes: video de tráfico, profundidad 3D, sonidos de la calle (sirenas y bocinas) y comandos de voz en español.

## Estructura

| Capa | Carpetas | Contenido |
|------|----------|-----------|
| 1. Datos | `/data`, `/models` | Datos multimedia, manifest y pesos de los modelos (FP32 y ONNX) |
| 2. Lógica IA | `/backend`, `/benchmarks` | Servicios de inferencia y mediciones de rendimiento |
| 3. Presentación | `/frontend`, `/docs` | Interfaz de usuario y documentación |

## Datos

- 3 clips de video de BDD100K (Kaggle, robikscube, CC0-1.0)
- 25 audios WAV de UrbanSound8K remuestreados a 16 kHz (CC BY-NC)
- 10 comandos de voz grabados por el equipo
- 27 frames etiquetados
- 2 escenas sincronizadas (video + audio) con FFmpeg

En total son ~54 MB, dentro de la cuota de 300 MB. Cada archivo está registrado en `data/manifest.csv` con su fuente, licencia y etiqueta.

## Cómo reproducir

```bash
pip install -r requirements.txt
```

Configura la variable `KAGGLE_API_TOKEN` y luego:

```bash
python data/get_data.py                 # descarga y prepara los datos
python data/get_data.py --solo-manifest # solo regenera el manifest
```

## Estado

- Hito 1: completo
- Hitos 2 y 3: en progreso

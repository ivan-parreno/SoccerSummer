# Soccewr — detección HSV de jugadores fluorescentes

Proyecto de visión clásica (sin deep learning) para detectar jugadores con
camiseta verde fluorescente en un clip de fútbol. El color se calibra a mano
en HSV; después se detecta frame a frame, se interpolan huecos y se monta un
MP4 con las cajas dibujadas.

Hay dos motores con el **mismo** JSON HSV y las mismas reglas geométricas:

| Motor | Quién detecta | Quién interpola / dibuja / monta el vídeo |
|-------|---------------|-------------------------------------------|
| `python` | OpenCV (Python) | R |
| `r` | R nativo (`imager` / `EBImage`) | R |

La diferencia práctica es sobre todo la velocidad; el esquema es el mismo.

## Estructura del proyecto

```
Soccewr/
├── hsv_tuned_params (6).json   # umbrales HSV calibrados (entrada del pipeline)
├── data/
│   └── frames/chunk_001_30fps_5s/   # 150 JPG @ 30 fps (5 s)
├── R/                          # orquestación, detección R, interpolación, vídeo
├── python/                     # detección OpenCV (engine = "python")
├── output/                     # resultados (CSV + MP4; overlays regenerables)
└── informe/                    # memoria LaTeX + figuras + diagrama
```

### Carpetas

| Carpeta | Qué es |
|---------|--------|
| `data/` | Frames de entrada ya extraídos del vídeo. |
| `R/` | Scripts del pipeline: entrada RStudio, detector nativo, interpolación, overlays y ffmpeg. |
| `python/` | Detección OpenCV por lote (`run_hsv_batch.py`) y módulos HSV/geometría. |
| `output/` | Salidas por experimento (`fluo_detect/`, `fluo_r/`, `fluo_r_engine_r/`). |
| `informe/` | Informe (`informe_fluo.tex`), diagrama (`diagrama_flujo.*`) y `figuras/`. |

### Scripts R relevantes

| Archivo | Rol |
|---------|-----|
| `R/00_setup.R` | Instala paquetes R la primera vez. |
| `R/02_run_fluo.R` | **Entrada recomendada** (abrir en RStudio y ejecutar). |
| `R/run_fluo_video.R` | Orquesta detección → interpolación → overlays → MP4. |
| `R/detect_fluo_hsv.R` | Detector nativo R (`engine = "r"`). |
| `R/interpolate_tracks.R` | Parte de las cajas del frame 1 e interpola huecos. |
| `R/utils.R` | Utilidades / raíz del proyecto. |

### Scripts Python relevantes

| Archivo | Rol |
|---------|-----|
| `python/run_hsv_batch.py` | Detección OpenCV frame a frame → CSV (+ overlays opcionales). |
| `python/hsv_tuner_app.py` | App Streamlit para editar el JSON HSV y previsualizar. |
| `python/fluo_detection.py` | Núcleo geométrico HSV. |
| `python/hsv_config.py` | Carga del JSON de umbrales. |
| `python/extract_frames_60fps.py` | Utilidad opcional para extraer frames de un vídeo. |

## Requisitos

- **R** con `imager`, `jsonlite`, `EBImage`  
  Primera vez: `source("R/00_setup.R")` y `setup_soccewr(install = TRUE)`.
- **Python 3** + dependencias de `python/requirements.txt` (OpenCV, NumPy).
- **ffmpeg** en el `PATH` (para el MP4).

```bash
cd "/ruta/a/Soccewr"
python3 -m venv python/.venv
python/.venv/bin/pip install -r python/requirements.txt
```

### Calibrar / editar el JSON (opcional)

```bash
cd python
source .venv/bin/activate
streamlit run hsv_tuner_app.py
```

Abre el navegador, ajusta HSV/postproceso y pulsa **Guardar JSON**.

## Cómo ejecutar el pipeline

### Opción A — RStudio (recomendada)

1. Working directory = carpeta `Soccewr` (la que contiene el JSON).
2. Abrir `R/02_run_fluo.R`.
3. Elegir motor:

```r
ENGINE <- "python"   # o "r"
```

4. Ejecutar el script entero (Source).

Salidas:

- `engine = "python"` → `output/fluo_r/`
- `engine = "r"` → `output/fluo_r_engine_r/`

En cada carpeta: `detections_all.csv`, `fluo_detect.mp4` y `overlays/` (PNG).

### Opción B — consola R

```r
setwd("/ruta/a/Soccewr")
source("R/utils.R")
source("R/run_fluo_video.R")

# OpenCV + interpolación en R (~3–4 min)
run_fluo_video(engine = "python", interpolate = TRUE, out_dir = "output/fluo_r")

# Detección nativa R + interpolación (~10–18 min)
run_fluo_video(engine = "r", interpolate = TRUE, out_dir = "output/fluo_r_engine_r")
```

### Solo detección OpenCV (sin paso R)

```bash
cd python
../python/.venv/bin/python run_hsv_batch.py \
  --params "../hsv_tuned_params (6).json" \
  --frames ../data/frames/chunk_001_30fps_5s \
  --out ../output/fluo_detect \
  --fluo-only --no-track --video --fps 30
```

## Flujo (resumen)

1. Detectar cajas en cada frame (OpenCV o R).
2. Guardar cajas por frame (CSV / lista).
3. Partir de las 11 cajas del primer frame (jugadores a seguir).
4. Interpolar en los datos donde falte alguna de esas 11.
5. Dibujar cajas en cada frame (verde = real, amarillo = interpolada).
6. Montar el MP4 con ffmpeg.

## Informe

```bash
cd informe
pdflatex diagrama_flujo.tex   # regenerar el PDF del diagrama si hace falta
pdflatex informe_fluo.tex
pdflatex informe_fluo.tex     # segunda pasada (referencias)
```

Los overlays de `output/` no hace falta versionarlos: se regeneran al ejecutar el pipeline (están en `.gitignore`).

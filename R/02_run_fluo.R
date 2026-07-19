# =============================================================================
# Pipeline fluorescente — RStudio: abrir este archivo → Ctrl+A → Run (Source)
# =============================================================================
#
# Motor "python" (~3–4 min)  OpenCV detecta; R interpola + dibuja + MP4
# Motor "r"      (~10–18 min) Detección nativa R; misma interpolación + MP4
#
# Salida:
#   output/fluo_r/              → engine = "python" (recomendado)
#   output/fluo_r_engine_r/     → engine = "r"
#
# Requisitos: imager, jsonlite, EBImage (source("R/00_setup.R") la primera vez)
#             engine "python" → python/.venv
#             vídeo MP4       → ffmpeg en PATH
# =============================================================================

## --- CONFIG (cambia solo esto) ---------------------------------------------
ENGINE      <- "python"   # "python" | "r"
OUT_DIR     <- if (identical(ENGINE, "r")) "output/fluo_r_engine_r" else "output/fluo_r"
PARAMS_JSON <- "hsv_tuned_params (6).json"
FRAMES_DIR  <- "data/frames/chunk_001_30fps_5s"
INTERPOLATE <- TRUE       # rellenar huecos entre apariciones reales
MAKE_VIDEO  <- TRUE
FPS         <- 30L

## --- Raíz del proyecto (funciona con wd = Soccewr o wd = Soccewr/R) --------
locate_project_root <- function() {
  env <- Sys.getenv("SOCCEWR_ROOT", unset = "")
  candidates <- unique(c(
    if (nzchar(env)) env else character(),
    getwd(),
    dirname(getwd()),
    normalizePath(file.path(getwd(), ".."), mustWork = FALSE)
  ))
  for (root in candidates) {
    if (!dir.exists(root)) next
    if (file.exists(file.path(root, "hsv_tuned_params (6).json"))) {
      return(normalizePath(root))
    }
  }
  stop(
    "No encuentro la raíz Soccewr.\n",
    "  Session → Set Working Directory → .../Soccewr\n",
    "  o: Sys.setenv(SOCCEWR_ROOT = '/ruta/a/Soccewr')"
  )
}

ROOT <- locate_project_root()
if (!identical(normalizePath(getwd(), mustWork = FALSE), ROOT)) {
  message("Working directory → ", ROOT)
  setwd(ROOT)
}

## --- Dependencias ------------------------------------------------------------
if (!requireNamespace("imager", quietly = TRUE) ||
    !requireNamespace("jsonlite", quietly = TRUE)) {
  message("Instalando paquetes R (primera vez)...")
  source(file.path(ROOT, "R", "00_setup.R"))
  setup_soccewr(install = TRUE)
}

source(file.path(ROOT, "R", "utils.R"))
source(file.path(ROOT, "R", "run_fluo_video.R"))

## --- Ejecutar ----------------------------------------------------------------
cat("\n=== run_fluo_video ===\n")
cat("Motor:  ", ENGINE, "\n")
cat("Salida: ", OUT_DIR, "\n")
cat("Frames: ", FRAMES_DIR, "\n\n")

if (identical(ENGINE, "r")) {
  cat("engine='r' tarda ~10–18 min (detección nativa + interpolación).\n")
  cat("Los PNG aparecen al terminar los 150 frames de detección.\n\n")
}

res <- run_fluo_video(
  root = ROOT,
  params_json = file.path(ROOT, PARAMS_JSON),
  frames_dir = file.path(ROOT, FRAMES_DIR),
  out_dir = file.path(ROOT, OUT_DIR),
  interpolate = INTERPOLATE,
  make_video = MAKE_VIDEO,
  fps = FPS,
  engine = ENGINE
)

cat("\n=== Hecho ===\n")
cat("CSV:     ", res$csv, " (", nrow(res$detections), " filas)\n", sep = "")
cat("Overlays:", res$overlays, "\n")
if (!is.null(res$video) && file.exists(res$video)) {
  cat("Vídeo:   ", res$video, "\n", sep = "")
} else if (isTRUE(MAKE_VIDEO)) {
  cat("Vídeo:   (no generado — ¿ffmpeg instalado?)\n")
}

invisible(res)

# Pipeline fluorescente: detección Python/OpenCV o R nativo, asociación,
# interpolación opcional, overlays y vídeo.
#
# Uso:
#   source("R/utils.R")
#   source("R/run_fluo_video.R")
#   run_fluo_video()

source_if <- function(root, fname) {
  path <- file.path(root, "R", fname)
  if (file.exists(path)) source(path, local = FALSE)
}


save_fluo_overlay <- function(img, players, path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  w <- dim(img)[1]
  h <- dim(img)[2]
  png(path, width = w, height = h, res = 72)
  on.exit(dev.off(), add = TRUE)
  par(mar = c(0, 0, 0, 0))
  plot(img, axes = FALSE)
  if (!is.null(players) && nrow(players)) {
    for (i in seq_len(nrow(players))) {
      if (any(is.na(c(players$x[i], players$y[i], players$w[i], players$h[i],
                      players$cx[i], players$cy[i])))) {
        next
      }
      col <- if (identical(players$source[i], "interpolated")) "#FFFF00" else "#00FF00"
      x0 <- players$x[i]
      y0 <- players$y[i]
      x1 <- x0 + players$w[i]
      y1 <- y0 + players$h[i]
      rect(x0, y0, x1, y1, border = col, lwd = 2)
      points(players$cx[i], players$cy[i], col = col, pch = 16, cex = 0.6)
    }
  }
}


assemble_video_ffmpeg <- function(overlay_dir, out_mp4, fps = 30, pattern = "image_%06d_tracked.png") {
  ffmpeg <- Sys.which("ffmpeg")
  if (!nzchar(ffmpeg)) {
    warning("ffmpeg no encontrado — omitiendo vídeo")
    return(invisible(NULL))
  }
  cmd <- sprintf(
    "%s -y -framerate %s -i %s/%s -c:v libx264 -pix_fmt yuv420p %s",
    shQuote(ffmpeg),
    fps,
    shQuote(normalizePath(overlay_dir)),
    pattern,
    shQuote(normalizePath(out_mp4))
  )
  cat("Vídeo:", cmd, "\n")
  status <- system(cmd)
  if (status != 0) warning("ffmpeg falló (exit ", status, ")")
  else cat("Vídeo guardado:", out_mp4, "\n")
  invisible(out_mp4)
}


detect_via_python <- function(
    root,
    params_json,
    frames_dir,
    out_dir) {
  python <- file.path(root, "python", ".venv", "bin", "python3")
  if (!file.exists(python)) python <- Sys.which("python3")
  py_script <- file.path(root, "python", "run_hsv_batch.py")
  if (!nzchar(python) || !file.exists(python)) {
    stop("python3 no encontrado — activa python/.venv")
  }
  if (!file.exists(py_script)) stop("No existe ", py_script)

  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  safe_params <- file.path(out_dir, "hsv_params.json")
  if (!file.copy(params_json, safe_params, overwrite = TRUE)) {
    stop("No se pudo copiar el JSON HSV a ", safe_params)
  }
  args <- c(
    shQuote(normalizePath(py_script)),
    "--params", shQuote(normalizePath(safe_params)),
    "--frames", shQuote(normalizePath(frames_dir)),
    "--out", shQuote(normalizePath(out_dir)),
    "--fluo-only", "--no-track"
  )
  cmd <- paste(c(shQuote(python), args), collapse = " ")
  cat("Detección HSV (OpenCV):\n ", cmd, "\n\n")
  status <- system(cmd)
  if (status != 0) stop("Detección Python falló (exit ", status, ")")

  csv <- file.path(out_dir, "detections_all.csv")
  if (!file.exists(csv)) stop("No se generó ", csv)
  read.csv(csv, stringsAsFactors = FALSE)
}


csv_to_per_frame <- function(df, frame_names) {
  out <- vector("list", length(frame_names))
  names(out) <- frame_names
  for (fname in frame_names) {
    sub <- df[df$frame == fname, , drop = FALSE]
    if (!nrow(sub)) {
      out[[fname]] <- data.frame()
      next
    }
    out[[fname]] <- data.frame(
      x = as.integer(sub$x),
      y = as.integer(sub$y),
      w = as.integer(sub$w),
      h = as.integer(sub$h),
      cx = as.numeric(sub$cx),
      cy = as.numeric(sub$cy),
      area = as.integer(sub$area),
      team = sub$team,
      klass = sub$klass,
      source = sub$source,
      track_id = if ("track_id" %in% names(sub)) sub$track_id else NA,
      frame = fname,
      stringsAsFactors = FALSE
    )
  }
  out
}


run_fluo_video <- function(
    root = PROJECT_ROOT(),
    params_json = file.path(root, "hsv_tuned_params (6).json"),
    frames_dir = file.path(root, "data/frames/chunk_001_30fps_5s"),
    out_dir = file.path(root, "output/fluo_r"),
    interpolate = NULL,
    max_match_dist = 110,
    fps = 30,
    make_video = TRUE,
    engine = c("python", "r"),
    r_fixed_tracks = TRUE) {
  engine <- match.arg(engine)
  if (is.null(interpolate)) interpolate <- TRUE
  if (!requireNamespace("imager", quietly = TRUE)) {
    stop("Instala imager: install.packages('imager')")
  }

  source_if(root, "detect_fluo_hsv.R")
  source_if(root, "interpolate_tracks.R")

  if (!file.exists(params_json)) stop("No existe JSON HSV: ", params_json)

  frames <- sort(list.files(frames_dir, pattern = "^image_.*\\.jpg$", full.names = TRUE))
  if (!length(frames)) stop("Sin frames en ", frames_dir)
  frame_names <- basename(frames)

  overlay_dir <- file.path(out_dir, "overlays")
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

  cat("Params:", params_json, "\n")
  cat("Frames:", length(frames), "\n")
  cat("Motor detección:", engine, "\n")
  cat("Interpolación:", interpolate, "\n")
  cat("Salida:", out_dir, "\n\n")

  if (engine == "python") {
    raw_dir <- file.path(out_dir, "_detect_raw")
    df <- detect_via_python(root, params_json, frames_dir, raw_dir)
    per_frame <- csv_to_per_frame(df, frame_names)
    counts <- vapply(per_frame, nrow, integer(1))
  } else {
    params <- load_hsv_params(params_json)
    per_frame <- vector("list", length(frames))
    names(per_frame) <- frame_names
    counts <- integer(length(frames))
    for (i in seq_along(frames)) {
      fname <- frame_names[i]
      cat(sprintf("[%3d/%d] %s ... ", i, length(frames), fname))
      img <- imager::load.image(frames[i])
      players <- detect_fluorescent_players(img, params)
      players$frame <- fname
      per_frame[[fname]] <- players
      counts[i] <- nrow(players)
      cat(counts[i], "fluo\n")
    }
    if (isTRUE(r_fixed_tracks) && length(per_frame) && counts[1] > 0) {
      cat(
        "\nFiltro temporal R —", counts[1],
        "tracks fijos del frame 1; no se admiten cajas nuevas.\n"
      )
      per_frame <- restrict_fluo_to_seed_tracks(
        per_frame,
        n_tracks = counts[1],
        max_dist = max_match_dist
      )
      counts <- vapply(per_frame, nrow, integer(1))
    }
  }

  if (isTRUE(interpolate) && length(per_frame) && counts[1] > 0) {
    cat("\nInterpolación R — N tracks =", counts[1], "\n")
    per_frame <- interpolate_fluo_frames(
      per_frame,
      n_tracks = counts[1],
      max_dist = max_match_dist
    )
  }

  all_rows <- list()
  for (i in seq_along(frames)) {
    fname <- frame_names[i]
    stem <- sub("\\.jpg$", "", fname, ignore.case = TRUE)
    img <- imager::load.image(frames[i])
    players <- per_frame[[fname]]
    if (is.null(players)) players <- data.frame()
    save_fluo_overlay(img, players, file.path(overlay_dir, paste0(stem, "_tracked.png")))
    if (nrow(players)) all_rows[[length(all_rows) + 1L]] <- players
  }

  csv_path <- file.path(out_dir, "detections_all.csv")
  combined <- if (length(all_rows)) do.call(rbind, all_rows) else data.frame()
  utils::write.csv(combined, csv_path, row.names = FALSE)

  cat("\nCSV:", csv_path, "—", nrow(combined), "filas\n")
  cat("Overlays:", overlay_dir, "\n")

  video_path <- NULL
  if (isTRUE(make_video)) {
    video_path <- file.path(out_dir, "fluo_detect.mp4")
    assemble_video_ffmpeg(overlay_dir, video_path, fps = fps)
  }

  invisible(list(
    detections = combined,
    csv = csv_path,
    overlays = overlay_dir,
    video = video_path,
    per_frame = per_frame
  ))
}


if (sys.nframe() == 0L) {
  root <- if (exists("PROJECT_ROOT", mode = "function")) PROJECT_ROOT() else getwd()
  if (file.exists(file.path(root, "R", "utils.R"))) {
    source(file.path(root, "R", "utils.R"))
  }
  run_fluo_video(root = root)
}

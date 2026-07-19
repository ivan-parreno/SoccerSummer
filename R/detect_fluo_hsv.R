# Detección fluorescente nativa en R con las mismas reglas que el modo
# Python --fluo-only --no-track:
#   HSV -> césped -> siluetas -> voto fluo/WB -> líneas -> prior de tamaño
#   -> fusiones/limpieza geométrica.
#
# La conversión RGB->HSV se implementa en R y puede diferir por redondeo de
# cv2.cvtColor. El resto de reglas y defaults sí siguen el pipeline Python.

default_fluo_postprocess <- function() {
  list(
    top_band = 0.15,
    grass_dilate = 1L,
    morph_open = 1L,
    morph_open_fluo = 1L,
    morph_close = 9L,
    min_area = 40L,
    min_area_fluo = 40L,
    max_area = 14987L,
    max_aspect = 4.0,
    min_hole_area = 40L,
    min_fluo_ratio = 0.12,
    min_white_ratio = 0.06,
    field_dilate = 5L,
    line_hough_threshold = 60,
    line_min_length = 50L,
    line_thickness = 12L,
    line_aspect_min = 6.0,
    line_overlap_reject = 0.22,
    line_white_ratio = 0.88,
    line_white_area_max = 700L,
    hole_line_aspect_min = 4.0,
    line_exclude_dilate = 2L,
    min_extent = 0.10,
    max_player_w = 95L,
    max_player_h = 130L,
    merge_near_dist = 55,
    merge_near_iou = 0.02,
    merge_edge_gap = 18,
    merge_vertical_gap = 40,
    merge_vertical_x_shift = 22,
    leg_drop_vertical_gap = 36,
    leg_drop_x_shift = 24,
    leg_drop_area_ratio = 0.55,
    size_prior_enabled = TRUE,
    size_prior_a = 0.056,
    size_prior_b = 30.0,
    size_prior_sigma_log = 0.35,
    size_prior_min_score = 0.05,
    hollow_extent_max = 0.16
  )
}

#' Cargar JSON de parámetros HSV calibrados
load_hsv_params <- function(path) {
  if (!requireNamespace("jsonlite", quietly = TRUE)) {
    stop("Instala jsonlite: install.packages('jsonlite')")
  }
  data <- jsonlite::fromJSON(path, simplifyVector = FALSE)
  hsv <- data$hsv_opencv
  post <- default_fluo_postprocess()
  if (!is.null(data$postprocess)) {
    for (key in names(data$postprocess)) post[[key]] <- data$postprocess[[key]]
  }
  list(hsv = hsv, post = post, raw = data)
}


hsv_range_vec <- function(hsv_mat, spec) {
  h <- hsv_mat[, 1]
  s <- hsv_mat[, 2]
  v <- hsv_mat[, 3]
  (h >= spec$h[1] & h <= spec$h[2] &
     s >= spec$s[1] & s <= spec$s[2] &
     v >= spec$v[1] & v <= spec$v[2])
}


#' RGB imager → HSV OpenCV (H 0–179, S/V 0–255). Entrada B,G,R por canal 0–255.
rgb_to_hsv_opencv <- function(r, g, b) {
  r <- pmax(0, pmin(255, r)) / 255
  g <- pmax(0, pmin(255, g)) / 255
  b <- pmax(0, pmin(255, b)) / 255
  mx <- pmax(r, g, b)
  mn <- pmin(r, g, b)
  d <- mx - mn
  v <- mx
  s <- ifelse(mx <= 1e-10, 0, d / (mx + 1e-10))
  h <- numeric(length(r))
  idx <- d > 1e-10
  ri <- r[idx]; gi <- g[idx]; bi <- b[idx]; mxi <- mx[idx]; d_i <- d[idx]
  h[idx] <- ifelse(mxi == ri, (60 * ((gi - bi) / d_i) + 360) %% 360,
            ifelse(mxi == gi, 60 * ((bi - ri) / d_i + 2),
                   60 * ((ri - gi) / d_i + 4)))
  h <- h / 2  # OpenCV H 0–179
  s <- s * 255
  v <- v * 255
  cbind(h = h, s = s, v = v)
}


img_to_hsv_opencv <- function(img) {
  d <- dim(img)
  if (length(d) >= 4 && d[4] >= 3) {
    r <- as.vector(img[, , 1, 1]) * 255
    g <- as.vector(img[, , 1, 2]) * 255
    b <- as.vector(img[, , 1, 3]) * 255
  } else if (length(d) >= 3 && d[3] >= 3) {
    r <- as.vector(img[, , 1, 1]) * 255
    g <- as.vector(img[, , 2, 1]) * 255
    b <- as.vector(img[, , 3, 1]) * 255
  } else {
    gry <- as.vector(imager::grayscale(img)) * 255
    r <- gry
    g <- gry
    b <- gry
  }
  rgb_to_hsv_opencv(r, g, b)
}


mask_from_hsv_img <- function(hsv_mat, spec, w, h) {
  m <- hsv_range_vec(hsv_mat, spec)
  matrix(m, nrow = w, ncol = h)
}


dilate_binary <- function(mat, iterations = 1L) {
  if (iterations <= 0L || !requireNamespace("EBImage", quietly = TRUE)) return(mat)
  out <- mat
  brush <- EBImage::makeBrush(5, shape = "disc")
  for (it in seq_len(iterations)) {
    img <- EBImage::as.Image(out)
    out <- EBImage::dilate(img, brush) > 0
    out <- as.matrix(out)
  }
  out
}


dilate_with_brush <- function(mat, size) {
  size <- max(1L, as.integer(size))
  if (size <= 1L || !requireNamespace("EBImage", quietly = TRUE)) return(mat)
  if (size %% 2L == 0L) size <- size + 1L
  brush <- EBImage::makeBrush(size, shape = "disc")
  as.matrix(EBImage::dilate(EBImage::as.Image(mat), brush) > 0)
}


grass_silhouettes <- function(grass, top_band = 0.15, field_dilate = 3L) {
  w <- nrow(grass)
  h <- ncol(grass)
  not_grass <- !grass
  y_cut <- max(1L, floor(h * top_band))
  if (y_cut < h) not_grass[, seq_len(y_cut)] <- FALSE
  if (field_dilate > 0L && requireNamespace("EBImage", quietly = TRUE)) {
    field <- dilate_binary(grass, field_dilate)
    not_grass <- not_grass & field
  }
  not_grass
}


component_table <- function(mask) {
  lab <- imager::label(imager::as.cimg(mask * 1), high_connectivity = TRUE)
  df <- as.data.frame(lab)
  df <- df[df$value > 0, , drop = FALSE]
  list(label = lab, pixels = df)
}


build_field_line_mask_r <- function(white, grass, post) {
  field <- dilate_binary(grass, as.integer(post$field_dilate %||% 3L))
  white_field <- white & field
  result <- matrix(FALSE, nrow = nrow(white), ncol = ncol(white))
  min_len <- as.integer(post$line_min_length %||% 50L)
  min_aspect <- as.numeric(post$line_aspect_min %||% 6.0)

  elongated_mask <- function(mask) {
    lab <- EBImage::bwlabel(EBImage::Image(mask))
    shape <- EBImage::computeFeatures.shape(lab)
    if (!nrow(shape)) return(matrix(FALSE, nrow(mask), ncol(mask)))
    aspect <- shape[, "s.radius.max"] / pmax(0.5, shape[, "s.radius.min"])
    length_est <- 2 * shape[, "s.radius.max"]
    ids <- which(aspect >= min_aspect & length_est >= min_len)
    if (!length(ids)) return(matrix(FALSE, nrow(mask), ncol(mask)))
    matrix(as.integer(lab) %in% ids, nrow = nrow(mask), ncol = ncol(mask))
  }

  # Componentes blancos alargados (segundo bloque de la máscara Python).
  # La supresión Hough de paneles fragmentados se completa más abajo sobre
  # los centroides candidatos, evitando la distinta escala de votos de imager.
  result <- result | elongated_mask(white_field)

  # Igual que Python: dilatación final con line_thickness.
  dilate_with_brush(result, as.integer(post$line_thickness %||% 12L))
}


classify_fluo_hole <- function(fluo_ratio, white_ratio, black_ratio, post) {
  min_fluo <- as.numeric(post$min_fluo_ratio %||% 0.12)
  min_white <- as.numeric(post$min_white_ratio %||% 0.06)
  wb_ratio <- max(white_ratio, white_ratio * 0.6 + black_ratio * 0.4)
  if (fluo_ratio >= min_fluo && fluo_ratio >= wb_ratio) return("fluorescent")
  if (wb_ratio >= min_white && wb_ratio > fluo_ratio) return("white_black")
  if (fluo_ratio >= min_fluo) return("fluorescent")
  if (wb_ratio >= min_white) return("white_black")
  NA_character_
}


player_size_score_r <- function(cy, h, post) {
  if (!isTRUE(post$size_prior_enabled %||% TRUE)) return(1)
  a <- as.numeric(post$size_prior_a %||% 0.056)
  b <- as.numeric(post$size_prior_b %||% 30.0)
  sigma <- max(0.05, as.numeric(post$size_prior_sigma_log %||% 0.35))
  expected_h <- max(10, a * cy + b)
  exp(-0.5 * (log(max(1, h) / expected_h) / sigma)^2)
}


passes_field_boundaries_r <- function(det, h_img, post, raw) {
  boundaries <- raw$field_boundary_lines
  side <- function(px, py, line) {
    (line$x2 - line$x1) * (py - line$y1) -
      (line$y2 - line$y1) * (px - line$x1)
  }
  if (!is.null(boundaries)) {
    signs <- boundaries$signs %||% list()
    if (!is.null(boundaries$top)) {
      line <- boundaries$top
      sign <- as.numeric(signs$top %||% 1)
      corners <- rbind(
        c(det$x, det$y), c(det$x + det$w, det$y),
        c(det$x, det$y + det$h), c(det$x + det$w, det$y + det$h)
      )
      wrong <- apply(corners, 1, function(pt) sign * side(pt[1], pt[2], line) < 0)
      if (all(wrong)) return(FALSE)
    }
    if (!is.null(boundaries$bottom)) {
      line <- boundaries$bottom
      sign <- as.numeric(signs$bottom %||% 1)
      if (sign * side(det$cx, det$cy, line) < 0) return(FALSE)
    }
  } else {
    if (!is.null(post$line_exclude_top)) {
      if (det$y + det$h <= as.numeric(post$line_exclude_top) * h_img) return(FALSE)
    }
    if (!is.null(post$line_exclude_bottom)) {
      lim <- as.numeric(post$line_exclude_bottom) * h_img
      if (det$cy >= lim || det$y >= lim) return(FALSE)
    }
  }
  TRUE
}


holes_to_players <- function(
    silhouettes,
    fluo_mask,
    white_mask,
    black_mask,
    line_mask,
    post,
    raw = list()) {
  min_area <- as.integer(post$min_hole_area %||% post$min_area %||% 40L)
  max_area <- as.integer(post$max_area %||% 15000L)
  max_aspect <- as.numeric(post$max_aspect %||% 4.0)
  max_pw <- as.integer(post$max_player_w %||% 95L)
  max_ph <- as.integer(post$max_player_h %||% 130L)

  comps <- component_table(silhouettes)
  df <- comps$pixels
  if (!nrow(df)) return(data.frame())

  h <- ncol(silhouettes)
  rows <- list()
  for (lbl in unique(df$value)) {
    part <- df[df$value == lbl, , drop = FALSE]
    area <- nrow(part)
    if (area < min_area || area > max_area) next
    xs <- part$x
    ys <- part$y
    x0 <- min(xs); x1 <- max(xs)
    y0 <- min(ys); y1 <- max(ys)
    bw <- x1 - x0 + 1
    bh <- y1 - y0 + 1
    aspect <- max(bw, bh) / max(1, min(bw, bh))
    if (aspect > max_aspect) next

    idx <- cbind(xs, ys)
    fluo_hits <- sum(fluo_mask[cbind(xs, ys)])
    fluo_ratio <- fluo_hits / max(1, area)
    white_ratio <- sum(white_mask[idx]) / max(1, area)
    black_ratio <- sum(black_mask[idx]) / max(1, area)
    team <- classify_fluo_hole(fluo_ratio, white_ratio, black_ratio, post)
    if (is.na(team) || team != "fluorescent") next

    line_overlap <- if (is.null(line_mask)) 0 else sum(line_mask[idx]) / max(1, area)
    if (aspect >= as.numeric(post$hole_line_aspect_min %||% 4.0) &&
        max(bw, bh) >= as.integer((post$line_min_length %||% 50) * 0.75)) next
    # La máscara de componentes R es más ancha que HoughLinesP; se conserva
    # el umbral JSON como base, pero se exige solape dominante para no borrar
    # jugadores que pisan una línea del campo.
    line_reject <- max(as.numeric(post$line_overlap_reject %||% 0.22), 0.75)
    if (line_overlap >= line_reject) next
    if (white_ratio >= as.numeric(post$line_white_ratio %||% 0.88) &&
        aspect >= as.numeric(post$hole_line_aspect_min %||% 4.0)) next

    cx <- mean(xs)
    cy <- mean(ys)
    size_score <- player_size_score_r(cy, bh, post)
    if (size_score < as.numeric(post$size_prior_min_score %||% 0.05)) next

    det <- data.frame(
      x = as.integer(x0), y = as.integer(y0),
      w = as.integer(bw), h = as.integer(bh),
      cx = cx, cy = cy, area = as.integer(area),
      fluo_ratio = round(fluo_ratio, 3),
      white_ratio = round(white_ratio, 3),
      black_ratio = round(black_ratio, 3),
      line_overlap = round(line_overlap, 3),
      extent = round(area / max(1, bw * bh), 3),
      player_size_score = round(size_score, 3),
      team = "fluorescent", klass = "player", source = "auto",
      stringsAsFactors = FALSE
    )
    if (!passes_field_boundaries_r(det[1, ], h, post, raw)) next
    rows[[length(rows) + 1L]] <- det
  }
  if (!length(rows)) return(data.frame())
  out <- do.call(rbind, rows)
  out <- suppress_aligned_candidates_r(out, post)
  postprocess_fluo_detections_r(out, silhouettes, post)
}


bbox_area <- function(d) as.numeric(d$area %||% (d$w * d$h))


suppress_aligned_candidates_r <- function(dets, post) {
  if (nrow(dets) < 5) return(dets)
  min_len <- as.numeric(post$line_min_length %||% 50)
  tolerance <- max(4, as.numeric(post$line_thickness %||% 12))
  drop <- rep(FALSE, nrow(dets))

  for (i in seq_len(nrow(dets) - 1L)) {
    for (j in seq.int(i + 1L, nrow(dets))) {
      x1 <- dets$cx[i]; y1 <- dets$cy[i]
      x2 <- dets$cx[j]; y2 <- dets$cy[j]
      vx <- x2 - x1; vy <- y2 - y1
      span <- sqrt(vx^2 + vy^2)
      if (span < min_len) next
      dist <- abs(vy * dets$cx - vx * dets$cy + x2 * y1 - y2 * x1) / span
      inliers <- which(dist <= tolerance)
      if (length(inliers) < 5) next

      # Letras/paneles alineados pasan el prior por poco, pero como conjunto
      # tienen tamaño muy inferior al esperado. Los jugadores reales no
      # forman normalmente cinco blobs pequeños sobre una misma recta.
      if (median(dets$player_size_score[inliers], na.rm = TRUE) < 0.30) {
        weak <- inliers[dets$player_size_score[inliers] < 0.25]
        drop[weak] <- TRUE
      }
    }
  }
  dets[!drop, , drop = FALSE]
}


bbox_iou_r <- function(a, b) {
  x1 <- max(a$x, b$x); y1 <- max(a$y, b$y)
  x2 <- min(a$x + a$w, b$x + b$w); y2 <- min(a$y + a$h, b$y + b$h)
  inter <- max(0, x2 - x1) * max(0, y2 - y1)
  inter / max(1, a$w * a$h + b$w * b$h - inter)
}


edge_gap_r <- function(a, b) {
  dx <- max(0, max(a$x, b$x) - min(a$x + a$w, b$x + b$w))
  dy <- max(0, max(a$y, b$y) - min(a$y + a$h, b$y + b$h))
  sqrt(dx^2 + dy^2)
}


x_overlap_frac_r <- function(a, b) {
  overlap <- max(0, min(a$x + a$w, b$x + b$w) - max(a$x, b$x))
  overlap / max(1, min(a$w, b$w))
}


union_and_clip_r <- function(group, holes) {
  x0 <- floor(min(vapply(group, function(d) d$x, numeric(1))))
  y0 <- floor(min(vapply(group, function(d) d$y, numeric(1))))
  x1 <- ceiling(max(vapply(group, function(d) d$x + d$w, numeric(1))))
  y1 <- ceiling(max(vapply(group, function(d) d$y + d$h, numeric(1))))
  xs <- seq.int(max(1, x0), min(nrow(holes), x1))
  ys <- seq.int(max(1, y0), min(ncol(holes), y1))
  pts <- which(holes[xs, ys, drop = FALSE], arr.ind = TRUE)
  if (!nrow(pts)) return(group[[1]])
  px <- xs[pts[, 1]]; py <- ys[pts[, 2]]
  out <- group[[which.max(vapply(group, bbox_area, numeric(1)))]]
  out$x <- min(px); out$y <- min(py)
  out$w <- max(px) - min(px) + 1
  out$h <- max(py) - min(py) + 1
  out$cx <- mean(px); out$cy <- mean(py)
  out$area <- length(px)
  out$extent <- round(out$area / max(1, out$w * out$h), 3)
  out
}


merge_greedy_r <- function(dets, holes, should_merge, max_w, max_h) {
  if (nrow(dets) < 2) return(dets)
  groups <- lapply(seq_len(nrow(dets)), function(i) i)
  changed <- TRUE
  while (changed) {
    changed <- FALSE
    if (length(groups) < 2) break
    for (i in seq_len(length(groups) - 1L)) {
      for (j in seq.int(i + 1L, length(groups))) {
        a <- union_and_clip_r(lapply(groups[[i]], function(k) dets[k, ]), holes)
        b <- union_and_clip_r(lapply(groups[[j]], function(k) dets[k, ]), holes)
        if (!should_merge(a, b)) next
        merged <- union_and_clip_r(
          lapply(c(groups[[i]], groups[[j]]), function(k) dets[k, ]), holes
        )
        if (merged$w > max_w || merged$h > max_h) next
        groups[[i]] <- c(groups[[i]], groups[[j]])
        groups <- groups[-j]
        changed <- TRUE
        break
      }
      if (changed) break
    }
  }
  do.call(rbind, lapply(groups, function(g) {
    union_and_clip_r(lapply(g, function(k) dets[k, ]), holes)
  }))
}


postprocess_fluo_detections_r <- function(dets, holes, post) {
  if (!nrow(dets)) return(dets)
  max_w <- as.integer(post$max_player_w %||% 95L)
  max_h <- as.integer(post$max_player_h %||% 130L)

  stacked <- function(a, b) {
    top <- if (a$cy <= b$cy) a else b
    bottom <- if (a$cy <= b$cy) b else a
    gap <- bottom$y - (top$y + top$h)
    if (gap > as.numeric(post$merge_vertical_gap %||% 40)) return(FALSE)
    if (x_overlap_frac_r(top, bottom) < 0.28 &&
        abs(top$cx - bottom$cx) > as.numeric(post$merge_vertical_x_shift %||% 22)) {
      return(FALSE)
    }
    bbox_area(bottom) <= bbox_area(top) * 1.15
  }
  dets <- merge_greedy_r(dets, holes, stacked, max_w, max_h)

  nearby <- function(a, b) {
    dist <- sqrt((a$cx - b$cx)^2 + (a$cy - b$cy)^2)
    dist <= as.numeric(post$merge_near_dist %||% 55) ||
      bbox_iou_r(a, b) >= as.numeric(post$merge_near_iou %||% 0.02) ||
      edge_gap_r(a, b) <= as.numeric(post$merge_edge_gap %||% 18)
  }
  dets <- merge_greedy_r(dets, holes, nearby, max_w, max_h)
  if (!nrow(dets)) return(dets)

  # Descarta fragmentos pequeños de piernas bajo una caja superior.
  drop <- rep(FALSE, nrow(dets))
  ord <- order(-vapply(seq_len(nrow(dets)), function(i) bbox_area(dets[i, ]), numeric(1)))
  for (ii in ord) {
    for (jj in seq_len(nrow(dets))) {
      if (ii == jj || drop[jj]) next
      upper <- dets[ii, ]; lower <- dets[jj, ]
      if (bbox_area(lower) >= bbox_area(upper) *
          as.numeric(post$leg_drop_area_ratio %||% 0.55)) next
      if (lower$cy <= upper$cy) next
      if (lower$y - (upper$y + upper$h) >
          as.numeric(post$leg_drop_vertical_gap %||% 36)) next
      if (x_overlap_frac_r(upper, lower) < 0.25 &&
          abs(upper$cx - lower$cx) >
          as.numeric(post$leg_drop_x_shift %||% 24)) next
      drop[jj] <- TRUE
    }
  }
  dets <- dets[!drop, , drop = FALSE]
  if (!nrow(dets)) return(dets)

  # Equivalente de drop_hollow_overlaps.
  hollow_max <- as.numeric(post$hollow_extent_max %||% 0.16)
  keep <- rep(TRUE, nrow(dets))
  for (i in seq_len(nrow(dets))) {
    if (dets$extent[i] >= hollow_max) next
    for (j in seq_len(nrow(dets))) {
      if (i == j || dets$extent[j] < hollow_max) next
      if (bbox_iou_r(dets[i, ], dets[j, ]) > 0) {
        keep[i] <- FALSE
        break
      }
    }
  }
  dets <- dets[keep, , drop = FALSE]
  dets[dets$area >= as.integer(post$min_hole_area %||% 40L), , drop = FALSE]
}


#' Detecta jugadores fluorescentes en un frame imager
detect_fluorescent_players <- function(img, params) {
  hsv_spec <- params$hsv
  post <- params$post
  w <- dim(img)[1]
  h <- dim(img)[2]
  hsv_mat <- img_to_hsv_opencv(img)

  grass <- mask_from_hsv_img(hsv_mat, hsv_spec$grass_dark, w, h) |
    mask_from_hsv_img(hsv_mat, hsv_spec$grass_light, w, h)
  fluo <- mask_from_hsv_img(hsv_mat, hsv_spec$fluorescent, w, h)
  white <- mask_from_hsv_img(hsv_mat, hsv_spec$white, w, h)
  black <- mask_from_hsv_img(hsv_mat, hsv_spec$black, w, h)

  top_band <- as.numeric(post$top_band %||% 0.15)
  field_dilate <- as.integer(post$field_dilate %||% post$grass_dilate %||% 3L)
  silhouettes <- grass_silhouettes(grass, top_band, field_dilate)
  line_mask <- build_field_line_mask_r(white, grass, post)

  holes_to_players(
    silhouettes, fluo, white, black, line_mask, post, params$raw
  )
}


`%||%` <- function(a, b) if (is.null(a)) b else a

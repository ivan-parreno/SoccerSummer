# Interpolación lineal entre detecciones reales (N tracks fijos desde frame 1)
#
# Ejemplo: detectado en frame 3 (A) y frame 6 (B)
#   → frames 4 y 5 = posiciones intermedias A→B (amarillo)
#   → NO se copia A; NO se usa el frame 1 salvo que sea un extremo del hueco
#
# Sin match y sin otro hit posterior: no hay caja (no hold infinito).

pairwise_euclid <- function(a_xy, b_xy) {
  a_xy <- as.matrix(a_xy)
  b_xy <- as.matrix(b_xy)
  n <- nrow(a_xy)
  m <- nrow(b_xy)
  dmat <- matrix(Inf, nrow = n, ncol = m)
  if (!n || !m) return(dmat)
  for (i in seq_len(n)) {
    dmat[i, ] <- sqrt((b_xy[, 1] - a_xy[i, 1])^2 + (b_xy[, 2] - a_xy[i, 2])^2)
  }
  dmat
}


match_frames_greedy <- function(prev, curr, max_dist = 110) {
  if (!nrow(prev) || !nrow(curr)) {
    return(list(
      pairs = data.frame(prev_i = integer(), curr_i = integer()),
      unmatched_prev = seq_len(nrow(prev)),
      unmatched_curr = seq_len(nrow(curr))
    ))
  }
  dmat <- pairwise_euclid(
    cbind(as.numeric(prev$cx), as.numeric(prev$cy)),
    cbind(as.numeric(curr$cx), as.numeric(curr$cy))
  )
  dmat[dmat > max_dist] <- Inf
  pairs <- data.frame(prev_i = integer(), curr_i = integer())
  used_p <- rep(FALSE, nrow(prev))
  used_c <- rep(FALSE, nrow(curr))
  idx <- which(is.finite(dmat), arr.ind = TRUE)
  if (!nrow(idx)) {
    return(list(
      pairs = pairs,
      unmatched_prev = which(!used_p),
      unmatched_curr = which(!used_c)
    ))
  }
  ord <- order(dmat[idx])
  for (k in ord) {
    pi <- idx[k, 1]
    ci <- idx[k, 2]
    if (used_p[pi] || used_c[ci]) next
    pairs <- rbind(pairs, data.frame(prev_i = pi, curr_i = ci))
    used_p[pi] <- TRUE
    used_c[ci] <- TRUE
  }
  list(
    pairs = pairs,
    unmatched_prev = which(!used_p),
    unmatched_curr = which(!used_c)
  )
}


#' Conserva únicamente los tracks sembrados en el primer frame.
#' No interpola y no admite detecciones nuevas: si un track no tiene match,
#' no se dibuja en ese frame, aunque su última posición se conserva para
#' intentar recuperarlo después.
restrict_fluo_to_seed_tracks <- function(
    per_frame,
    n_tracks = NULL,
    max_dist = 110) {
  if (!length(per_frame)) return(per_frame)
  frame_names <- names(per_frame)
  first <- per_frame[[1]]
  if (is.null(n_tracks)) n_tracks <- nrow(first)
  if (is.null(first) || !nrow(first) || n_tracks < 1) return(per_frame)

  first <- first[order(-first$area), , drop = FALSE]
  first <- utils::head(first, n_tracks)
  first$track_id <- seq_len(nrow(first))
  first$frame_idx <- 1L
  first$detected <- TRUE
  first$source <- "auto"
  first$frame <- frame_names[1]

  last_known <- first
  out <- vector("list", length(per_frame))
  out[[1]] <- first

  for (fi in 2:length(per_frame)) {
    curr <- per_frame[[fi]]
    if (is.null(curr)) curr <- data.frame()
    m <- match_frames_greedy(last_known, curr, max_dist = max_dist)
    matched <- list()

    if (nrow(m$pairs)) {
      for (k in seq_len(nrow(m$pairs))) {
        pi <- m$pairs$prev_i[k]
        ci <- m$pairs$curr_i[k]
        det <- curr[ci, , drop = FALSE]
        det$track_id <- last_known$track_id[pi]
        det$frame_idx <- as.integer(fi)
        det$detected <- TRUE
        det$source <- "auto"
        det$frame <- frame_names[fi]
        matched[[length(matched) + 1L]] <- det

        for (col in intersect(names(last_known), names(det))) {
          last_known[[col]][pi] <- det[[col]][1]
        }
      }
    }
    out[[fi]] <- if (length(matched)) do.call(rbind, matched) else data.frame()
  }
  names(out) <- frame_names
  out
}


#' Interpolación lineal solo entre hits; sin extrapolar fuera del rango.
fill_track_gaps <- function(track_df) {
  track_df <- track_df[order(track_df$frame_idx), , drop = FALSE]
  if (!nrow(track_df)) return(track_df)

  known <- which(
    !is.na(track_df$cx) & !is.na(track_df$cy) &
      !is.na(track_df$detected) & track_df$detected
  )

  if (length(known) == 0) {
    return(track_df[FALSE, , drop = FALSE])
  }

  # Un solo hit: no inventar trayectoria
  if (length(known) == 1) {
    out <- track_df[known, , drop = FALSE]
    out$source <- "auto"
    return(out)
  }

  for (col in c("cx", "cy", "w", "h")) {
    track_df[[col]] <- stats::approx(
      track_df$frame_idx[known],
      as.numeric(track_df[[col]][known]),
      xout = track_df$frame_idx,
      rule = 1
    )$y
  }

  ok <- !is.na(track_df$cx) & !is.na(track_df$cy) &
    !is.na(track_df$w) & !is.na(track_df$h)
  track_df <- track_df[ok, , drop = FALSE]
  if (!nrow(track_df)) return(track_df)

  track_df$x <- track_df$cx - track_df$w / 2
  track_df$y <- track_df$cy - track_df$h / 2
  track_df$area <- as.integer(track_df$w * track_df$h)
  track_df$source <- ifelse(
    is.na(track_df$detected) | !track_df$detected,
    "interpolated",
    ifelse(is.na(track_df$source) | track_df$source == "", "auto", track_df$source)
  )
  track_df
}


#' Lista de data.frames por frame → tracks con interpolación lineal A→B
interpolate_fluo_frames <- function(
    per_frame,
    n_tracks = NULL,
    max_dist = 110) {
  if (!length(per_frame)) return(per_frame)
  frame_names <- names(per_frame)

  first <- per_frame[[1]]
  if (is.null(n_tracks)) n_tracks <- nrow(first)
  if (n_tracks < 1) return(per_frame)

  first <- first[order(-first$area), , drop = FALSE]
  first <- utils::head(first, n_tracks)
  first$track_id <- seq_len(nrow(first))
  first$frame_idx <- 1L
  first$detected <- TRUE
  first$source <- if ("source" %in% names(first)) first$source else "auto"
  first$frame <- frame_names[1]

  # last_known: última detección real (para matching). timeline: NA si no hay match.
  last_known <- first
  timeline <- vector("list", length(per_frame))
  timeline[[1]] <- first

  geom_cols <- c("cx", "cy", "w", "h", "x", "y", "area", "fluo_ratio")

  for (fi in 2:length(per_frame)) {
    curr <- per_frame[[fi]]
    if (is.null(curr)) curr <- data.frame()

    m <- match_frames_greedy(last_known, curr, max_dist = max_dist)

    next_row <- last_known
    next_row$detected <- FALSE
    next_row$source <- "interpolated"
    for (col in intersect(geom_cols, names(next_row))) {
      next_row[[col]] <- NA_real_
    }

    if (nrow(m$pairs)) {
      for (k in seq_len(nrow(m$pairs))) {
        pi <- m$pairs$prev_i[k]
        ci <- m$pairs$curr_i[k]
        for (col in intersect(geom_cols, names(curr))) {
          next_row[[col]][pi] <- curr[[col]][ci]
          last_known[[col]][pi] <- curr[[col]][ci]
        }
        next_row$detected[pi] <- TRUE
        next_row$source[pi] <- "auto"
      }
    }

    next_row$frame <- frame_names[fi]
    next_row$frame_idx <- as.integer(fi)
    last_known$frame <- frame_names[fi]
    last_known$frame_idx <- as.integer(fi)
    # track_id se conserva en next_row / last_known
    timeline[[fi]] <- next_row
  }

  all <- do.call(rbind, timeline)
  tracks <- split(all, all$track_id)
  filled <- lapply(tracks, fill_track_gaps)
  smooth <- if (length(filled)) do.call(rbind, filled) else data.frame()

  out <- vector("list", length(per_frame))
  for (fi in seq_along(frame_names)) {
    fname <- frame_names[fi]
    if (!nrow(smooth)) {
      out[[fi]] <- data.frame()
    } else {
      sub <- smooth[smooth$frame_idx == fi, , drop = FALSE]
      if (nrow(sub)) sub$frame <- fname
      out[[fi]] <- sub
    }
  }
  names(out) <- frame_names
  out
}

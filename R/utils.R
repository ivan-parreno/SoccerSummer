# Utilidades compartidas por el pipeline fluorescente.

PROJECT_ROOT <- function() {
  configured <- Sys.getenv("SOCCEWR_ROOT", unset = "")
  if (nzchar(configured) && dir.exists(configured)) {
    return(normalizePath(configured))
  }

  wd <- normalizePath(getwd(), mustWork = FALSE)
  candidates <- unique(c(wd, dirname(wd)))
  for (root in candidates) {
    if (file.exists(file.path(root, "hsv_tuned_params (6).json")) &&
        dir.exists(file.path(root, "R")) &&
        dir.exists(file.path(root, "python"))) {
      return(normalizePath(root))
    }
  }
  stop(
    "No se encuentra la raíz de Soccewr. Ejecuta desde el proyecto o define ",
    "SOCCEWR_ROOT."
  )
}

# Instalación de dependencias del pipeline fluorescente

required_packages <- c(
  "imager",
  "EBImage",
  "jsonlite"
)

install_if_missing <- function(pkgs) {
  missing <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly = TRUE)]
  if (length(missing)) {
    cat("Instalando:", paste(missing, collapse = ", "), "\n")
    install.packages(missing, repos = "https://cloud.r-project.org")
  }
  invisible(pkgs)
}

setup_soccewr <- function(install = TRUE) {
  if (install) install_if_missing(required_packages)
  for (pkg in required_packages) {
    if (!requireNamespace(pkg, quietly = TRUE)) {
      stop("Paquete requerido no disponible: ", pkg)
    }
  }
  cat("Dependencias OK:", paste(required_packages, collapse = ", "), "\n")
  invisible(required_packages)
}

if (sys.nframe() == 0L) {
  setup_soccewr(install = TRUE)
}

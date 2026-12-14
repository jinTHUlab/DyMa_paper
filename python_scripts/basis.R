# Regenerate the orthonormal cubic B-splines on the equally spaced study grids.
# Run from the root of the reproduction archive.
suppressPackageStartupMessages(library(orthogonalsplinebasis))
knots <- expand.knots(seq(0, 1, length.out = 5), order = 4)
basis <- OBasis(knots, order = 4)
rows <- lapply(c(22, 25, 54, 59, 63, 64), function(n) {
    grid <- (0:(n - 1)) * (1 / (n - 1))
    grid[n] <- 1
    cbind(n, grid, evaluate(basis, grid))
})
values <- do.call(rbind, rows)
lines <- apply(values, 1, function(x) paste(sprintf("%.17g", x), collapse = ","))
writeLines(c("size,t,phi1,phi2,phi3,phi4,phi5,phi6,phi7", lines), "cfgs/cubic_basis.csv")

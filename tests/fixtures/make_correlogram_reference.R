# Moran's I per distance class with spdep, for tests/test_correlogram.py
# Rscript tests/fixtures/make_correlogram_reference.R
suppressMessages(library(spdep))
d <- read.csv("tests/fixtures/correlogram_input.csv")
xy <- as.matrix(d[, c("x", "y")])
n_bins <- 10
max_dist <- 0.5 * max(dist(xy))
edges <- seq(0, max_dist, length.out = n_bins + 1)
edges[1] <- 1e-12
I <- npairs <- numeric(n_bins)
for (k in seq_len(n_bins)) {
  nb <- dnearneigh(xy, edges[k], edges[k + 1])
  lw <- nb2listw(nb, style = "B", zero.policy = TRUE)
  I[k] <- moran(d$r, lw, nrow(d), Szero(lw), zero.policy = TRUE)$I
  npairs[k] <- sum(card(nb)) / 2
}
writeLines(sprintf('{"spdep": "%s", "n_bins": %d, "moran_i": [%s], "n_pairs": [%s]}',
                   packageVersion("spdep"), n_bins,
                   paste(sprintf("%.10f", I), collapse = ", "),
                   paste(npairs, collapse = ", ")),
           "tests/fixtures/correlogram_reference.json")

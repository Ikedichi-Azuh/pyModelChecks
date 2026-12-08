# Reference values for pymodelchecks.vif: car::vif on fixtures/vif_data.csv.
# Run from tests/fixtures:  Rscript make_vif_reference.R
library(car); library(jsonlite)
d <- read.csv("vif_data.csv"); d$g <- factor(d$g)
tab <- function(v) {
  if (is.matrix(v)) list(term = rownames(v), GVIF = unname(v[, 1]), Df = unname(v[, 2]), adj = unname(v[, 3]))
  else list(term = names(v), GVIF = unname(v), Df = rep(1, length(v)), adj = unname(sqrt(v)))
}
out <- list(
  lm_numeric = tab(vif(lm(y ~ x1 + x2 + x3, d))),
  lm_factor  = tab(vif(lm(y ~ x1 + x2 + x3 + g, d))),
  pois_factor = tab(vif(glm(count ~ x1 + x2 + x3 + g, family = poisson, d)))
)
write_json(out, "vif_reference.json", digits = 12, auto_unbox = FALSE)

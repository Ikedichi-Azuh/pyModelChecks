# Reference values from R for tests/test_r_reference.py.
# Run from the repository root:  Rscript tests/fixtures/make_r_reference.R
# Needs R (stats) and gstat. Writes tests/fixtures/r_reference.json.
suppressMessages({library(gstat); library(sp)})
d <- read.csv("tests/fixtures/r_data.csv")
d$g <- factor(d$g)
out <- list(R_version = R.version.string,
            gstat_version = as.character(packageVersion("gstat")))
diag_of <- function(f) list(hat = unname(hatvalues(f)), rstandard = unname(rstandard(f)),
                            rstudent = unname(rstudent(f)), cooks = unname(cooks.distance(f)))
lmfit <- lm(y ~ x + z + g, data = d)
out$lm <- diag_of(lmfit)
out$poisson <- diag_of(glm(count ~ x, family = poisson, data = d))
out$gamma_log <- diag_of(glm(pos ~ x, family = Gamma(link = "log"), data = d))
r <- unname(rstandard(lmfit))
out$acf <- as.numeric(acf(r, lag.max = 20, plot = FALSE)$acf)
out$pacf <- as.numeric(pacf(r, lag.max = 20, plot = FALSE)$acf)
# variogram of the lm residuals, 12 bins up to distance 6
s <- data.frame(res = unname(residuals(lmfit)), lon = d$lon, lat = d$lat)
coordinates(s) <- ~ lon + lat
v <- variogram(res ~ 1, s, cutoff = 6, width = 0.5)
out$variogram <- list(np = v$np, dist = v$dist, gamma = v$gamma)
for (m in c("Sph", "Exp")) {
  fv <- fit.variogram(v, vgm(var(s$res), m, 2, 0.1), fit.method = 1)
  out[[paste0("fit_", m)]] <- list(nugget = fv$psill[1], psill = fv$psill[2],
                                   range = fv$range[2])
}
writeLines(jsonlite::toJSON(out, digits = 12, auto_unbox = TRUE),
           "tests/fixtures/r_reference.json")

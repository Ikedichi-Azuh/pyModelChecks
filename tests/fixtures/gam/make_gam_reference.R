# mgcv reference for GAM leverage, standardized residuals and Cook's distance.
# The penalized problem is the one pyGAM solved (gam_data.csv, fitted with
# s(0, n_splines=10) + s(1, n_splines=10)): its model matrix B and penalty
# matrix P (lambda included) are given to mgcv through paraPen with sp = 1.
suppressPackageStartupMessages({library(mgcv); library(jsonlite); library(performance)})
d <- read.csv("gam_data.csv")
out <- list()
for (nm in c("gauss", "pois")) {
  B <- as.matrix(read.csv(paste0("B_", nm, ".csv"), header = FALSE))
  P <- as.matrix(read.csv(paste0("P_", nm, ".csv"), header = FALSE))
  P <- (P + t(P)) / 2
  dimnames(P) <- NULL; colnames(B) <- NULL
  y <- d[[paste0("y_", nm)]]
  fam <- if (nm == "gauss") gaussian() else poisson()
  m <- gam(y ~ B - 1, family = fam, paraPen = list(B = list(P, sp = 1)))
  h <- influence(m)
  sig2 <- m$sig2
  out[[nm]] <- list(
    coef = unname(coef(m)), hat = unname(h), edf = sum(m$edf), scale = sig2,
    cooks = unname(cooks.distance(m)),
    std_dev = unname(residuals(m, type = "deviance") / sqrt(sig2 * (1 - h))),
    std_pearson = unname(residuals(m, type = "pearson") / sqrt(sig2 * (1 - h))),
    performance = as.list(as.data.frame(model_performance(m, verbose = FALSE))))
}
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE), "gam_reference.json")

# statsmodels GLMGam: Poisson, y_pois ~ z + BSplines(x, df=8, degree=3), alpha=20.
# X_glmgam.csv is its exog and S_glmgam.csv its penalty matrix (alpha
# included). statsmodels maximizes loglik - b'Sb, mgcv minimizes
# deviance + sp * b'Sb = -2 loglik + sp * b'Sb, so sp = 2.
X <- as.matrix(read.csv("X_glmgam.csv", header = FALSE)); colnames(X) <- NULL
S <- as.matrix(read.csv("S_glmgam.csv", header = FALSE)); S <- (S + t(S)) / 2; dimnames(S) <- NULL
m <- gam(d$y_pois ~ X - 1, family = poisson(), paraPen = list(X = list(S, sp = 2)))
h <- influence(m)
out$glmgam <- list(coef = unname(coef(m)), hat = unname(h), edf = sum(m$edf),
  cooks = unname(cooks.distance(m)),
  std_dev = unname(residuals(m, type = "deviance") / sqrt(1 - h)),
  performance = as.list(as.data.frame(model_performance(m, verbose = FALSE))))
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE), "gam_reference.json")

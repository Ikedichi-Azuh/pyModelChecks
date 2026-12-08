# Reference values for model_tests, influence_measures, partial residuals,
# added-variable plots, condition indices, the runs test and the Hosmer-Lemeshow test.
# Run from tests/fixtures:  Rscript make_extra_reference.R
suppressMessages({library(lmtest); library(car); library(jsonlite); library(tseries); library(nlme)})
d <- read.csv("extra_data.csv"); d$g <- factor(d$g)
s80 <- d[1:80, ]
tst <- function(t) list(statistic = unname(t$statistic), p = t$p.value)
tests_for <- function(dd) {
  f <- lm(y ~ x + z, dd)
  list(bp = tst(bptest(f)),
       white = tst(bptest(f, ~ x * z + I(x^2) + I(z^2), data = dd)),
       gq = tst(gqtest(f, order.by = ~x, data = dd)),
       reset = tst(resettest(f)),
       shapiro = tst(shapiro.test(resid(f))),
       dw = tst(dwtest(f)),
       bg2 = tst(bgtest(f, order = 2)),
       lb = tst(Box.test(resid(f), lag = 5, type = "Ljung-Box")),
       runs = tst(runs.test(factor(sign(resid(f)[resid(f) != 0])))))
}
infl <- function(f) {
  im <- influence.measures(f)
  list(values = unname(im$infmat), inf = unname(im$is.inf))
}
X <- model.matrix(lm(y ~ x + z, d)); Xs <- sweep(X, 2, sqrt(colSums(X^2)), "/"); sv <- svd(Xs)
phi <- t(t(sv$v^2) / sv$d^2)
fb <- glm(yb ~ x + z, binomial, d); yh <- fitted(fb)
cy <- cut(yh, breaks = quantile(yh, seq(0, 1, 0.1)), include.lowest = TRUE)
o <- xtabs(cbind(1 - d$yb, d$yb) ~ cy); e <- xtabs(cbind(1 - yh, yh) ~ cy)
fl <- lm(y ~ x + z + g, d); fp <- glm(count ~ x + z, poisson, d)
av <- avPlots(fl)
dev.off()
# lmtest on an explicitly transformed model: WLS (rows times sqrt(w)) and
# GLS with a fixed AR(1) correlation (rows times L^-1, L the lower Cholesky
# factor of the correlation matrix, so the residuals are nlme's normalized ones)
tests_transformed <- function(ys, X) {
  sw <- X[, 1]; xs <- X[, 2]; zs <- X[, 3]
  ft <- lm(ys ~ 0 + sw + xs + zs)
  list(bp = tst(bptest(ft, ~ sw + xs + zs)),
       white = tst(bptest(ft, ~ (sw + xs + zs)^2 + I(sw^2) + I(xs^2) + I(zs^2))),
       reset = tst(resettest(ft)),
       shapiro = tst(shapiro.test(resid(ft))),
       dw = tst(dwtest(ft)),
       bg2 = tst(bgtest(ft, order = 2)),
       lb = tst(Box.test(resid(ft), lag = 5, type = "Ljung-Box")))
}
Xf <- model.matrix(~ x + z, d)
wls_ref <- tests_transformed(d$y * sqrt(d$w), Xf * sqrt(d$w))
n80 <- 80; S <- 0.6^abs(outer(1:n80, 1:n80, "-")); L <- t(chol(S))
g80 <- gls(y ~ x + z, s80, correlation = corAR1(0.6, fixed = TRUE))
gls_ref <- tests_transformed(forwardsolve(L, s80$y), forwardsolve(L, model.matrix(~ x + z, s80)))
gls_ref$normalized <- unname(resid(g80, type = "normalized"))
flog <- glm(yb ~ x + z, binomial, d)
fw <- lm(y ~ x + z, d, weights = w)

out <- list(
  tests_wls = wls_ref, tests_gls = gls_ref,
  influence_logit = infl(flog), influence_wls = infl(fw),
  partial_logit = unname(residuals(flog, "partial")),
  tests_n80 = tests_for(s80), tests_n150 = tests_for(d),
  influence_lm = infl(fl), influence_pois = infl(fp),
  partial_lm = unname(residuals(fl, "partial")), partial_pois = unname(residuals(fp, "partial")),
  av_x = unname(av$x), av_z = unname(av$z),
  cond_index = sv$d[1] / sv$d, cond_prop = unname(t(phi / rowSums(phi))),
  hoslem = list(statistic = sum((o - e)^2 / e), brier = mean((d$yb - yh)^2)),
  calib_probit = local({
    lp <- qlogis(fitted(glm(yb ~ x + z, binomial(link = "probit"), d)))
    c(unname(coef(glm(d$yb ~ offset(lp), binomial))), unname(coef(glm(d$yb ~ lp, binomial))[2]))
  })
)
write_json(out, "extra_reference.json", digits = 12, auto_unbox = TRUE, matrix = "rowmajor")

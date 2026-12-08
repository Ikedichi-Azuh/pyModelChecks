# Reference values for model_tests, influence_measures, partial residuals,
# added-variable plots, condition indices, the runs test and the Hosmer-Lemeshow test.
# Run from tests/fixtures:  Rscript make_extra_reference.R
suppressMessages({library(lmtest); library(car); library(jsonlite); library(tseries)})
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
out <- list(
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

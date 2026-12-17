# Reference values for pymodelchecks.compare_performance().
# Run from this folder:  Rscript make_compare_reference.R
# Uses performance 0.10.8, insight, lme4 1.1, MASS, nnet, pROC and loo 2.6.
suppressPackageStartupMessages({
  library(performance); library(lme4); library(MASS); library(loo); library(jsonlite); library(pROC)
})

write.csv(iris, "iris.csv", row.names = FALSE)
write.csv(cbind(model = rownames(mtcars), mtcars), "mtcars.csv", row.names = FALSE)
write.csv(sleepstudy, "sleepstudy.csv", row.names = FALSE)
write.csv(quine, "quine.csv", row.names = FALSE)

as_rows <- function(df) {
  df <- as.data.frame(df)
  class(df) <- "data.frame"
  lapply(seq_len(nrow(df)), function(i) as.list(df[i, , drop = FALSE]))
}
out <- list()

lm1 <- lm(Sepal.Length ~ Species, data = iris)
lm2 <- lm(Sepal.Length ~ Species + Petal.Length, data = iris)
lm3 <- lm(Sepal.Length ~ Species * Sepal.Width, data = iris)
out$iris <- as_rows(compare_performance(lm1, lm2, lm3, verbose = FALSE))
out$iris_rank <- as_rows(compare_performance(lm1, lm2, lm3, rank = TRUE, verbose = FALSE))

m1 <- lm(mpg ~ wt + cyl, data = mtcars)
m2 <- glm(vs ~ wt + mpg, data = mtcars, family = "binomial")
m3 <- lmer(Petal.Length ~ Sepal.Length + (1 | Species), data = iris)
out$mixed_kinds <- as_rows(compare_performance(m1, m2, m3, verbose = FALSE))
out$lmer_reml <- as_rows(model_performance(m3, estimator = "REML", verbose = FALSE))

single <- list(
  glm_gaussian = glm(mpg ~ wt, data = mtcars),
  glm_gamma = glm(mpg ~ wt, data = mtcars, family = Gamma(link = "log")),
  glm_poisson = glm(Days ~ Eth + Sex + Age, data = quine, family = poisson),
  glm_probit = glm(vs ~ wt + mpg, data = mtcars, family = binomial(link = "probit")),
  glm_nb = glm.nb(Days ~ Eth + Sex + Age, data = quine),
  lm_weighted = lm(mpg ~ wt, data = mtcars, weights = hp),
  lmer_slope = lmer(Reaction ~ Days + (Days | Subject), data = sleepstudy)
)
for (nm in names(single)) {
  out[[nm]] <- as_rows(model_performance(single[[nm]], verbose = FALSE))
}
out$nb_theta <- single$glm_nb$theta

# Multinomial logit (nnet::multinom): performance gives AIC, AICc, BIC, McFadden R2,
# RMSE and Sigma; pROC gives the Hand & Till multi-class AUC. R2_adjusted is
# computed here with k = number of coefficients (performance 0.10.8 uses k = 1).
mn <- nnet::multinom(Species ~ Sepal.Length, data = iris, trace = FALSE)
mp <- as.data.frame(model_performance(mn, verbose = FALSE)); class(mp) <- "data.frame"
probs <- predict(mn, type = "probs")
p_obs <- probs[cbind(seq_len(nrow(iris)), as.integer(iris$Species))]
k_mn <- length(coef(mn)); ll_mn <- as.numeric(logLik(mn))
ll0 <- as.numeric(logLik(update(mn, ~ 1, trace = FALSE)))
out$multinom <- list(AIC = mp$AIC, AICc = mp$AICc, BIC = mp$BIC, R2 = mp$R2,
  R2_adjusted = 1 - (ll_mn - k_mn) / ll0, RMSE = mp$RMSE, Sigma = mp$Sigma,
  Log_loss = -mean(log(p_obs)),
  Accuracy = mean(levels(iris$Species)[max.col(probs)] == iris$Species),
  AUC = as.numeric(pROC::multiclass.roc(iris$Species, probs, quiet = TRUE)$auc))

# PSIS-LOO, WAIC and stacking weights from pointwise log-likelihood matrices
set.seed(1)
n <- 40; S <- 400
x <- rnorm(n); y <- 1 + 0.5 * x + rnorm(n, sd = 0.8)
draw_ll <- function(X) {
  fit <- lm.fit(X, y); p <- ncol(X)
  s2 <- sum(fit$residuals^2) / (n - p)
  XtXi <- chol2inv(qr.R(qr(X)))
  t(sapply(seq_len(S), function(s) {
    sig2 <- s2 * (n - p) / rchisq(1, n - p)
    b <- fit$coefficients + t(chol(XtXi * sig2)) %*% rnorm(p)
    dnorm(y, X %*% b, sqrt(sig2), log = TRUE)
  }))
}
ll_a <- draw_ll(cbind(1, x)); ll_b <- draw_ll(cbind(rep(1, n)))
ll_a[1, 5] <- ll_a[1, 5] - 8  # one heavy tail so smoothing matters
write.csv(ll_a, gzfile("loglik_a.csv.gz"), row.names = FALSE)
write.csv(ll_b, gzfile("loglik_b.csv.gz"), row.names = FALSE)
la <- suppressWarnings(loo(ll_a, r_eff = rep(1, n))); lb <- suppressWarnings(loo(ll_b, r_eff = rep(1, n)))
wa <- suppressWarnings(waic(ll_a)); wb <- suppressWarnings(waic(ll_b))
out$loo <- list(
  a = list(elpd = la$estimates["elpd_loo", 1], elpd_se = la$estimates["elpd_loo", 2],
           looic = la$estimates["looic", 1], looic_se = la$estimates["looic", 2],
           waic = wa$estimates["waic", 1], pareto_k = la$diagnostics$pareto_k,
           elpd_i = la$pointwise[, "elpd_loo"]),
  b = list(elpd = lb$estimates["elpd_loo", 1], elpd_se = lb$estimates["elpd_loo", 2],
           looic = lb$estimates["looic", 1], looic_se = lb$estimates["looic", 2],
           waic = wb$estimates["waic", 1]),
  stacking = as.numeric(stacking_weights(cbind(la$pointwise[, "elpd_loo"], lb$pointwise[, "elpd_loo"])))
)

writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, na = "null", pretty = TRUE),
           "compare_reference.json")

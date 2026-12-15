# Reference values for test_temporal_autocorrelation (run with R + lmtest).
# The Python side reads the residuals and p-values from dwtest_reference.json.
library(lmtest)
set.seed(1)
out <- c()
for (n in c(30, 60, 99, 150, 400)) {
  e <- as.numeric(arima.sim(list(ar = 0.2), n)) ; e <- pnorm(e/1.1)
  write.csv(data.frame(e=e), sprintf("/tmp/dw_%d.csv", n), row.names=FALSE)
  for (alt in c("two.sided","greater","less")) {
    t <- dwtest(e ~ 1, alternative = alt)
    out <- rbind(out, data.frame(n=n, alt=alt, dw=unname(t$statistic), p=t$p.value))
  }
}
write.csv(out, "/tmp/dw_ref.csv", row.names=FALSE)
print(out)

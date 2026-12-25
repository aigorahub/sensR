test_that("exact binomial tails and rejection cutoffs include equality", {
  expect_equal(discrimPwr(0, pd0 = .4, sample.size = 1, test = "similarity"), 0)
  expect_equal(pdPwr(pcA = .5, sample.size = 100, crit = 100), 2^-100)
  expect_equal(discrim(100, 100, method = "twoAFC")$p.value / 2^-100, 1)
  expect_equal(findcr(3, alpha = .125, test = "similarity"), 0)
  expect_equal(findcr(3, alpha = .125, test = "difference"), 3)
  expect_equal(findcr(1, alpha = .05, test = "similarity"), -1)
  expect_equal(findcr(1, alpha = .05, test = "difference"), 2)
  almost.one <- 1 - .Machine$double.eps
  expect_equal(findcr(1, almost.one, pd0 = 1, test = "similarity"), 0)
  expect_true(test.crit(0, 1, p.correct = 1, alpha = almost.one, test = "similarity"))
  expect_equal(discrimPwr(1, 1, sample.size = 1, alpha = almost.one,
                          test = "similarity"), 0)
  for (n in c(1, 10, 100)) {
    values <- 0:n
    for (alpha in c(1e-18, .05, .5)) {
      above <- pbinom(values - 1, n, .7, lower.tail = FALSE)
      below <- pbinom(values, n, .7)
      expect_equal(findcr(n, alpha, .7), min(c(values[above <= alpha], n + 1)))
      expect_equal(findcr(n, alpha, .7, test = "similarity"),
                   max(c(values[below <= alpha], -1)))
    }
  }
})

test_that("same-different covariance, likelihood and profile handle boundaries", {
  fit <- samediff(ndiffdiff = 9, ndiffsame = 5, nsamesame = 8, nsamediff = 4,
                  VCOV = FALSE)
  expect_identical(fit$data, c(nsamesame = 8, ndiffsame = 5,
                              nsamediff = 4, ndiffdiff = 9))
  expect_equal(coef(fit), coef(samediff(8, 5, 4, 9)))
  expect_true(all(is.na(vcov(fit))))
  expect_equal(llSameDiff(25, 1, 1, 0, 1, 0), 0)
  expect_identical(llSameDiff(25, 1, 1, 1, 1, 0), -Inf)
  expect_identical(rownames(confint(fit, level = .9)), c("90% tau", "90% delta"))

  threshold <- data.frame(tau = c(1, 2), plTau = c(-2, -3))
  attr(threshold, "logLik") <- -2
  class(threshold) <- c("profile.samediff", "data.frame")
  normalized <- plot(threshold, fig = FALSE)
  expect_equal(normalized$nplTau, c(1, exp(-1)))
  expect_error(plot(threshold, which = 2, fig = FALSE), "available profile")
})

test_that("discrim reports the raw binomial estimate and consistent intervals", {
  prof <- confint.profBinom(profBinom(1, 20), level = .95)
  expect_lt(abs(prof[1, 1] - .002922161), 1e-8)
  expect_equal(confint.profBinom(profBinom(0, 20))[1, 1], 0)
  expect_equal(confint.profBinom(profBinom(20, 20))[1, 2], 1)
  expect_equal(unname(as.vector(confint.profBinom(profBinom(1, 20), level = 0))),
               c(.05, .05))
  wald <- discrim(3, 20, method = "twoAFC", statistic = "Wald", pd0 = .4,
                  test = "similarity")
  expect_equal(wald$stat.value, (.15 - .7) / sqrt(.15 * .85 / 20))
  expect_equal(wald$coefficients["pc", "Estimate"], .15)
  expect_equal(wald$coefficients["pd", "Estimate"], 0)
  likelihood <- discrim(1, 20, method = "twoAFC", statistic = "likelihood")
  expect_equal(likelihood$coefficients["pc", "Lower"], prof[1, 1])
  expect_equal(likelihood$stat.value,
               -sqrt(2 * (dbinom(1, 20, .05, log = TRUE) - dbinom(1, 20, .5, log = TRUE))))
  score <- discrim(3, 20, method = "twoAFC", statistic = "score")
  oracle <- prop.test(3, 20, correct = FALSE)
  expect_equal(unname(score$coefficients["pc", 3:4]), as.vector(oracle$conf.int))
  expect_equal(attr(confint(score, level = .9), "conf.level"), .9)
  expect_equal(Waldp_binom(20, 20, pc0 = 1), .5)
  expect_equal(Waldp_binom(c(19, 20), 20, pc0 = 1), c(pnorm(.05 / sqrt(.95 * .05 / 20)), .5))

  formatted <- wald
  formatted$stat.value <- 1.234567
  expect_true(any(grepl("Wald statistic = 1.2,", capture.output(print(formatted, digits = 2)),
                        fixed = TRUE)))
  expect_warning(discrimSS(.001), "> 1e5")
})

test_that("A-not-A intervals preserve signed d-prime and label the hit quantile", {
  fit <- AnotA(20, 100, 80, 100)
  expect_equal(unname(coef(fit)), qnorm(.2) - qnorm(.8))
  printed <- capture.output(print(fit))
  row <- grep("^d-prime", printed, value = TRUE)
  bounds <- as.numeric(strsplit(trimws(row), "[[:space:]]+")[[1]][4:5])
  expect_true(all(bounds < 0))
  expect_identical(rownames(suppressMessages(confint(fit))), c("z_H", "d.prime"))
})

test_that("comparisons use constrained fits and common contrasts use the remainder", {
  weighted <- dprime_estim(data.frame(dprime = c(1, 2), se.dprime = c(1, 2)),
                           estim = "weighted.avg")
  expect_equal(weighted$dExp, 1.2)
  expect_equal(weighted$se.dExp, sqrt(.8))
  prot <- rep("twoAFC", 3)
  below <- dprime_compare(c(0, 10, 10), rep(100, 3), prot)
  expect_equal(below$stat.value, 0)
  expect_true(is.finite(dprime_compare(c(0, 100, 60), rep(100, 3), prot)$stat.value))
  expect_error(dprime_compare(rep(100, 3), rep(100, 3), prot,
                              statistic = "Wald.p"), "Boundary cases occured")
  expect_error(dprime_compare(c(5, 99), c(5, 100), prot[1:2],
                              statistic = "Wald.p"), "Boundary cases occured")

  fit <- dprime_compare(c(55, 68, 80), rep(100, 3), prot)
  likelihood <- posthoc(fit, test = "common", alternative = "less", padj.method = "none")
  wald <- posthoc(fit, test = "common", statistic = "Wald",
                  alternative = "less", padj.method = "none")
  pooled.gain <- 2 * (sum(dbinom(c(55, 68, 80), 100, c(.55, .74, .74), log = TRUE)) -
                       sum(dbinom(c(55, 68, 80), 100, 203/300, log = TRUE)))
  expect_equal(likelihood$posthoc[1, "p-value"], pnorm(-sqrt(pooled.gain)))
  expect_lt(likelihood$posthoc[1, "p-value"], .5)
  expect_gt(likelihood$posthoc[3, "p-value"], .5)
  p <- c(.55, .74)
  se <- sqrt(p * (1 - p) / c(100, 200)) * sqrt(2) / dnorm(qnorm(p))
  expect_lt(abs(wald$posthoc[1, "p-value"] -
                  pnorm(sqrt(2) * diff(rev(qnorm(p))) / sqrt(sum(se^2)))), 1e-6)
  expect_equal(posthoc(fit, test = "base", base = 2)$dprime0, fit$data$dprime[2])

  suspect <- list(dExp = 4, se.dExp = 1)
  expect_warning(result <- dprime_testStat(fit$data, suspect, dprime0 = 1),
                 "fits worse than the null")
  expect_equal(result$stat.value, 0)
})


test_that("posthoc likelihood and Wald contrasts use the selected constrained fits", {
  fit <- dprime_compare(c(10, 10), c(100, 100), rep("twoAFC", 2))
  for (fixed in list("zero", 0)) {
    expect_equal(posthoc(fit, test = fixed, padj.method = "none")$posthoc[["p-value"]],
                 c(1, 1))
    expect_equal(posthoc(fit, test = fixed, statistic = "Wald")$posthoc[["p-value"]],
                 c(1, 1))
  }
  d0 <- .5
  null <- pnorm(d0 / sqrt(2))
  root <- -sqrt(2 * (dbinom(10, 100, .5, log = TRUE) - dbinom(10, 100, null, log = TRUE)))
  expect_equal(posthoc(fit, test = d0, alternative = "less", padj.method = "none")$
                 posthoc[["p-value"]], rep(pnorm(root), 2))
  expect_true(all(is.na(posthoc(fit, test = d0, statistic = "Wald")$posthoc[["p-value"]])))

  data <- c(60, 70, 100)
  for (stat in c("likelihood", "Wald")) {
    pair <- dprime_compare(data[1:2], rep(100, 2), rep("twoAFC", 2))
    all <- dprime_compare(data, rep(100, 3), rep("twoAFC", 3))
    base <- function(fit) posthoc(fit, test = "base", statistic = stat,
                                  padj.method = "none")$posthoc[["p-value"]]
    expect_equal(base(all)[1L], base(pair))
    if(stat == "Wald") expect_true(is.na(base(all)[2L]))
  }
  perfect <- dprime_compare(rep(100, 2), rep(100, 2), rep("twoAFC", 2))
  expect_equal(posthoc(perfect)$posthoc[["Estimate"]], 0)
  expect_equal(posthoc(perfect)$posthoc[["p-value"]], 1)
  expect_true(is.na(posthoc(perfect, statistic = "Wald")$posthoc[["p-value"]]))
})


test_that("same-different contours retain a likelihood value at each grid point", {
  tau <- c(0, .7, 1.5)
  delta <- c(-1, .4, 2)
  ll <- function(t, d) llSameDiff(t, d, ss = 8, ds = 5, sd = 0, dd = 9)
  grid <- outer(tau, delta, ll)
  expect_equal(grid, outer(tau, delta, Vectorize(ll)))
  expect_true(all(grid[1, ] == -Inf) && all(grid[, 1] == -Inf))
  draw <- function() {
    grDevices::pdf(NULL)
    on.exit(grDevices::dev.off())
    contour(samediff(8, 5, 4, 9))
  }
  expect_no_warning(draw())
})

test_that("Pearson comparisons ignore cells with zero observed and expected counts", {
  small <- dprime_compare(c(10, 10), c(10, 10), rep("twoAFC", 2),
                                statistic = "Pearson")
  perfect <- dprime_compare(rep(100, 3), rep(100, 3), rep("twoAFC", 3),
                            statistic = "Pearson")
  expect_equal(small$stat.value, 0)
  expect_equal(small$p.value, 1)
  expect_equal(perfect$stat.value, 0)
  expect_equal(perfect$p.value, 1)
})

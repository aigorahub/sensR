
test_that("beta-binomial likelihood is finite for large corrected counts", {
  small <- betabin(cbind(c(41, 62, 98), 200), doFit = FALSE)
  expect_true(is.finite(setParBB(small, c(.25, .001))))
  large <- betabin(cbind(c(325, 360, 390), 400), method = "hexad", doFit = FALSE)
  expect_true(is.finite(setParBB(large, c(.5, .015))))
  for (counts in list(c(0, 1, 2), c(10, 10, 10), c(7, 8, 7), c(2, 8, 2))) {
    fit <- suppressWarnings(betabin(cbind(counts, 10), method = "twoAFC"))
    expect_identical(dimnames(vcov(fit)), rep(list(c("mu", "gamma")), 2))
    expect_gte(summary(fit)$LR.OD, 0)
    expect_equal(fit$logLikMu, sum(dbinom(counts, 10, max(mean(counts)/10, .5),
                                        log = TRUE)))
  }
})

test_that("2-AC log likelihood respects impossible events and signed tails", {
  expect_identical(nll.2AC(0, 0, c(1, 1, 0)), Inf)
  expect_equal(nll.2AC(0, 0, c(1, 0, 1)), 2*log(2))
  expect_equal(nll.2AC(10, -10, c(0, 0, 1)),
               -pnorm(20/sqrt(2), lower.tail = FALSE, log.p = TRUE))
  expect_error(twoAC(c(0, 0, 0)), "at least one")
  expect_error(twoAC(c(-1, 3, 2)), "non-negative")
  expect_no_warning(fit <- estimate.2AC(c(7, 3, 10)))
  expect_true(all(is.finite(fit$vcov)))
  expect_warning(estimate.2AC(c(0, 0, 10)), "not available")
  expect_s3_class(logLik(twoAC(c(7, 3, 10))), "logLik")
  expect_error(profile(twoAC(c(0, 0, 10))), "specify 'range'")
  expect_lt(Potter(c(0, 1, 5), "greater"), Potter(c(5, 1, 0), "greater"))
  expect_lt(binExact(c(0, 1, 5), "greater"), binExact(c(5, 1, 0), "greater"))
  expect_equal(exact.2AC(c(5, 2, 2), tau0 = 1)$p.value,
               exact.2AC(c(2, 2, 5), tau0 = 1)$p.value)
})

test_that("2-AC null rejection size uses unpruned null support", {
  ordinary <- twoACpwr(sqrt(2)*qnorm(.75), 0, 2, alpha = .1)
  expect_equal(ordinary$actual.alpha, .125)
  rare <- twoACpwr(sqrt(2)*qnorm(.999), 0, 2, alpha = .1, tol = 1e-5)
  expect_equal(rare$actual.alpha, 2e-6, tolerance = 1e-12)
  expect_equal(rare$power, 0)
  expect_gt(rare$discarded, 0)
  expect_equal(rare$kept + rare$discarded, rare$samples)
  shifted <- twoACpwr(sqrt(2)*qnorm(.75), 5, 2, alpha = .1)
  expect_equal(shifted$actual.alpha, ordinary$actual.alpha)
})

test_that("degree-of-difference fits handle empty categories and the origin", {
  tau <- c(.5, 1.5)
  same <- c(1, 0, 5)
  diff <- c(3, 0, 7)
  probabilities <- par2prob_dod(tau, .8)
  counts <- rbind(same, diff)
  expect_equal(dod_nll(tau, .8, same, diff), -sum(counts*log(probabilities)))
  expect_equal(dod_nll_internal(c(.5, .5), .8, same, diff),
               -sum(counts[counts > 0]*log(par2prob_dod_internal(c(.5, .5), .8)[counts > 0])))
  expect_equal(colSums(optimal_tau(0, method = "se.min", do.warn = FALSE)$prob)/2,
               rep(1/3, 3), tolerance = 1e-5)
  expect_true(all(diff(dod_fit(c(24, 19, 57), c(12, 18, 70))$tau) > 0))
  set.seed(103)
  power <- dodPwr(.9, sample.size = 40, nsim = 60, statistic = "Wilcoxon")
  expect_equal(attr(power, "se(power)"),
               sqrt(as.numeric(power) * (1-as.numeric(power))/attr(power, "n.used")))
})


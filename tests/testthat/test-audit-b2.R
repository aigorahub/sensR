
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



test_that("2-AC uses adaptive null profiling and includes equally extreme outcomes", {
  for (d0 in c(-14, 14)) {
    res <- twoACpwr(14, d0, 2, alpha = .05, d.prime0 = d0)
    expect_lt(res$actual.alpha, 1e-20)
    mixed <- if(d0 > 0) c(0, 1, 1) else c(1, 1, 0)
    expect_equal(profile_tau_2AC(d0, mixed)$minimum, 14, tolerance = 1e-7)
    expect_equal(exact.2AC(mixed, d.prime0 = d0)$tau0, 14, tolerance = 1e-7)
    expect_equal(unname(LRtest.2AC(mixed, d.prime0 = d0)[1L, "lroot"]), 0,
                 tolerance = 1e-7)
  }
  expect_equal(profile_tau_2AC(14, c(0, 0, 2))$minimum, 0)
  expect_equal(exact.2AC(c(1, 0, 1), tau0 = sqrt(2)*qnorm(.75), tol = 0)$p.value, 1)
  pruned <- exact.2AC(c(0, 0, 2), tau0 = 0, d.prime0 = 14)
  expect_equal(pruned$kept, 1)
  expect_equal(pruned$p.value, 1)
  for (data in list(c(5, 2, 2), c(1, 6, 2))) {
    calc <- function(x, alternative) exact.2AC(x, tau0 = 1, alternative = alternative)$p.value
    expect_equal(calc(data, "two.sided"), calc(rev(data), "two.sided"))
    expect_equal(calc(data, "less"), calc(rev(data), "greater"))
    expect_equal(calc(data, "greater"), calc(rev(data), "less"))
  }
  counts <- table(factor(rep(1:3, c(7, 3, 10))))
  expect_equal(coef(twoAC(counts)), coef(twoAC(c(7, 3, 10))))
  expect_equal(coef(twoAC(c(7, .1 * 30, 10))), coef(twoAC(counts)))
  expect_equal(coef(twoAC(c(7, (.1 + .2) * 10, 10))), coef(twoAC(counts)))
  expect_error(twoAC(c(7, 3.1, 10)), "non-integer")
})

test_that("corrected beta-binomial fits small positive dispersion and mean-one limits", {
  x <- rep(0:2, c(3, 33, 91))
  expect_no_warning(fit <- betabin(cbind(x, 2), method = "twoAFC"))
  expect_equal(unname(coef(fit)), c(88/127, 1/1144), tolerance = 1e-6)
  expect_true(all(is.finite(vcov(fit))))
  expect_warning(one <- betabin(cbind(rep(10, 3), 10), method = "twoAFC"),
                 "Parameters at boundary")
  expect_equal(unname(coef(one)), c(1, 0))
  expect_equal(as.numeric(logLik(one)), 0)
})

test_that("DOD covariance remains estimable with narrow thresholds", {
  tables <- list(rbind(c(52050, 219, 47731), c(42135, 193, 57672)),
                 rbind(c(600, 250, 1, 149), c(450, 280, 1, 269)))
  for (data in tables) {
    ## Set an absolute gradient tolerance suitable for the 200,000-count table.
    fit <- dod(data[1, ], data[2, ], statistic = "Wald", control = dodControl(grad.tol = .02))
    expect_lt(min(diff(fit$tau)), .01)
    expect_true(all(is.finite(c(fit$vcov, fit$gradient, fit$p.value, coef(fit)[3:4]))))
    expect_equal(unname(fit$vcov), unname(solve(fit$Hessian)), tolerance = 1e-7)
  }
  expect_equal(dod_pearson(c(1, 0, 5), c(2, 0, 4)), .75)
  expect_identical(dod_pearson(c(1, 1, 5), c(2, 0, 4)), Inf)
  expect_equal(lroot_lwr(c(30, 0), c(0, 30), mle = Inf, lim = qnorm(.975),
                         logLik = 0), c(0, 10))
  thresholds <- optimal_tau(25, d.prime0 = 1, method = "LR.max", ncat = 4,
                             tau.start = c(.5, 1, 40))$tau
  expect_true(all(is.finite(thresholds) & diff(c(0, thresholds)) > 0))
})

test_that("DOD Wald power keeps converged boundary fits and reports unusable draws", {
  for (alt in c("greater", "less", "two.sided")) {
    set.seed(7)
    out <- dodPwr(0, sample.size = 100, nsim = 100, statistic = "Wald",
                  method.tau = "equi.prob", alternative = alt)
    expect_equal(attr(out, "n.used"), 100)
    expect_lt(as.numeric(out), .35)
  }
  set.seed(7)
  expect_warning(out <- dodPwr(0, sample.size = 1, nsim = 5, statistic = "Wald",
                                method.tau = "user.defined", tau = 100),
                 "5 of 5 simulation fits could not be used; power is not estimable")
  expect_equal(attr(out, "n.used"), 0L)
  expect_true(is.na(out))
})


test_that("2-AC accepts roundoff and keeps large whole counts on the double scale", {
  expect_error(twoAC(rep(1e8 + .25, 3)), "non-integer")
  expect_no_warning(large <- twoAC(c(1100000000L, 0L, 1100000000L)))
  expect_type(large$data, "double")
  expect_equal(large$stat.value, 0)
  expect_equal(large$p.value, 1)
  expect_equal(twoAC(c(7, .1 * 30, 10))$data, c(7, 3, 10))
  expect_equal(twoAC(table(factor(rep(1:3, c(7, 3, 10)))))$data, c(7, 3, 10))
})


test_that("2-AC likelihood roots preserve small differences between large counts", {
  near <- twoAC(c(1.1e9, 0, 1.1e9 + 1))
  expect_equal(near$stat.value, 0.0000213201, tolerance = 1e-5)
  expect_equal(twoAC(c(1e15, 0, 1e15 + 86e6))$p.value, 0.054478, tolerance = 1e-5)
  expect_equal(twoAC(c(1.1e9 + 1, 0, 1.1e9))$stat.value, -near$stat.value)
})

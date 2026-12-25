
test_that("the random effects model includes chance-level cluster likelihood", {
  set.seed(42)
  N <- 500L
  mu <- .5
  sigma <- 1
  p <- pnorm(pmax(0, rnorm(N, mu, sigma))/sqrt(2))
  cluster <- rep(seq_len(N), each = 2L)
  n <- rep(15, length(cluster))
  successes <- rbinom(length(cluster), n, rep(p, each = 2L))
  data <- data.frame(successes, failures = n - successes, cluster, z = seq_along(n))
  fit <- discrimR(cbind(successes, failures) ~ 1, data = data, cluster = cluster,
                  method = "twoAFC", hess = TRUE, zi = TRUE, ranef = TRUE)
  expect_equal(fit$convergence, 0)
  expect_lt(abs(fit$fpar - mu), 3 * fit$se[1])
  expect_lt(abs(fit$rpar[2] - sigma), 3 * fit$rpar[2] * fit$se[2])
  expect_true(any(fit$zi < .99))
  expect_true(all(fit$zi >= 0 & fit$zi <= 1))
  expect_equal(unname(fit$residuals.pearson), (successes/n - fit$fitted) /
                 sqrt(fit$fitted * (1 - fit$fitted)/n))
  expect_error(discrimR(cbind(successes, failures) ~ z, data = data, cluster = cluster),
               "intercept-only")
  expect_error(discrimR(cbind(successes, failures) ~ offset(z), data = data, cluster = cluster),
               "without offsets")
  expect_error(discrimR(successes ~ 1, data = data, cluster = cluster, method = "probit"),
               "probit")
})

test_that("ROC returns bands without plotting and labels a percentage interval", {
  result <- ROC(1, se.d = .25, scale = 2, length = 11, fig = FALSE)
  z <- qnorm(result$ROCx)
  expect_equal(result$lower, pnorm((z + 1 - .25*qnorm(.975))/2))
  expect_equal(result$upper, pnorm((z + 1 + .25*qnorm(.975))/2))
  expect_true(any(grepl("95% CI", capture.output(print(AUC(1, se.d = .25))))))
})

test_that("clls complementary log-log uses the supplied offsets", {
  expect_equal(dgumbel(c(-1, 1), loc = 1, scale = 2),
               exp(-c(-1, 0) - exp(-c(-1, 0)))/2)
  set.seed(1)
  n <- 120
  location <- rep(c(-.25, .25), n/2)
  scale <- rep(c(-.1, .1, .2), n/3)
  latent <- location + exp(scale) * log(rexp(n))
  data <- data.frame(y = ordered(cut(latent, c(-Inf, -1, 0, Inf))),
                     location, scale)
  fit <- suppressWarnings(clls(y ~ offset(location), ~ offset(scale), data = data,
                               method = "cloglog"))
  cdf <- function(threshold) -expm1(-exp((threshold - location)/exp(scale)))
  expect_equal(unname(fit$fitted.values), cbind(cdf(fit$theta[1]),
      cdf(fit$theta[2]) - cdf(fit$theta[1]), 1 - cdf(fit$theta[2])))
})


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
  data <- data[sample.int(n), ]
  fit <- suppressWarnings(clls(y ~ offset(location), ~ offset(scale), data = data,
                               method = "cloglog", Hess = TRUE))
  cdf <- function(threshold) -expm1(-exp((threshold - data$location)/exp(data$scale)))
  expect_equal(unname(fit$fitted.values), cbind(cdf(fit$theta[1]),
      cdf(fit$theta[2]) - cdf(fit$theta[1]), 1 - cdf(fit$theta[2])))
  cases <- fit$fitted.values[cbind(seq_len(n), as.integer(data$y))]
  expect_equal(fit$fitted.case, cases)
  expect_identical(fit$fitted, fit$fitted.case)
  expect_equal(-2*sum(log(fit$fitted.case)), fit$deviance)
  objective <- function(theta) {
    first <- cdf(theta[1L])
    second <- cdf(theta[2L])
    probabilities <- cbind(first, second - first, 1 - second)
    -sum(log(probabilities[cbind(seq_len(n), as.integer(data$y))]))
  }
  information <- numDeriv::hessian(objective, fit$theta)
  expect_equal(unname(vcov(fit)), solve(information), tolerance = 1e-5)
  expect_equal(clls_cloglog_interval(-50, -Inf) / exp(-50), 1)
  expect_equal(clls_cloglog_interval(-49, -50) / (exp(-49) - exp(-50)), 1)
  expect_equal(clls_cloglog_interval(Inf, 4) / exp(-exp(4)), 1)
})

test_that("large-cluster random effects agree with independent grid integration", {
  for (n in c(100L, 200L)) {
    set.seed(n + 4)
    clusters <- seq_len(32)
    delta <- pmax(0, rnorm(length(clusters), .65, .85))
    x <- rbinom(length(clusters), n, pnorm(delta / sqrt(2)))
    data <- data.frame(x, fail = n - x, id = clusters)
    fit <- discrimR(cbind(x, fail) ~ 1, data, cluster = id, method = "twoAFC", hess = TRUE)

    grid <- seq(0, 12, by = .0025)
    pc <- pnorm(grid / sqrt(2))
    log.binom <- vapply(x, function(k) dbinom(k, n, pc, log = TRUE), numeric(length(pc)))
    offset <- dbinom(x, n, pmax(.5, x/n), log = TRUE)
    likelihood <- exp(sweep(log.binom, 2L, offset))
    likelihood[c(1L, nrow(likelihood)), ] <-
      likelihood[c(1L, nrow(likelihood)), ] / 2
    deviance <- function(par) {
      sd <- exp(par[2L])
      mass <- drop(crossprod(dnorm(grid, par[1L], sd), likelihood)) * .0025 +
        exp(dbinom(x, n, .5, log = TRUE) - offset) * pnorm(0, par[1L], sd)
      -2 * sum(log(mass) + offset)
    }
    reference <- optim(c(.65, log(.85)), deviance, method = "BFGS",
                       control = list(reltol = 1e-12))
    se <- sqrt(diag(2 * solve(numDeriv::hessian(deviance, reference$par))))
    expect_equal(fit$convergence, 0)
    expect_equal(c(fit$fpar, fit$rpar[1L]), reference$par, tolerance = 1e-4)
    expect_equal(fit$se, se, tolerance = 1e-4)
    expect_equal(fit$deviance, -2*sum(fit$lli))
  }
})

test_that("chance-level large clusters remain finite and aggregate split rows", {
  set.seed(5)
  ids <- seq_len(16)
  successes <- c(550, rbinom(15, 1100, pnorm(pmax(0, rnorm(15, .65, .85))/sqrt(2))))
  data <- data.frame(x = successes, fail = 1100 - successes, id = ids)
  fit <- function(rows) discrimR(cbind(x, fail) ~ 1, rows, cluster = id,
                                 method = "twoAFC", hess = TRUE)
  whole <- fit(data)
  first <- transform(data, x = floor(x/2), fail = floor(fail/2))
  split <- fit(rbind(first, transform(data, x = x - first$x, fail = fail - first$fail)))
  expect_true(all(is.finite(c(whole$deviance, whole$lli, whole$se))))
  expect_equal(whole$deviance, -2*sum(whole$lli))
  expect_equal(whole[c("fpar", "rpar", "se", "lli")], split[c("fpar", "rpar", "se", "lli")],
               tolerance = 1e-6)
  invalid <- rbind(data, data.frame(x = -1, fail = 1, id = 1))
  expect_error(fit(invalid), "non-negative counts")
  expect_error(discrimR(x ~ 1, data, cluster = id, method = "twoAFC"),
               "proportion in")
})


test_that("discrimR recovers from failed trial integrals and accepts logical responses", {
  set.seed(107)
  d <- pmax(0, rnorm(40, 1, 1))
  x <- rbinom(40, 30, pnorm(d / sqrt(2)))
  id <- seq_along(x)
  counts <- data.frame(x, fail = 30 - x, id)
  fit <- discrimR(cbind(x, fail) ~ 1, counts, cluster = id,
                  method = "twoAFC", hess = TRUE)
  expect_equal(fit$convergence, 0)
  expect_true(all(is.finite(c(fit$fpar, fit$rpar, fit$se, fit$lli))))
  expect_equal(fit$deviance, -2 * sum(fit$lli))

  responses <- data.frame(id = rep(id, each = 30),
    correct = rep(seq_len(30), length(id)) <= rep(x, each = 30))
  logical.fit <- discrimR(correct ~ 1, responses, cluster = id, method = "twoAFC")
  expect_equal(logical.fit[c("fpar", "rpar", "deviance", "lli")],
               fit[c("fpar", "rpar", "deviance", "lli")])
})

context("Accuracy of binomial link functions")

## Tests of the 2-AFC family object:

## Evaluating linkinv, mu.eta and linkfun for a range of values:
delta.lim <- c(-Inf, -1, 0, 1e-3, 1e-2, .1, 1:20, 30, Inf)
pc <- c(-Inf, -1, 0:5/10, 0.5 + 1e-9, 0.5 + 1e-7,
        6:9/10, 1-1e-9, 1-1e-10, 1, 2, Inf)
twoafcMat <-
    cbind(delta.lim,
          DT.linkinv=twoAFC()$linkinv(delta.lim),
          DT.mu.eta=twoAFC()$mu.eta(delta.lim))
twoafcMat2 <-
    cbind(pc, twoAFC()$linkfun(pc))
## dput(twoafcMat2)
twoafcMat.expect <-
    structure(c(-Inf, -1, 0, 0.001, 0.01, 0.1, 1, 2, 3, 4, 5, 6,
7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 30, Inf,
0.5, 0.5, 0.5, 0.500282094768266, 0.502820924410016, 0.528185988898508,
0.760249938906523, 0.921350396474857, 0.983052573237655, 0.997661132509476,
0.999796523991277, 0.999988954751501, 0.999999628450814, 0.999999992291371,
0.999999999901692, 0.999999999999231, 0.999999999999996, 1, 1,
1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0.282094791773878, 0.282094721250189,
0.282087739492238, 0.281390435606505, 0.219695644733861, 0.103776874355149,
0.0297325723059073, 0.00516674633852301, 0.000544571057588177,
3.48132629866869e-05, 1.3498566943462e-06, 3.17455866796663e-08,
4.52826473977171e-10, 3.91771663275432e-12, 2.05582901131572e-14,
6.54325309812312e-17, 1.26314500076565e-19, 1.47899073950077e-22,
1.05034134452874e-25, 4.5242669921399e-29, 1.18200346721402e-32,
1.87301835706147e-36, 1.80018888638499e-40, 1.04941405783859e-44,
5.42171444080732e-99, 0), dim = c(28L, 3L), dimnames = list(
    NULL, c("delta.lim", "DT.linkinv", "DT.mu.eta")))
twoafcMat2.expect <-
    structure(c(-Inf, -1, 0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.500000001,
0.5000001, 0.6, 0.7, 0.8, 0.9, 0.999999999, 0.9999999999, 1,
2, Inf, 0, 0, 0, 0, 0, 0, 0, 0, 3.5449076015542e-09, 3.54490769994519e-07,
0.358286909242583, 0.741614317187116, 1.19023216289999, 1.81238760487365,
8.48218003161719, 8.99629456108862, Inf, Inf, Inf), dim = c(19L,
2L), dimnames = list(NULL, c("pc", "")))

test_that("2-AFC linkfun, linkinv and deriv return what we expect", {
    expect_equal(twoafcMat, twoafcMat.expect)
    expect_equal(twoafcMat2, twoafcMat2.expect)

    ## linkinv - upper limit:
    expect_true((1 - twoAFC()$linkinv(11)) > 0)
    expect_true((1 - twoAFC()$linkinv(12)) == 0)
    ## eta > 11 -> mu = 1

    ## linkinv - lower limit:
    expect_true((twoAFC()$linkinv(1e-16) - .5) == 0)
    expect_true((twoAFC()$linkinv(1e-15) - .5) > 0)

    ## mu.eta - upper limit:
    expect_true(twoAFC()$mu.eta(54) > 0)
    expect_true(twoAFC()$mu.eta(55) == 0)

    ## mu.eta - lower limit
    expect_equal(twoAFC()$mu.eta(0), 0.282094791773878)

    ## linkfun - upper limit
    expect_true(twoAFC()$linkfun(1 - 1e-16) < Inf)
    expect_true(twoAFC()$linkfun(1 - 1e-17) == Inf)

    ## linkfun - lower limit:
    expect_true(twoAFC()$linkfun(.5) == 0)
    expect_true(twoAFC()$linkfun(.5 + 1e-17) == 0)
    expect_true(twoAFC()$linkfun(.5 + 1e-16) > 0)
})

##################################################################


test_that("the links agree with their independent probability formulas", {
  reference <- list(
    triangle = function(d) integrate(function(z) {
      2 * dnorm(z) * (pnorm(-sqrt(3)*z + d*sqrt(2/3)) +
                     pnorm(-sqrt(3)*z - d*sqrt(2/3)))
    }, 0, Inf, rel.tol = 1e-12)$value,
    threeAFC = function(d) integrate(function(z) dnorm(z) * pnorm(z + d)^2,
                                      -Inf, Inf, rel.tol = 1e-12)$value,
    tetrad = function(d) 1 - 2 * integrate(function(z) {
      p <- pnorm(z - d)
      dnorm(z) * p * (2*pnorm(z) - p)
    }, -Inf, Inf, rel.tol = 1e-12, abs.tol = 1e-14)$value,
    duotrio = function(d) pnorm(d/sqrt(2))*pnorm(d/sqrt(6)) +
      pnorm(-d/sqrt(2))*pnorm(-d/sqrt(6)),
    hexad = function(d) 3 * integrate(function(z) {
      dnorm(z) * pnorm(-z)^2 * (pnorm(z + d)^3 + pnorm(z - d)^3)
    }, -Inf, Inf, rel.tol = 1e-12, abs.tol = 1e-14)$value
  )
  for (name in names(reference)) {
    link <- get(name)()
    d <- c(0, .01, .1, .5, 1, 2, 3, 5, 8, 9, 10)
    ref <- vapply(d, reference[[name]], numeric(1))
    expect_lt(max(abs(link$linkinv(d) - ref)), 2e-10)
    p <- link$linkinv(d)
    invertible <- p < 1 - 1e-8 & p > p[1]
    expect_lt(max(abs(link$linkfun(p[invertible]) - d[invertible])), 1e-6)
  }
})

test_that("two-out-of-five fixed quadrature matches independently integrated events", {
  ## Integrate the event of selecting the minority pair directly, and
  ## add the event of selecting a majority pair to score forgiveness.
  exact <- function(d) {
    integrand <- function(m, t, majority, d) {
      lo <- m - t
      hi <- m + t
      if(!majority)
        return(6 * dnorm(m) * dnorm(hi) * pnorm(-hi) * pnorm(lo - d)^2)
      6 * pnorm(lo)^2 * (dnorm(m) * dnorm(hi - d) * pnorm(d - hi) +
          dnorm(m - d) * (dnorm(hi) * pnorm(d - hi) + dnorm(hi - d) * pnorm(-hi)))
    }
    event <- function(shift, majority) {
      inner <- function(m) integrate(function(t) integrand(m, t, majority, shift),
                                      0, Inf, rel.tol = 1e-12, abs.tol = 1e-14)$value
      integrate(Vectorize(inner), -Inf, Inf, rel.tol = 1e-12, abs.tol = 1e-14)$value
    }
    minority <- event(d, FALSE) + event(-d, FALSE)
    majority <- event(d, TRUE) + event(-d, TRUE)
    c(minority, minority + majority)
  }
  d <- c(0, .5, 1, 2, 3, 5, 8)
  reference <- vapply(d, exact, numeric(2))
  expect_lt(max(abs(twofive()$linkinv(d) - reference[1, ])), 1e-10)
  expect_lt(max(abs(twofiveF()$linkinv(d) - reference[2, ])), 1e-10)
})

test_that("single and double links give coherent derivatives and inverses", {
  families <- list(twoAFC(), threeAFC(), duotrio(), triangle(), tetrad(), hexad(),
                   twofive(), twofiveF(), doubletwoAFC(), doublethreeAFC(),
                   doubleduotrio(), doubletriangle(), doubletetrad())
  h <- 1e-5
  for (link in families) {
    guess <- link$linkinv(0)
    d <- seq(0, 24, by = .125)
    prob <- link$linkinv(d)
    expect_true(all(diff(prob) >= 0))
    expect_true(all(diff(prob)[head(prob, -1L) < 1 - 1e-8] > 0))
    expect_equal(link$linkinv(c(-1, 0, Inf)), c(guess, guess, 1))
    expect_equal(link$linkfun(c(guess/2, guess, 1)), c(0, 0, Inf))
    p <- c(guess, guess + 1e-5, (guess+1)/2, .99, 1 - 1e-8)
    eta <- link$linkfun(p)
    expect_true(all(is.finite(eta)))
    expect_lt(max(abs(link$linkinv(eta) - p)), 1e-8)
    boundary <- (-3 * guess + 4 * link$linkinv(h) - link$linkinv(2*h))/(2*h)
    expect_lt(abs(link$mu.eta(0) - boundary), 1e-6)
    interior <- c(.01, .1, 1, 3, 5, 8)
    finite.diff <- (link$linkinv(interior + h) - link$linkinv(interior - h))/(2*h)
    expect_lt(max(abs(link$mu.eta(interior) - finite.diff)), 1e-6)
  }
  expect_equal(threeAFC()$mu.eta(0), 1/(2*sqrt(pi)))
  expect_equal(doubletwoAFC()$mu.eta(0), 1/(2*sqrt(pi)))
  expect_equal(doublethreeAFC()$mu.eta(0), 1/(3*sqrt(pi)))
  for (link in list(doubleduotrio(), doubletriangle()))
    expect_equal(link$mu.eta(c(-1, 0, 20, 21, Inf)), rep(0, 5))
  expect_equal(doubletwoAFC()$linkfun(.81), sqrt(2)*qnorm(.9))
  expect_true(is.finite(doubletwoAFC()$linkfun(1-.Machine$double.eps/2)))
})


test_that("published order-statistic anchors and exported endpoint derivatives agree", {
  expect_equal(psyfun(1.5, "hexad"), .437849116222, tolerance = 1e-10)
  expect_lt(max(abs(psyfun(c(1, 3), "twofive") - c(.208945, .712707))), 1e-6)
  expect_lt(max(abs(psyfun(c(1, 3), "twofiveF") - c(.573988, .972853))), 1e-6)
  singles <- c("twoAFC", "threeAFC", "duotrio", "triangle", "tetrad",
               "hexad", "twofive", "twofiveF")
  for (protocol in singles)
    expect_identical(psyderiv(0, protocol), getFamily(protocol)$mu.eta(0))
  for (protocol in singles[1:5])
    expect_identical(psyderiv(0, protocol, double = TRUE),
                     getFamily(protocol, double = TRUE)$mu.eta(0))
  expect_true(is.na(rescale(pc = .5, std.err = .1, method = "twoAFC")$std.err$d.prime))
})

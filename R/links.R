## duotrio <- function ()
## {
##   duotrio <- binomial()
##   duotrio$link <- "Link for the duo-trio test"
##   duotrio$linkinv <- function(eta) {
##     tres <- 1 - pnorm(eta/sqrt(2)) - pnorm(eta/sqrt(6)) +
##       2 * pnorm(eta/sqrt(2)) * pnorm(eta/sqrt(6))
##     tres[eta < 0] <- 0.5
##     tres
##   }
##   duotrio$mu.eta <- function(eta) -dnorm(eta/sqrt(2))/sqrt(2) -
##     dnorm(eta/sqrt(6))/sqrt(6) + 2 *
##       (dnorm(eta/sqrt(2)) * pnorm(eta/sqrt(6))/sqrt(2) +
##        pnorm(eta/sqrt(2)) * dnorm(eta/sqrt(6))/sqrt(6))
##   duotrio$linkfun <- function(mu) {
##     duotriog <- function(d, p) duotrio$linkinv(d) - p
##     tres <- mu
##     for(i in 1:length(mu)) {
##       if(mu[i] <= 0.5)
##         tres[i] <- 0
##       else if(mu[i] > 1-1e-9)
##         tres[i] <- Inf
##       else
##         tres[i] <- uniroot(duotriog, c(0, 14), p = mu[i])$root
##     }
##     tres
##   }
##   duotrio
## }

duotrio <- function() {
  probability <- function(d) {
    a <- normal_survival(d / sqrt(2))
    b <- normal_survival(d / sqrt(6))
    1 - (a + b - 2*a*b)
  }
  slope <- function(d) {
    a <- d / sqrt(2)
    b <- d / sqrt(6)
    dnorm(a)/sqrt(2) * (pnorm(b) - normal_survival(b)) +
      dnorm(b)/sqrt(6) * (pnorm(a) - normal_survival(a))
  }
  sensory_link("Link for the duo-trio test", 1/2, probability, slope)
}

## `threeAFC` <-
##   function ()
## {
##   threeAFC <- binomial()
##   threeAFC$link <- "Link for the 3-AFC test"
##   threeAFC$linkinv <- function(eta) {
##     threeAFCg <- function(x, d) dnorm(x - d) * pnorm(x)^2
##     tres <- eta
##     for (i in 1:length(eta)) {
##       if (eta[i] > 0)
##         tres[i] <- integrate(threeAFCg, -Inf, Inf, d = eta[i])$value
##       else tres[i] <- 1/3
##     }
##     tres
##   }
##   threeAFC$mu.eta <- function(eta) {
##     threeAFCgd <- function(x, d) (x - d) * dnorm(x - d) *
##       pnorm(x)^2
##     tres <- eta
##     for (i in 1:length(eta)) tres[i] <-
##       integrate(threeAFCgd, -Inf, Inf, d = eta[i])$value
##     tres
##   }
##   threeAFC$linkfun <- function(mu) {
##     threeAFCg2 <- function(d, p) -p + threeAFC$linkinv(d)
##     tres <- mu
##     for (i in 1:length(mu)) {
##       if (mu[i] > 1/3)
##         res <- uniroot(threeAFCg2, c(0, 10), p = mu[i])$root
##       if (mu[i] <= 1/3)
##         res <- 0
##       tres[i] <- res
##     }
##     tres
##   }
##   threeAFC
## }

threeAFC <- function () {
  probability <- function(d) {
    if(d >= 24) return(1)
    1 - normal_integral(function(z) {
      q <- normal_survival(z + d/2)
      dnorm(z - d/2) * q * (2 - q)
    })
  }
  slope <- function(d) exp(-d^2/4) * pnorm(d/sqrt(6)) / sqrt(pi)
  sensory_link("Link for the 3-AFC test", 1/3, probability, slope, 1/(2*sqrt(pi)))
}

## `triangle` <-
##   function ()
## {
##   triangle <- binomial()
##     triangle$link <- "Link for the triangle test"
##   triangle$linkinv <- function(eta) {
##     triangleg <- function(x, d) 2 * dnorm(x) *
##       (pnorm(-x * sqrt(3) + d * sqrt(2/3)) +
##        pnorm(-x * sqrt(3) - d * sqrt(2/3)))
##     tres <- eta
##     for (i in 1:length(eta)) {
##       if (eta[i] > 0)
##         tres[i] <- integrate(triangleg, 0, Inf, d = eta[i])$value
##       else tres[i] <- 1/3
##     }
##     tres
##   }
##   triangle$mu.eta <- function(eta) {
##     trianglegd <- function(x, d) 2 * sqrt(2/3) * dnorm(x) *
##       (dnorm(-x * sqrt(3) + d * sqrt(2/3)) -
##        dnorm(-x * sqrt(3) - d * sqrt(2/3)))
##     tres <- eta
##     for (i in 1:length(eta)) tres[i] <-
##       integrate(trianglegd, 0, Inf, d = eta[i])$value
##     tres
##   }
##   triangle$linkfun <- function(mu) {
##     triangleg2 <- function(d, p) -p + triangle$linkinv(d)
##     tres <- mu
##     for (i in 1:length(mu)) {
##       if (mu[i] > 1/3)
##         tres[i] <- uniroot(triangleg2, c(0, 10), p = mu[i])$root
##       if (mu[i] <= 1/3)
##         tres[i] <- 0
##     }
##     tres
##   }
##   triangle
## }

triangle <- function() {
  slope <- function(d) {
    sqrt(2/3) * dnorm(d/sqrt(6)) *
      (pnorm(d/sqrt(2)) - pnorm(-d/sqrt(2)))
  }
  probability <- function(d) {
    if(d >= 24) return(1)
    1 - normal_integral(slope, lower = d)
  }
  sensory_link("Link for the triangle test", 1/3, probability, slope)
}

tetrad <- function() {
  probability <- function(d) {
    if(d >= 24) return(1)
    1 - 2 * normal_integral(function(z) {
      lo <- pnorm(z - d/2)
      dnorm(z + d/2) * lo * (2 * pnorm(z + d/2) - lo)
    })
  }
  slope <- function(d) {
    2 * exp(-d^2/4) / sqrt(pi) * (pnorm(d/sqrt(6)) - pnorm(-d/sqrt(6)))
  }
  sensory_link("Link for the unspecified tetrad test", 1/3, probability, slope)
}

## twoAFC <- function() {
##   twoAFC <- binomial()
##   twoAFC$link <- "Link for the 2-AFC test"
##   twoAFC$linkfun <- function(mu) {
##     tres <- mu
##     for (i in 1:length(mu)) {
##       if (mu[i] > 0.5)
##         tres[i] <- sqrt(2) * qnorm(mu[i])
##       if (mu[i] <= 0.5)
##         tres[i] <- 0
##     }
##     tres
##   }
##   twoAFC$linkinv <- function(eta) {
##     tres <- pnorm(eta/sqrt(2))
##     tres[eta < 0] <- 0.5
##     tres
##   }
##   twoAFC$mu.eta <- function(eta) dnorm(eta/sqrt(2))/sqrt(2)
##   twoAFC
## }

twoAFC <- function() {
  twoAFC <- binomial()
  twoAFC$link <- "Link for the 2-AFC test"
  twoAFC$linkinv <- function(eta) {
    ok <- eta > 0
    eta[!ok] <- 0.5
    eta[ok] <- pnorm(eta[ok] / sqrt(2))
    pmin(pmax(eta, 0.5), 1) ## restrict to [0.5, 1] - just to be sure
  }
  twoAFC$mu.eta <- function(eta) {
    ok <- eta >= 0
    eta[!ok] <- 0
    if(any(ok)) {
      sqrt.2 <- sqrt(1/2)
      eta[ok] <- dnorm(eta[ok] * sqrt.2) * sqrt.2
    }
    pmax(eta, 0) ## gradient cannot be negative.
  }
  twoAFC$linkfun <- function(mu) {
    ok <- mu > 0.5 & mu < 1
    mu[mu <= 0.5] <- 0
    mu[mu >= 1] <- Inf
    mu[ok] <- sqrt(2) * qnorm(mu[ok])
    pmax(mu, 0) ## delta cannot be negative
  }
  twoAFC
}


## Monotone, nonnegative Thurstonian links with a finite inverse for
## every representable probability strictly between chance and one.
sensory_link <- function(label, guess, probability, slope, right.slope = 0) {
  link <- binomial()
  link$link <- label
  link$linkinv <- function(eta) {
    ok <- which(is.finite(eta) & eta > 0)
    value <- eta
    value[which(eta <= 0)] <- guess
    value[which(eta == Inf)] <- 1
    value[ok] <- pmin(1, pmax(guess, vapply(eta[ok], probability, numeric(1))))
    value
  }
  link$mu.eta <- function(eta) {
    ok <- which(is.finite(eta) & eta > 0)
    value <- eta
    value[which(eta < 0 | eta == Inf)] <- 0
    value[which(eta == 0)] <- right.slope
    value[ok] <- pmax(0, vapply(eta[ok], slope, numeric(1)))
    value
  }
  link$linkfun <- function(mu) {
    ok <- which(mu > guess & mu < 1)
    mu[which(mu <= guess)] <- 0
    mu[which(mu >= 1)] <- Inf
    mu[ok] <- vapply(mu[ok], function(p) {
      target <- function(d) link$linkinv(d) - p
      uniroot(target, c(0, 24), tol = 1e-11, extendInt = "upX")$root
    }, numeric(1))
    mu
  }
  link
}

normal_integral <- function(integrand, lower = -Inf, upper = Inf) {
  integrate(integrand, lower, upper, rel.tol = 1e-10, abs.tol = 1e-12)$value
}

normal_survival <- function(x) pnorm(x, lower.tail = FALSE)

hexad <- function() {
  probability <- function(d) {
    if(d >= 24) return(1)
    ## Compute the omitted upper-order-statistic probability before
    ## subtracting from one so the small tail remains accurate.
    tail <- normal_integral(function(z) {
      x <- z - d/2
      q <- normal_survival(x + d)
      dnorm(x) * normal_survival(x)^2 * q * (3 - q*(3 - q))
    })
    reversed <- normal_integral(function(z) {
      x <- z + d/2
      dnorm(x) * normal_survival(x)^2 * pnorm(x - d)^3
    })
    1 - 3 * (tail - reversed)
  }
  slope <- function(d) {
    if(d >= 24) return(0)
    normal_integral(function(z) {
      a <- pnorm(z + d/2) * normal_survival(z - d/2)
      b <- pnorm(z - d/2) * normal_survival(z + d/2)
      9 * dnorm(z + d/2) * dnorm(z - d/2) * (a - b) * (a + b)
    })
  }
  sensory_link("Link for the hexad test", 1/10, probability, slope)
}

## Product quadrature for Ennis's two eligible gaps. The normal rule
## integrates the middle observation, and the Legendre rule integrates
## the competing gap. Truncating the gap beyond the separation plus
## fourteen excludes only Gaussian tails.
twofive_grid <- local({
  rule <- function(n, offdiag) {
    matrix <- matrix(0, n, n)
    i <- seq_len(n - 1L)
    matrix[cbind(i, i + 1L)] <- offdiag
    nodes <- eigen(matrix + t(matrix), symmetric = TRUE)
    list(points = nodes$values, weights = nodes$vectors[1L, ]^2)
  }
  normal <- rule(64L, sqrt(seq_len(63L)))
  i <- seq_len(47L)
  legendre <- rule(48L, i / sqrt(4 * i^2 - 1))
  m <- rep(normal$points, times = length(legendre$points))
  t <- rep((legendre$points + 1)/2, each = length(normal$points))
  w <- as.vector(outer(normal$weights, legendre$weights))
  list(m = m, t = t, w = w)
})

twofive_probability <- function(d, forgiving) {
  if(d == 0) return(if(forgiving) 2/5 else 1/10)
  if(abs(d) >= 32) return(1)
  grid <- twofive_grid
  t.max <- max(24, abs(d) + 14)
  lower <- grid$m - t.max * grid$t
  upper <- grid$m + t.max * grid$t
  f <- dnorm(upper)
  S <- normal_survival(upper)
  F <- pnorm(lower)
  omitted <- function(shift) {
    f.minus <- dnorm(upper - shift)
    f.plus <- dnorm(upper + shift)
    S.minus <- normal_survival(upper - shift)
    S.plus <- normal_survival(upper + shift)
    F.minus <- pnorm(lower - shift)
    F.plus <- pnorm(lower + shift)
    ## Select a mixed outer pair, summing over the two possible
    ## populations for the middle observation of the opposite triple.
    mixed <- (f.plus * S.plus * F.plus +
              (f.minus * S + f * S.minus) * F.minus) * F
    failure <- 12 * mixed
    if(!forgiving) {
      majority <- f.minus * S.minus * F^2 +
                  (f * S.plus + f.plus * S) * F.plus^2
      failure <- failure + 6 * majority
    }
    sum(grid$w * failure) * t.max
  }
  1 - omitted(d) - omitted(-d)
}

twofive_link <- function(forgiving) {
  probability <- function(d) twofive_probability(d, forgiving)
  slope <- function(d) {
    ## The unclamped probability is even in d. A centered five-point
    ## rule therefore also works for positive d close to the origin.
    h <- 1e-4
    (probability(d - 2*h) - 8 * probability(d - h) +
     8 * probability(d + h) - probability(d + 2*h))/(12*h)
  }
  label <- if(forgiving) "Link for the Two-Out-of-Five with forgiveness test"
           else "Link for the Two-Out-of-Five test"
  sensory_link(label, if(forgiving) 2/5 else 1/10, probability, slope)
}

twofive <- function() twofive_link(FALSE)
twofiveF <- function() twofive_link(TRUE)


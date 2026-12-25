################################################################
## LINKS FOR DOUBLE METHODS:
################################################################

double_sensory_link <- function(link, label, guess, limit = Inf) {
  double <- binomial()
  double$link <- label
  double$linkinv <- function(eta) link$linkinv(eta)^2
  double$mu.eta <- function(eta) {
    result <- 2 * link$linkinv(eta) * link$mu.eta(eta)
    result[which(eta >= limit)] <- 0
    result
  }
  double$linkfun <- function(mu) {
    result <- link$linkfun(sqrt(pmax(0, mu)))
    result[which(mu <= guess)] <- 0
    result[which(mu >= 1)] <- Inf
    result
  }
  double
}

doubleduotrio <- function() {
  double_sensory_link(duotrio(), "Link for the duo-trio double test", 1/4, limit = 20)
}

doublethreeAFC <- function() {
  double_sensory_link(threeAFC(), "Link for the 3-AFC double test", 1/9)
}

doubletriangle <- function() {
  double_sensory_link(triangle(), "Link for the triangle double test", 1/9, limit = 20)
}

doubletetrad <- function() {
  double_sensory_link(tetrad(), "Link for the unspecified tetrad test", 1/9)
}

doubletwoAFC <- function() {
  link <- double_sensory_link(twoAFC(), "Link for the 2-AFC double test", 1/4)
  link$linkfun <- function(mu) {
    ok <- which(mu > 1/4 & mu < 1)
    mu[which(mu <= 1/4)] <- 0
    mu[which(mu >= 1)] <- Inf
    ## Upper-tail form of sqrt(2) * qnorm(sqrt(mu)). It avoids rounding
    ## sqrt(mu) to one when mu is the last float below one.
    mu[ok] <- sqrt(2) * qnorm(-expm1(log(mu[ok])/2), lower.tail = FALSE)
    mu
  }
  link
}

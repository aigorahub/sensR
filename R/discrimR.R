
discrimR <-
  function(formula, data, weights, cluster, start, subset, na.action,
           contrasts = NULL, hess = FALSE, ranef = FALSE, zi = FALSE,
           method = c("duotrio", "probit", "threeAFC", "triangle",
             "twoAFC"), ...)
{
  method <- match.arg(method)
  if(method == "probit")
    stop("'probit' is unavailable for the chance-truncated random-effects model")

  frame.call <- match.call(expand.dots = FALSE)
  frame.call$start <- frame.call$hess <- frame.call$method <- NULL
  frame.call$... <- frame.call$ranef <- frame.call$zi <- frame.call$contrasts <- NULL
  frame.call[[1L]] <- as.name("model.frame")
  m <- eval.parent(frame.call)
  X <- model.matrix(attr(m, "terms"), m, contrasts)
  if(!identical(colnames(X), "(Intercept)") || !is.null(model.offset(m)))
    stop("discrimR requires an intercept-only formula without offsets")
  if(is.null(m[["(cluster)"]]))
    stop("'cluster' is required")
  groups <- factor(m[["(cluster)"]])
  index <- as.integer(groups)
  wt <- model.weights(m)
  if(is.null(wt)) wt <- rep(1, nrow(X))
  Y <- model.response(m)
  if(NCOL(Y) == 2L) {
    total <- rowSums(Y)
    Y <- ifelse(total == 0, 0, Y[, 1L] / total)
    wt <- wt * total
  }
  stopifnot(all(is.finite(wt) & wt >= 0))
  link.inv <- getFamily(method)$linkinv
  p0 <- getPguess(method)
  ## All observations in a cluster share a probability under the
  ## intercept-only model. Their Bernoulli likelihoods multiply.
  counts <- rowsum(cbind(wt * Y, wt * (1 - Y)), index, reorder = TRUE)
  likelihood <- function(p, i) {
    success <- if(counts[i, 1L] > 0) counts[i, 1L] * log(p) else 0
    failure <- if(counts[i, 2L] > 0) counts[i, 2L] * log1p(-p) else 0
    exp(success + failure)
  }
  nclusters <- nrow(counts)
  atom.likelihood <- vapply(seq_len(nclusters), function(i) likelihood(p0, i), numeric(1))

  components <- function(parameters, moment = FALSE) {
    mu <- parameters[1L]
    sigma <- exp(parameters[2L])
    if(!is.finite(sigma) || sigma <= 0)
      return(list(f = rep(0, nclusters)))
    cutoff <- -mu / sigma
    ## On the standard normal scale the finite range omits negligible
    ## mass and keeps the integration centered for large mu/sigma.
    lower <- max(-12, cutoff)
    continuous <- vapply(seq_len(nclusters), function(i) {
      if(lower >= 12) return(0)
      integrate(function(z) {
        delta <- pmax(0, mu + sigma * z)
        value <- likelihood(link.inv(delta), i) * dnorm(z)
        if(moment) value * delta else value
      }, lower, 12, rel.tol = 1e-8, abs.tol = 1e-11)$value
    }, numeric(1))
    list(h = continuous,
         f = continuous + atom.likelihood * pnorm(cutoff))
  }
  deviance <- function(parameters) {
    mass <- components(parameters)$f
    if(all(mass > 0)) -2 * sum(log(mass)) else Inf
  }
  if(missing(start)) {
    p <- sum(wt * Y) / sum(wt)
    p <- min(max(p, p0 + .01), .99)
    start <- c(psyinv(p, method), 1)
  }
  if(length(start) != 2L || any(!is.finite(start)) || start[2L] <= 0)
    stop("'start' must contain a location and a positive standard deviation")
  fit <- optim(c(start[1L], log(start[2L])), fn = deviance, method = "BFGS",
               hessian = hess, ...)
  mass <- components(fit$par)
  sigma <- exp(fit$par[2L])
  se <- if(hess) sqrt(diag(2 * solve(fit$hessian))) else NULL
  posterior.discriminator <- if(zi) mass$h / mass$f else NULL
  fitted <- pearson <- effects <- NULL
  if(ranef) {
    effects <- components(fit$par, moment = TRUE)$h / mass$f
    fitted <- link.inv(effects[index])
    variance <- fitted * (1 - fitted) / wt
    pearson <- (Y - fitted) / sqrt(variance)
  }
  list(fpar = fit$par[1L], rpar = c(fit$par[2L], sigma),
       deviance = fit$value, se = se, convergence = fit$convergence,
       lli = mass$f, ranef = effects, zi = posterior.discriminator,
       p = pnorm(fit$par[1L] / sigma), fitted = fitted,
       residuals.pearson = pearson, Y = Y, call = match.call())
}

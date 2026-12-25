\name{discrim}
\alias{discrim}
\alias{print.discrim}
% \alias{discrimr}
\title{Sensory discrimination analysis}
\description{
  Computes the probability of a correct answer (Pc), the probability of
  discrimination (Pd) and d-prime, their standard errors, confidence
  intervals and a p-value of a difference or similarity test for one of
  the four common discrimination protocols.
}
\usage{

discrim(correct, total, d.prime0, pd0, conf.level = 0.95,
           method = c("duotrio", "tetrad", "threeAFC", "twoAFC",
             "triangle", "hexad", "twofive", "twofiveF"),
           double = FALSE,
           statistic = c("exact", "likelihood", "score", "Wald"),
           test = c("difference", "similarity"), ...)

\method{print}{discrim}(x, digits = max(3, getOption("digits")-3), ...)

%% discrimr(formula, data, weights, start, subset, na.action,
%%          contrasts = NULL, method = c("duotrio", "probit", "threeAFC",
%%            "triangle", "twoAFC", "logit"), Hess = TRUE, ...)
}
\arguments{
  \item{correct}{the number of correct answers; non-negativescalar
    integer}
  \item{total}{the total number of answers (the sample size); positive
    scalar integer}
  \item{d.prime0}{The value of d-prime under the
    null hypothesis; numerical non-zero scalar}
  \item{pd0}{the probability of discrimination under the
    null hypothesis; numerical scalar between zero and one}
%%%   \item{formula}{an object of class "formula" (or one that can be coerced
%%%     to that class): a symbolic description of the model to be fitted.}
%%%   \item{data}{an optional data frame, list or environment (or object coercible
%%%     by as.data.frame to a data frame) containing the variables in the
%%%     model. If not found in data, the variables are taken from
%%%     environment(formula)}
%%%   \item{start}{starting values to be used in the optimization}
%%%   \item{subset}{an optional vector specifying a subset of observations to be
%%%     used in the fitting process.}
%%%   \item{weights}{an optional vector of weights to be used in the fitting
%%%     process. Should be NULL or a numeric vector.}
%%%   \item{na.action}{a function which indicates what should happen when the
%%%     data contain NAs. The default is set by the na.action setting of
%%%     options, and is na.fail if that is unset. The "factory-fresh" default
%%%     is na.omit. Another possible value is NULL, no action. Value na.exclude
%%%     can be useful.}
%%%   \item{contrasts}{an optional list of specifying the contrasts to use.}
%%%   \item{hess}{logical, should the hessian be computed? (requires for
%%%     standard errors etc. to be computed by summary.discrimr)}
  \item{conf.level}{the confidence level for the confidence intervals}
  \item{method}{the discrimination protocol. Eight allowed values:
    "twoAFC", "threeAFC", "duotrio", "tetrad", "triangle", "twofive",
    "twofiveF", "hexad"}
  \item{double}{should the 'double' variant of the discrimination protocol
    be used? Logical scalar. Currently not implemented for "twofive",
    "twofiveF", and "hexad".}
  \item{test}{the type of test}
  \item{statistic}{the statistic to be used for hypothesis testing and
    confidence intervals}
  \item{x}{an object of class \code{"discrim"}}
  \item{digits}{number of digits in resulting table of results}
  \item{\dots}{not currently used}
}
\details{
  The degree of product difference/discrimination under the null
  hypothesis can be specified on \emph{either} the d-prime scale or on
  the pd (proportion of discriminators) scale. This is done by using
  either the \code{d.prime0} \emph{or} the \code{pd0} arguments.
  If unspecified, they default to zero and the
  conventional difference test of "no difference" is obtained.

  For a similarity test either \code{d.prime0} \emph{or} \code{pd0} have
  to be specified \emph{and} and a non-zero, positive value should to be
  given. Here, \code{d.prime0} or \code{pd0} define the \code{limit of
  similarity} or \code{equivalence}.

  The probability under the null hypothesis is
  given by \code{pd0 + pg * (1 - pd0)} where \code{pg} is the guessing
  probability which is defined by the discrimination protocol given in
  the \code{method} argument.

  The estimated probability of a correct response (Pc) is the observed
  proportion \code{correct / total}. Its confidence limits lie in
  \eqn{[0, 1]} and can extend below the guessing probability. Estimates
  and confidence limits for Pd and d-prime use a probability of a
  correct response at least as large as the guessing probability, so Pd
  and d-prime are non-negative.

  Standard errors for Pc are reported as \code{NA} at 0 or 1. Standard
  errors for Pd and d-prime are reported as \code{NA} when the estimated
  probability of a correct response is at or below chance or equals 1.

  If \code{double = "TRUE"}, the 'double' variants of the discrimination
  methods is used. For example in a double-triangle test each participant
  will perform two individual triangle tests and only obtain a correct
  answer in the double-triangle test if both of the answers to the
  individual triangle tests are correct. The guessing probability for
  the double methods are lower than in the conventional discrimination
  methods. If \eqn{p_g} is the guessing probability of the conventional
  discrimination method, then \eqn{p_g^2} is the guessing probability of
  the double variant of that discrimination method. All the double
  discrimination methods have their own psychometric functions.

  The \code{"Wald"} statistic is *NOT* recommended for practical
  use---it is included here for completeness and to allow comparisons.

  For \code{statistic = "score"}, the confidence interval is computed
  from Wilson's score interval, and the p-value for the hypothesis
  test is based on Pearson's chi-square test,
  cf. \code{\link{prop.test}}.

}
\value{
  An object of class \code{discrim} with elements
  \item{coefficients}{matrix of estimates, standard errors and
    confidence intervals}
  %% \item{res.glm}{the glm-object from the fitting process}
  %% \item{vcov}{variance-covariance matrix of the coefficients}
  %% \item{se}{named vector with standard error of the coefficients
  %%   (standard error of d-prime)}
  \item{data}{a named vector with the data supplied to the function}
  \item{p.value}{the p-value of the hypothesis test}
  \item{call}{the matched call}
  \item{test}{the type of test}
  \item{method}{the discrimination protocol}
  \item{double}{logical scalar; \code{TRUE} if a double discrimination
    method is used, otherwise \code{FALSE}}
  \item{statistic}{the statistic used for confidence intervals and
    p-value}
  \item{pd0}{the probability of discrimination under the
    null hypothesis}
  \item{alt.scale}{the scale for the alternative hypothesis,
    e.g.~\code{"d.prime"} or \code{"pd"}}
  \item{conf.level}{the confidence level}
  \item{stat.value}{for \code{statistic != "exact"} the value of the
    test statistic used to calculate the p-value}
  \item{df}{for \code{statistic == "score"} the number of degrees of
    freedom used for the Pearson chi-square test to calculate the
    p-value}
  \item{profile}{for \code{statistic == "likelihood"} the profile
    likelihood on the scale of Pc}
}
\references{
  Brockhoff, P.B. and Christensen, R.H.B (2010). Thurstonian
  models for sensory discrimination tests as generalized linear models.
  Food Quality and Preference, 21, pp. 330-338.

  Bi, J. (2001) The double discrimination methods. Food Quality and
  Preference, 12, pp. 507-513.
}
\author{Rune Haubo B Christensen and Per Bruun Brockhoff}

\seealso{ 
  \code{\link{discrimPwr}}, \code{\link{discrimSim}},
  \code{\link{discrimSS}}, \code{\link{samediff}},
  \code{\link{AnotA}}, \code{\link{findcr}},
  \code{\link[=profile.discrim]{profile}},
  \code{\link[=profile.discrim]{plot.profile}}
  \code{\link[=profile.discrim]{confint}}
  
  Link functions / discrimination protocols: 
  \code{\link{triangle}}, \code{\link{twoAFC}},
  \code{\link{threeAFC}}, \code{\link{duotrio}},
  \code{\link{tetrad}}, \code{\link{twofive}},
  \code{\link{twofiveF}}, \code{\link{hexad}},
}

\examples{
## Running the simple discrimination (difference) tests:
discrim(10, 15, method = "twoAFC")
discrim(10, 15, method = "threeAFC", statistic = "likelihood")
discrim(10, 15, method = "tetrad", statistic = "likelihood")
discrim(10, 15, method = "duotrio", conf.level = 0.90)
discrim(10, 15, method = "triangle", statistic = "score")

# Example of double duotrio discrimination test from Bi (2001):
discrim(35, 100, method = "duotrio", double=TRUE, statistic = "exact")
# Critical value for a sample size of 100 and a guessing probability of 1/4:
findcr(100, p0=1/4) # 33


## plot the distributions of sensory intensity:
m1 <- discrim(10, 15, method = "twoAFC")
plot(m1)

## A similarity test where less than chance successes are obtained:
discrim(22, 75, method = "triangle", d.prime0 = 1, test = "similarity")
\dontshow{
## Testing stability of results:
fm1 <- discrim(10, 15, method = "twoAFC")
fm2 <- discrim(10, 15, method = "threeAFC", statistic = "likelihood")
fm3 <- discrim(10, 15, method = "tetrad", statistic = "likelihood")
fm4 <- discrim(10, 15, method = "duotrio", conf.level = 0.90)
fm5 <- discrim(10, 15, method = "triangle", statistic = "score")
fm6 <- discrim(20, 75, method = "triangle", pd0 = .2, test = "similarity")

## The Pc interval stays on the binomial scale and can extend below chance.
binomial.ci <- binom.test(10, 15)$conf.int
stopifnot(max(abs(coef(fm1)["pc", 3:4] - binomial.ci)) < 1e-10,
          abs(fm1$p.value - pbinom(9, 15, .5, lower.tail = FALSE)) < 1e-10)

## Each endpoint of the likelihood interval meets the profile-deviance cutoff.
lik <- function(p) 2 * (dbinom(10, 15, 10/15, log = TRUE) -
                            dbinom(10, 15, p, log = TRUE))
for(fit in list(fm2, fm3)) {
    stopifnot(max(abs(lik(coef(fit)["pc", 3:4]) - qchisq(.95, 1))) < 1e-8,
              abs(fit$p.value - pnorm(sqrt(lik(1/3)), lower.tail = FALSE)) < 1e-10)
}
stopifnot(max(abs(coef(fm4)["pc", 3:4] - binom.test(10, 15, conf.level = .9)$conf.int)) < 1e-10,
          max(abs(coef(fm5)["pc", 3:4] - prop.test(10, 15, correct = FALSE)$conf.int)) < 1e-10,
          coef(fm6)["pc", "Estimate"] == 20/75,
          coef(fm6)["d-prime", "Estimate"] == 0)

stopifnot(findcr(100, p0=1/4) == 33,
          discrim(35, 100, method = "duotrio", double=TRUE, statistic = "exact")$p.value < 0.05)

}
}
\keyword{models}

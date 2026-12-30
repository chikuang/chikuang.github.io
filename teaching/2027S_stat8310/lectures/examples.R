# Each section runs in a fresh R session environment during the slide build.
# @ counts
y <- c(3, 2, 4, 1, 3)
c(n = length(y), total = sum(y), average = mean(y))
# @ vector
x <- c(1, 2, 3, 4, 5)
x * 2
x[x > 3]
# @ frame
scores <- data.frame(name = c("Alice", "Bob"),
                     score = c(90, 85))
scores[scores$score >= 90, ]
# @ logical
y <- c(3, 2, 4, 1, 3)
y >= 3
mean(y >= 3)
# @ missing
z <- c(3, NA, 1)
mean(z)
mean(z, na.rm = TRUE)
# @ functions
update_beta <- function(y, n, a = 1, b = 1) {
  c(shape1 = a + y, shape2 = b + n - y)
}
update_beta(2, 10)
# @ simulate
set.seed(8310)
p <- rbeta(10000, 3, 9)
round(c(mean(p), mean(p > 0.3)), 3)
# @ survey
degree <- c(.11, .19, .31, .53)
joint <- rep(.25, 4) * degree
sum(joint)
round(joint / sum(joint), 3)
# @ tail
dbinom(2, size = 10, prob = .2)
1 - pbinom(1, size = 10, prob = .2)
# @ beta
round(qbeta(c(.025, .5, .975), 3, 9), 3)
round(pbeta(.30, 3, 9, lower.tail = FALSE), 3)
# @ happy
round(119 / 131, 3)
round(qbeta(c(.025, .975), 119, 12), 3)
# @ rates
a <- 2 + c(217, 66)
b <- 1 + c(111, 44)
round(a / b, 3)
round(dnbinom(0, size = a, prob = b / (b + 1)), 3)
# @ means
set.seed(8310)
draws <- rgamma(10000, shape = 68, rate = 45)
round(c(mean(draws), 68 / 45), 4)
round(sd(draws) / sqrt(length(draws)), 5)
# @ paired
set.seed(8310)
u <- rgamma(10000, 219, rate = 112)
v <- rgamma(10000, 68, rate = 45)
p <- mean(u > v)
round(c(p, sqrt(p * (1 - p) / length(u))), 4)
# @ pred
set.seed(8310)
x <- rgamma(10000, 219, rate = 112)
y <- rgamma(10000, 68, rate = 45)
d <- rpois(10000, x) - rpois(10000, y)
round(c(mean(d > 0), mean(d == 0)), 3)
# @ midge
y <- c(1.64, 1.70, 1.72, 1.74, 1.82,
       1.82, 1.82, 1.90, 2.08)
round(c(mean(y), var(y)), 4)
# @ conditional
v <- 1 / (1 / .95^2 + 9 * 100)
m <- v * (1.9 / .95^2 + 100 * 16.24)
round(c(mean = m, sd = sqrt(v)), 4)
# @ gibbs
set.seed(8310)
y <- c(1.64,1.70,1.72,1.74,1.82,1.82,1.82,1.90,2.08)
tau <- 100
theta <- numeric(6000)
for (s in seq_along(theta)) {
  v <- 1 / (1/.95^2 + length(y)*tau)
  theta[s] <- rnorm(1, v*(1.9/.95^2 + tau*sum(y)), sqrt(v))
  rate <- (.01 + sum((y - theta[s])^2)) / 2
  tau <- rgamma(1, 5, rate = rate)
}
round(quantile(theta[1001:6000], c(.025,.5,.975)), 3)
# @ exact
y <- c(3, 2, 4, 1, 3)
a <- 2 + sum(y)
b <- 1 + length(y)
round(c(a / b, pgamma(2.8, a, rate = b)), 3)
# @ jags
library(rjags)
model <- "model {
  for (i in 1:n) { y[i] ~ dpois(theta) }
  theta ~ dgamma(2, 1)
  future ~ dpois(theta)
}"
y <- c(3, 2, 4, 1, 3)
init <- function(i) list(theta = i, .RNG.seed = 8310+i,
                         .RNG.name = "base::Mersenne-Twister")
fit <- jags.model(textConnection(model), quiet = TRUE,
  data = list(y = y, n = length(y)), n.chains = 3,
  inits = lapply(1:3, init))
update(fit, 1000, progress.bar = "none")
draws <- coda.samples(fit, c("theta", "future"),
                      n.iter = 5000, progress.bar = "none")
mat <- as.matrix(draws)
round(colMeans(mat), 3)
round(apply(mat, 2, sd), 3)
round(mean(mat[, "theta"] < 2.8), 3)
# @ mixture
set.seed(8310)
mu <- c(-3, 0, 3)
z <- sample(1:3, 10000, replace = TRUE,
            prob = c(.45, .10, .45))
x <- rnorm(length(z), mu[z], sqrt(1/3))
round(prop.table(table(z)), 3)
# @ acf
set.seed(8310)
x <- arima.sim(list(ar = .9), n = 4000)
r <- acf(x, lag.max = 4, plot = FALSE)$acf
round(as.numeric(r), 2)
# @ cov
S <- matrix(c(180, 95, 95, 240), 2, 2)
round(cov2cor(S), 3)
det(S)
# @ cond
mean2 <- 54 + 95 / 180 * (60 - 48)
var2 <- 240 - 95^2 / 180
round(c(mean2, sqrt(var2)), 2)
# @ ridge
set.seed(8310)
X <- matrix(rnorm(40 * 8), nrow = 40)
b <- c(2, -1.5, 1, rep(0, 5))
y <- X %*% b + rnorm(40, sd = 2)
fit <- function(k) solve(crossprod(X) + k * diag(8),
                         crossprod(X, y))
round(cbind(OLS = fit(0)[1:4], ridge = fit(10)[1:4]), 2)
# @ gp
x <- c(0, 1, 2)
K <- exp(-outer(x, x, "-")^2 / 2)
round(K, 2)
# @ predict
r <- exp(-.5)
m <- r * 2 / (1 + .25)
v <- 1 - r^2 / (1 + .25)
round(c(mean = m, latent = v, observed = v + .25), 3)

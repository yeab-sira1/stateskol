"""Exact (120 digit) Poisson values with the decimal module, for tests.
mu is used as the exact value of the float, so the truth belongs to the same mu
the code receives."""
from decimal import Decimal, getcontext
from functools import lru_cache

getcontext().prec = 120


class ExactPoisson:
    def __init__(self, mu):
        self.mu = Decimal(mu)
        self._pmf = [(-self.mu).exp()]          # pmf(0) = e^-mu
        self._cdf = [self._pmf[0]]

    def _extend(self, k):
        while len(self._pmf) <= k:
            i = len(self._pmf)                   # pmf(i) = pmf(i-1) * mu / i
            self._pmf.append(self._pmf[-1] * self.mu / i)
            self._cdf.append(self._cdf[-1] + self._pmf[-1])

    def pmf(self, k):
        self._extend(k)
        return self._pmf[k]

    def cdf(self, k):
        self._extend(k)
        return self._cdf[k]

    def sf(self, k):
        return 1 - self.cdf(k)                   # exact to 120 digits, ok down to 1e-100


@lru_cache(maxsize=None)
def exact(mu):
    return ExactPoisson(mu)


def rel_err(value, exact_value):
    """Relative error of a float against an exact Decimal (0 if both are 0)."""
    if exact_value == 0:
        return 0.0 if value == 0 else float("inf")
    return float(abs(Decimal(value) - exact_value) / exact_value)

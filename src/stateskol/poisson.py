"""poisson.py: Week 6, Core A reference (Poisson).

WHAT IS HERE
  Part 0  STUB errors    ParameterError, DomainError  (errors.py will own them)
  Part 1  POISSON BLOCK  helpers + class Poisson       (this is the whole of
                         poisson.py in the repository, below the imports)

HOW TO PUT IT IN THE REPOSITORY
  * Delete Part 0 and import the real errors instead:
        from stateskol.errors import ParameterError, DomainError
  * If the repository has a DiscreteDistribution base class, make the class
    inherit it:  class Poisson(DiscreteDistribution):
    and delete any method the base class already provides in the same way
    (ppf, rvs, std). Check the base class names first; I could not see it.
"""

import math
import random


# ============================================================================
# PART 0. STUB errors (delete when errors.py has them)
# ============================================================================
class ParameterError(ValueError):
    """A distribution parameter is outside its valid domain."""


class DomainError(ValueError):
    """An argument (such as a quantile q) is outside the range allowed."""


# ============================================================================
# PART 1. POISSON BLOCK
# ============================================================================
# --- BEGIN POISSON BLOCK: helpers and class Poisson (owner: ADD-NAME) ---
_TERM_FLOOR = 1e-18        # stop adding when a term is this small next to the sum
_MAX_TERMS = 10 ** 7       # a safety stop: a sum that needs more terms than this
                           # means mu is so large that the answer is not trusted


def _sum_shrinking(first_term, ratio_of):
    """Add up t0 + t1 + t2 + ..., where t0 = first_term and
    t(i+1) = t(i) * ratio_of(i), and the terms shrink.

    Stops when a term is below _TERM_FLOOR times the running total (what is
    left cannot change a float) or when a term is exactly 0 (a lower tail that
    has reached k = 0). If more than _MAX_TERMS terms are needed it raises
    OverflowError instead of running for hours.
    """
    total = first_term
    term = first_term
    for i in range(_MAX_TERMS):
        term = term * ratio_of(i)
        total = total + term
        if term <= _TERM_FLOOR * total:
            return total
    raise OverflowError("the tail sum needs more than 10**7 terms: mu is too large")


def _ppf_search(cdf, low, high, q):
    """Smallest integer k in [low, high] with cdf(k) >= q (cdf non-decreasing,
    cdf(high) >= q). Halves the range each time."""
    while low < high:
        middle = (low + high) // 2
        if cdf(middle) >= q:
            high = middle
        else:
            low = middle + 1
    return low


class Poisson:
    """Poisson distribution: the number of events in a fixed stretch of time or
    space when events come independently at a constant average rate mu.

    Parameters
    ----------
    mu : int or float, with 0 < mu < infinity. The average number of events.
         bool, str, NaN and infinity are refused.

    Support
    -------
    k in {0, 1, 2, ...}. There is no upper limit.

    Mathematical definitions
    ------------------------
        pmf(k) = exp(-mu) * mu**k / k!                      P(X = k)
        cdf(k) = P(X <= k) = pmf(0) + ... + pmf(floor(k))
        sf(k)  = P(X > k)  = 1 - cdf(k)
        mean = mu        var = mu        std = sqrt(mu)
    The mean EQUALS the variance. This "equi-dispersion" is what a Poisson
    model claims about the data; counts with variance above their mean break it.
    The pmf is evaluated in log space, k*ln(mu) - mu - lgamma(k + 1), so
    neither mu**k nor k! is ever built (both overflow quickly).

    Methods
    -------
    pmf(k), cdf(k), sf(k), ppf(q), mean(), var(), std(), rvs(size, seed)

    Errors
    ------
    - ParameterError : mu is not a number, is NaN or infinite, or is <= 0.
    - DomainError    : cdf/sf got a k that is NaN or not a number; ppf got a q
                       outside [0, 1] (or NaN, or not a number); rvs got a size
                       that is not a non-negative integer.
    pmf never raises: it returns 0.0 for a k outside the support (k < 0, a
    non-integer, NaN, infinity, bool, or not a number).

    >>> p = Poisson(5.0)
    >>> round(p.pmf(5), 5)
    0.17547
    >>> round(p.cdf(5), 5)
    0.61596
    >>> p.mean(), p.var()
    (5.0, 5.0)
    >>> p.ppf(0.5)
    5
    """

    def __init__(self, mu):
        if isinstance(mu, bool) or not isinstance(mu, (int, float)):
            raise ParameterError("mu must be a number, not " + repr(mu))
        if mu != mu or mu in (math.inf, -math.inf):
            raise ParameterError("mu must be finite, not " + repr(mu))
        if mu <= 0:
            raise ParameterError("mu must be greater than 0, not " + repr(mu))
        self.mu = float(mu)

    # ------------------------------------------------------------- moments
    def mean(self):
        return self.mu

    def var(self):
        return self.mu

    def std(self):
        return math.sqrt(self.mu)

    # ----------------------------------------------------------------- pmf
    def _log_pmf(self, k):
        """ln P(X = k) for an integer k >= 0."""
        return k * math.log(self.mu) - self.mu - math.lgamma(k + 1)

    def pmf(self, k):
        """P(X = k). 0.0 for any k outside the support (never an error)."""
        if isinstance(k, bool) or not isinstance(k, (int, float)):
            return 0.0
        if not math.isfinite(k) or k != int(k) or k < 0:
            return 0.0
        return min(1.0, math.exp(self._log_pmf(int(k))))

    # ------------------------------------------------------------ cdf / sf
    def _floor_k(self, k):
        """The integer j with F(k) = F(j): the floor of k. -1 stands for -inf
        and a very large number for +inf. NaN and non-numbers raise."""
        if isinstance(k, bool) or not isinstance(k, (int, float)):
            raise DomainError("k must be a number, not " + repr(k))
        if k != k:
            raise DomainError("k must not be NaN")
        if k == math.inf:
            return None            # above every finite k
        if k == -math.inf:
            return -1
        return math.floor(k)

    def _tail(self, j):
        """Return (lower, tail) for an integer j >= 0.

        lower True : tail = P(X <= j), summed from j down to 0.
        lower False: tail = P(X > j), summed from j + 1 upwards.
        The side AWAY from the mode is summed: its terms shrink from the first
        one, so it is the small side and keeps all its digits; the other side
        is 1 minus it. The mode is floor(mu) (for a whole mu, mu - 1 as well).
        Each term comes from the one before by one multiplication:
            pmf(k - 1) = pmf(k) * k / mu          (going down)
            pmf(k + 1) = pmf(k) * mu / (k + 1)    (going up)
        """
        mu = self.mu
        if j < math.floor(mu):
            return True, _sum_shrinking(self.pmf(j), lambda i: (j - i) / mu)
        return False, _sum_shrinking(self.pmf(j + 1), lambda i: mu / (j + 2 + i))

    def cdf(self, k):
        """P(X <= k), for any real k (the floor of k is used).
        Errors: DomainError if k is NaN or not a number.

        >>> Poisson(1.0).cdf(2)
        0.9196986029286058
        >>> Poisson(1.0).cdf(-1), Poisson(1.0).cdf(2.9) == Poisson(1.0).cdf(2)
        (0.0, True)
        """
        j = self._floor_k(k)
        if j is None:
            return 1.0
        if j < 0:
            return 0.0
        lower, tail = self._tail(j)
        return min(1.0, tail if lower else 1.0 - tail)

    def sf(self, k):
        """P(X > k), computed in the tail. Never 1 - cdf(k) when k is in the
        upper tail: that subtraction loses every digit once cdf(k) rounds to
        1.0. For mu = 5, k = 60 the true value is about 6e-44 and
        1 - cdf(60) gives 0.0.

        >>> Poisson(5.0).sf(60) > 0.0 and 1.0 - Poisson(5.0).cdf(60) == 0.0
        True
        """
        j = self._floor_k(k)
        if j is None:
            return 0.0
        if j < 0:
            return 1.0
        lower, tail = self._tail(j)
        return min(1.0, 1.0 - tail if lower else tail)

    # ----------------------------------------------------------------- ppf
    def ppf(self, q):
        """The quantile function: the smallest integer k with cdf(k) >= q.

        q must be a number in [0, 1], else DomainError.
        ppf(0) is 0. ppf(1) is math.inf: the support has no top, so no finite
        k reaches probability 1 (scipy does the same).
        Method: double an upper bound until cdf(bound) >= q, then binary search
        between 0 and the bound.
        Round trip: ppf(cdf(k)) == k when cdf(k) < 1.0 and cdf(k - 1) < cdf(k).
        Once cdf(k) rounds to exactly 1.0 (the missing tail is below 1.1e-16),
        ppf(cdf(k)) is inf, not k.

        >>> Poisson(1.0).ppf(0.5), Poisson(1.0).ppf(0.99)
        (1, 4)
        """
        if isinstance(q, bool) or not isinstance(q, (int, float)) or q != q or q < 0.0 or q > 1.0:
            raise DomainError("q must be a number in [0, 1], not " + repr(q))
        if q == 0.0:
            return 0
        if q == 1.0:
            return math.inf
        high = max(1, math.ceil(self.mu))
        while self.cdf(high) < q:
            high = high * 2
        return _ppf_search(self.cdf, 0, high, q)

    # ----------------------------------------------------------------- rvs
    def rvs(self, size=1, seed=None):
        """size random values, by inversion: ppf of a uniform number.
        The same seed gives the same list. size must be a non-negative int.

        >>> Poisson(3.0).rvs(3, seed=1) == Poisson(3.0).rvs(3, seed=1)
        True
        """
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise DomainError("size must be a non-negative integer, not " + repr(size))
        rng = random.Random(seed)
        return [self.ppf(rng.random()) for _ in range(size)]
# --- END POISSON BLOCK ---

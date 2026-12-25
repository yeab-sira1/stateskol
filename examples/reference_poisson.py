"""Core A: compare Poisson pmf, cdf, sf, ppf and moments with scipy.stats.poisson.

scipy is used ONLY here, as the trusted answer to compare with; the package
never uses it. If scipy is not installed the script prints SKIPPED and exits 0
(CI and a clean install have no scipy).

Run from the repository root:  python examples/reference_poisson.py

Mapping:  Poisson(mu).pmf(k) <-> scipy.stats.poisson(mu).pmf(k), same for
          cdf, sf, ppf, mean(), var().
Known difference: ppf(1.0) is inf in both. ppf(0.0): the package returns 0,
          scipy returns -1 (the value just below the support), so q = 0 is left out.

Tolerance. The pmf is evaluated in log space, k*ln(mu) - mu - lgamma(k + 1).
Those three numbers have a size M = |k ln mu| + mu + ln(k!), each is rounded
to about EPS = 2.2e-16 of its size, and the answer is exp() of their sum. So
the relative error is about EPS * M and grows with mu and k:
        allowed = 2 * (4*EPS + 3*EPS*M)  + 4e-15
(this script allows twice the rule used against exact integers in the tests,
because scipy has rounding of its own). The brief's 1e-14 holds where M is
below about 10: small mu, k up to a dozen. The last column says whether each
row also met 1e-14.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
try:
    from scipy import stats
except ModuleNotFoundError:
    print("SKIPPED: scipy is not installed, so there is nothing to compare with.")
    sys.exit(0)

from stateskol.distributions.poisson import Poisson

EPS = 2.0 ** -52


def size_M(mu, k):
    return abs(k * math.log(mu)) + mu + math.lgamma(k + 1)


ok_all = True
print("%8s | %-10s %-10s %-10s | %-9s | %-9s | %s" % (
    "mu", "worst pmf", "worst cdf", "worst sf", "ppf same", "allowed", "all <= 1e-14"))
for mu in (0.1, 1.0, 5.0, 20.0, 100.0, 1000.0, 10000.0):
    mine, ref = Poisson(mu), stats.poisson(mu)
    kmax = int(mu + 12 * math.sqrt(mu) + 30)
    worst = {"pmf": 0.0, "cdf": 0.0, "sf": 0.0}
    allowed = 0.0
    for k in range(0, kmax + 1, max(1, kmax // 120)):
        for name, got, want in (("pmf", mine.pmf(k), ref.pmf(k)),
                                ("cdf", mine.cdf(k), ref.cdf(k)),
                                ("sf", mine.sf(k), ref.sf(k))):
            if want < 1e-300:
                continue
            worst[name] = max(worst[name], abs(got - want) / want)
            allowed = max(allowed, 2 * (4 * EPS + 3 * EPS * size_M(mu, k + 1)) + 4e-15)
    qs = [i / 200 for i in range(1, 200)] + [0.999999, 1.0]
    same = sum(mine.ppf(q) == (ref.ppf(q) if math.isinf(ref.ppf(q)) else int(ref.ppf(q))) for q in qs)
    moments = mine.mean() == ref.mean() and mine.var() == ref.var()
    ok = (max(worst.values()) <= allowed and same == len(qs) and moments)
    ok_all = ok_all and ok
    print("%8g | %-10.1e %-10.1e %-10.1e | %3d of %-3d | %.1e   | %s %s" % (
        mu, worst["pmf"], worst["cdf"], worst["sf"], same, len(qs), allowed,
        "yes" if max(worst.values()) <= 1e-14 else "no ", "OK" if ok else "FAIL"))
print()
print("ALL COMPARISONS MATCH" if ok_all else "SOME COMPARISONS FAILED")
sys.exit(0 if ok_all else 1)

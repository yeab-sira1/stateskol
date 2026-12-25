"""Core A tests: Poisson.

Truth comes from exact 120-digit arithmetic (tests/exact_poisson.py), never from
scipy; scipy is only the reference check at the end (skipped if not installed).

Accuracy rule used by the tests (measured, see tools/measure.py):
    relative error <= 4*EPS + 3*EPS*M,   M = |k ln(mu)| + mu + ln(k!)
M is the size of the three numbers that the log-space pmf adds and subtracts.
Each has a rounding error of about EPS times its size, and the result is
exp(...) of their sum, so M sets the error. Small mu and k: about 1e-15.
"""
import math
import random
from fractions import Fraction

import pytest

import stateskol.distributions.poisson as poisson_module
from exact_poisson import exact, rel_err
from stateskol.distributions.poisson import Poisson, ParameterError, DomainError

EPS = 2.0 ** -52


def size_M(mu, k):
    return abs(k * math.log(mu)) + mu + math.lgamma(k + 1)


def tol(mu, k):
    """Allowed relative error at (mu, k). For cdf and sf use k + 1 (the first
    term that is summed)."""
    return 4 * EPS + 3 * EPS * size_M(mu, k)


MUS = [0.001, 0.1, 0.5, 1.0, 2.5, 5.0, 20.0, 100.0, 1000.0]


def k_range(mu, step_target=60):
    kmax = int(mu + 12 * math.sqrt(mu) + 30)
    return range(0, kmax + 1, max(1, kmax // step_target))


# ------------------------------------------------------------ hand-worked
# By hand: pmf(k) = exp(-mu) * mu**k / k!.  For mu = 1 every pmf is exp(-1) / k!,
# and cdf(2) = (1 + 1 + 1/2) / e = 2.5 / e.
HAND_1 = {
    "pmf": [0.36787944117144233, 0.36787944117144233, 0.18393972058572117,
            0.061313240195240384, 0.015328310048810096],
    "cdf": [0.36787944117144233, 0.7357588823428847, 0.9196986029286058,
            0.9810118431238462, 0.9963401531726563],
}
# For mu = 5: pmf(0) = exp(-5), pmf(1) = 5 exp(-5), pmf(2) = 12.5 exp(-5),
# pmf(3) = 20.8333 exp(-5), pmf(4) = pmf(5) = 26.0417 exp(-5).
HAND_5 = {
    "pmf": [0.006737946999085467, 0.03368973499542734, 0.08422433748856833,
            0.14037389581428056, 0.1754673697678507, 0.1754673697678507,
            0.1462228081398756],
    "cdf": [0.006737946999085467, 0.040427681994512805, 0.12465201948308115,
            0.2650259152973617, 0.4404932850652124, 0.6159606548330632,
            0.7621834629729387],
}


@pytest.mark.parametrize("mu,table", [(1.0, HAND_1), (5.0, HAND_5)])
def test_hand_worked_values(mu, table):
    p = Poisson(mu)
    for k, want in enumerate(table["pmf"]):
        assert p.pmf(k) == pytest.approx(want, rel=5e-15), ("pmf", mu, k)
    for k, want in enumerate(table["cdf"]):
        assert p.cdf(k) == pytest.approx(want, rel=5e-15), ("cdf", mu, k)
        assert p.sf(k) == pytest.approx(1.0 - want, abs=1e-15), ("sf", mu, k)


def test_hand_worked_recurrence_mu_5():
    # pmf(k + 1) = pmf(k) * mu / (k + 1): 5/1, 5/2, 5/3, ...
    p = Poisson(5.0)
    for k in range(10):
        assert p.pmf(k + 1) == pytest.approx(p.pmf(k) * 5.0 / (k + 1), rel=2e-15)


def test_hand_worked_ties_at_the_mode():
    # for a whole mu the two neighbours of mu have the same pmf: 4 and 5 for mu = 5
    p = Poisson(5.0)
    assert p.pmf(4) == pytest.approx(p.pmf(5), rel=2e-15)


def test_hand_worked_quantiles():
    # smallest k with cdf(k) >= q, read from the cdf tables above (q off the jumps).
    # mu = 1: cdf = 0.368, 0.736, 0.920, 0.981, 0.996.
    #   q 0.3 -> 0; 0.5 -> 1 (0.368 < 0.5 <= 0.736); 0.8 -> 2; 0.95 -> 3; 0.99 -> 4.
    # mu = 5: cdf = 0.0067, 0.0404, 0.125, 0.265, 0.440, 0.616, 0.762, 0.867, 0.932.
    #   q 0.005 -> 0; 0.05 -> 2 (cdf(1) = 0.0404 < 0.05); 0.3 -> 4 (cdf(3) = 0.265 < 0.3);
    #   0.5 -> 5; 0.7 -> 6; 0.9 -> 8 (cdf(7) = 0.867 < 0.9 <= 0.932).
    p1, p5 = Poisson(1.0), Poisson(5.0)
    assert [p1.ppf(q) for q in (0.3, 0.5, 0.8, 0.95, 0.99)] == [0, 1, 2, 3, 4]
    assert [p5.ppf(q) for q in (0.005, 0.05, 0.3, 0.5, 0.7, 0.9)] == [0, 2, 4, 5, 6, 8]


def test_doc_claims_in_the_docstring():
    p = Poisson(5.0)
    assert round(p.pmf(5), 5) == 0.17547 and round(p.cdf(5), 5) == 0.61596
    assert p.sf(60) > 0.0 and 1.0 - p.cdf(60) == 0.0


# ----------------------------------------------------------- equi-dispersion
@pytest.mark.parametrize("mu", [0.001, 0.5, 1, 5, 20, 1e6, 12345.678])
def test_mean_equals_variance_equals_mu(mu):
    p = Poisson(mu)
    assert p.mean() == mu and p.var() == mu and p.var() / p.mean() == 1.0
    assert p.std() == math.sqrt(mu)


@pytest.mark.parametrize("mu", [0.5, 5.0, 20.0, 100.0])
def test_moments_by_summing_the_pmf(mu):
    """The mean and variance computed from the pmf alone are both mu."""
    kmax = int(mu + 15 * math.sqrt(mu) + 30)
    p = Poisson(mu)
    pm = [p.pmf(k) for k in range(kmax + 1)]
    mean = math.fsum(k * pm[k] for k in range(kmax + 1))
    var = math.fsum((k - mean) ** 2 * pm[k] for k in range(kmax + 1))
    assert mean == pytest.approx(mu, rel=1e-12)
    assert var == pytest.approx(mu, rel=1e-12)


def test_sample_is_equi_dispersed():
    """20000 draws: sample mean and variance both near mu, within 5 standard errors.
    Standard error of the mean is sqrt(mu / n); of the variance sqrt(mu (1 + 2 mu) / n)."""
    mu, n = 5.0, 20000
    xs = Poisson(mu).rvs(n, seed=2024)
    m = sum(xs) / n
    v = sum((x - m) ** 2 for x in xs) / (n - 1)
    assert abs(m - mu) < 5 * math.sqrt(mu / n)
    assert abs(v - mu) < 5 * math.sqrt(mu * (1 + 2 * mu) / n)


# ------------------------------------------------- the rare-event limit
def binomial_pmfs(n, p, kmax):
    """Binomial(n, p) pmf for k = 0..kmax, by the ratio recurrence in float
    (independent of Poisson and of Core B)."""
    out = [math.exp(n * math.log1p(-p))]
    for k in range(kmax):
        out.append(out[-1] * (n - k) / (k + 1) * p / (1 - p))
    return out


@pytest.mark.parametrize("mu", [1.0, 5.0])
def test_binomial_converges_to_poisson(mu):
    """Bin(n, mu/n) -> Poisson(mu) as n grows. The total variation distance
    (half the sum of |differences|) must fall and stay under Le Cam's bound
    n * p**2 = mu**2 / n."""
    p = Poisson(mu)
    distances = []
    for n in (10, 100, 1000, 10000, 100000):
        kmax = int(mu + 15 * math.sqrt(mu) + 30)
        b = binomial_pmfs(n, mu / n, min(kmax, n))
        diff = sum(abs((b[k] if k < len(b) else 0.0) - p.pmf(k)) for k in range(kmax + 1))
        tv = 0.5 * diff
        assert tv <= mu ** 2 / n, (mu, n, tv)
        distances.append(tv)
    assert all(distances[i] > distances[i + 1] for i in range(len(distances) - 1))
    assert distances[-1] < 1e-4 * mu


# ---------------------------------------------------- sum to one (truncation)
@pytest.mark.parametrize("mu", [0.001, 0.1, 1.0, 5.0, 20.0])
def test_sum_to_one_with_dynamic_truncation_1e14(mu):
    """The brief's rule: k_max = ppf(1 - 1e-15) + 10, sum within 1e-14 of 1."""
    p = Poisson(mu)
    kmax = p.ppf(1.0 - 1e-15) + 10
    assert abs(sum(p.pmf(k) for k in range(kmax + 1)) - 1.0) <= 1e-14
    assert abs(math.fsum(p.pmf(k) for k in range(kmax + 1)) - 1.0) <= 1e-14


@pytest.mark.parametrize("mu", [100.0, 1000.0, 10000.0])
def test_sum_to_one_larger_mu_within_the_accuracy_rule(mu):
    """For larger mu the pmf itself has error about 3*EPS*M, so the sum can only
    be that close to 1. The test uses that rule, not 1e-14."""
    p = Poisson(mu)
    kmax = p.ppf(1.0 - 1e-15) + 10
    total = math.fsum(p.pmf(k) for k in range(kmax + 1))
    assert abs(total - 1.0) <= 4 * EPS + 3 * EPS * size_M(mu, int(mu))


# -------------------------------------------------------------- boundary pack
@pytest.mark.parametrize("bad", [0, 0.0, -1, -0.5, -1e-300, math.nan, math.inf, -math.inf,
                                 True, False, "5", None, [5]])
def test_bad_mu_raises_parameter_error(bad):
    # the temporary class name must match errors.py, so the test survives the swap
    with pytest.raises(Exception) as info:
        Poisson(bad)
    assert type(info.value).__name__ == "ParameterError"
    assert isinstance(info.value, ValueError)


def test_mu_int_is_accepted_and_stored_as_float():
    assert Poisson(3).mu == 3.0 and isinstance(Poisson(3).mu, float)


def test_tiny_mu():
    p = Poisson(1e-300)
    assert p.pmf(0) == 1.0 and p.cdf(0) == 1.0     # exp(-1e-300) rounds to 1.0
    assert p.sf(0) == pytest.approx(1e-300, rel=1e-12)   # the tail is still there
    assert p.ppf(0.5) == 0 and p.ppf(0.999999) == 0


@pytest.mark.parametrize("bad", [-1, -0.5, 1.5, 2.0000001, math.nan, math.inf, -math.inf,
                                 True, False, "3", None, [3], 1 + 0j])
def test_pmf_outside_support_is_zero_never_an_error(bad):
    assert Poisson(5.0).pmf(bad) == 0.0


def test_pmf_accepts_whole_floats_and_ints():
    p = Poisson(5.0)
    assert p.pmf(3.0) == p.pmf(3) and p.pmf(0) > 0.0


@pytest.mark.parametrize("bad", [math.nan, True, False, "3", None, [1]])
def test_cdf_sf_bad_k_raises_domain_error(bad):
    p = Poisson(5.0)
    for call in (p.cdf, p.sf):
        with pytest.raises(DomainError):
            call(bad)


def test_cdf_sf_edges_and_real_k():
    p = Poisson(5.0)
    assert p.cdf(-1) == 0.0 and p.sf(-1) == 1.0 and p.cdf(-0.5) == 0.0
    assert p.cdf(-math.inf) == 0.0 and p.sf(-math.inf) == 1.0
    assert p.cdf(math.inf) == 1.0 and p.sf(math.inf) == 0.0
    assert p.cdf(2.9) == p.cdf(2) and p.sf(2.9) == p.sf(2)
    assert p.cdf(2.0) == p.cdf(2) and p.cdf(10 ** 20) == 1.0 and p.sf(10 ** 20) == 0.0


@pytest.mark.parametrize("bad", [-0.1, 1.0000001, 2, -1, math.nan, math.inf, True, "0.5", None])
def test_ppf_bad_q_raises_domain_error(bad):
    with pytest.raises(DomainError):
        Poisson(5.0).ppf(bad)


def test_ppf_ends():
    p = Poisson(5.0)
    assert p.ppf(0) == 0 and p.ppf(0.0) == 0 and isinstance(p.ppf(0.5), int)
    assert p.ppf(1) == math.inf and p.ppf(1.0) == math.inf


def test_large_mu_does_not_overflow():
    p = Poisson(1e6)
    assert 0.5 < p.cdf(10 ** 6) < 0.501
    assert p.cdf(10 ** 6) + p.sf(10 ** 6) == pytest.approx(1.0, abs=2.3e-16)
    assert p.pmf(10 ** 6) == pytest.approx(1 / math.sqrt(2 * math.pi * 1e6), rel=1e-5)
    k = p.ppf(0.5)
    assert p.cdf(k) >= 0.5 and p.cdf(k - 1) < 0.5


def test_underflow_gives_zero_not_an_error():
    p = Poisson(1000.0)
    assert p.pmf(0) == 0.0 and p.cdf(0) == 0.0 and p.sf(0) == 1.0
    assert p.sf(100000) == 0.0 and p.cdf(100000) == 1.0


def test_a_sum_that_would_never_end_stops_with_an_error(monkeypatch):
    monkeypatch.setattr(poisson_module, "_MAX_TERMS", 100)
    with pytest.raises(OverflowError):
        Poisson(1e6).cdf(10 ** 6)


# ---------------------------------------------------- order and complement laws
@pytest.mark.parametrize("mu", MUS)
def test_cdf_non_decreasing_sf_non_increasing(mu):
    p = Poisson(mu)
    ks = [-1] + list(k_range(mu, 150)) + [int(mu + 20 * math.sqrt(mu) + 40)]
    c = [p.cdf(k) for k in ks]
    s = [p.sf(k) for k in ks]
    assert all(0.0 <= x <= 1.0 for x in c + s)
    assert all(c[i] <= c[i + 1] for i in range(len(c) - 1)), "cdf went down"
    assert all(s[i] >= s[i + 1] for i in range(len(s) - 1)), "sf went up"
    assert c[0] == 0.0 and s[0] == 1.0 and c[-1] > 1 - 1e-9


@pytest.mark.parametrize("mu", MUS)
def test_cdf_plus_sf_is_one(mu):
    p = Poisson(mu)
    for k in k_range(mu, 150):
        assert abs(p.cdf(k) + p.sf(k) - 1.0) <= 2.3e-16


@pytest.mark.parametrize("mu", [0.5, 1.0, 5.0, 20.0, 100.0])
def test_cdf_is_the_running_sum_of_pmf(mu):
    p = Poisson(mu)
    running = 0.0
    for k in range(int(mu + 6 * math.sqrt(mu) + 10)):
        running += p.pmf(k)
        assert p.cdf(k) == pytest.approx(running, rel=1e-12 + 5e-14 * size_M(mu, k) / 10)


# ----------------------------------------------- the survival trap, in the tail
def test_sf_far_tail_is_not_one_minus_cdf():
    p = Poisson(5.0)
    e = exact(5.0)
    assert 1.0 - p.cdf(60) == 0.0
    assert p.sf(60) > 0.0
    assert rel_err(p.sf(60), e.sf(60)) <= tol(5.0, 61)


def test_sf_far_tail_larger_mu():
    p, e = Poisson(100.0), exact(100.0)
    assert 1.0 - p.cdf(250) == 0.0 and p.sf(250) > 0.0
    assert rel_err(p.sf(250), e.sf(250)) <= tol(100.0, 251)


# ----------------------------------------------------- against exact truth
@pytest.mark.parametrize("mu", MUS)
def test_pmf_cdf_sf_match_exact_within_the_accuracy_rule(mu):
    p, e = Poisson(mu), exact(mu)
    for k in k_range(mu):
        if e.pmf(k) > 1e-300:
            assert rel_err(p.pmf(k), e.pmf(k)) <= tol(mu, k), ("pmf", mu, k)
        if e.cdf(k) > 1e-300:
            assert rel_err(p.cdf(k), e.cdf(k)) <= tol(mu, k + 1), ("cdf", mu, k)
        s = e.sf(k)
        if 1e-100 < s < 1:
            assert rel_err(p.sf(k), s) <= tol(mu, k + 1), ("sf", mu, k)


@pytest.mark.parametrize("mu", [0.1, 1.0, 5.0])
def test_small_cases_meet_1e14_where_the_brief_asks_for_it(mu):
    """Where M is small (small mu, k up to a dozen) the error really is below 1e-14."""
    p, e = Poisson(mu), exact(mu)
    for k in range(0, 13):
        assert rel_err(p.pmf(k), e.pmf(k)) <= 1e-14
        assert rel_err(p.cdf(k), e.cdf(k)) <= 1e-14
        assert rel_err(p.sf(k), e.sf(k)) <= 1e-14


# ---------------------------------------------------------------- ppf laws
@pytest.mark.parametrize("mu", MUS)
def test_ppf_definition_on_random_q(mu):
    p = Poisson(mu)
    rnd = random.Random(int(mu * 1000) + 7)
    for _ in range(60):
        q = rnd.random()
        k = p.ppf(q)
        assert k >= 0 and p.cdf(k) >= q
        assert k == 0 or p.cdf(k - 1) < q


@pytest.mark.parametrize("mu", [0.1, 1.0, 5.0, 20.0])
def test_ppf_equals_a_linear_search(mu):
    p = Poisson(mu)
    for i in range(1, 100):
        q = i / 100
        k = 0
        while p.cdf(k) < q:
            k += 1
        assert p.ppf(q) == k, (mu, q)


@pytest.mark.parametrize("mu", [0.5, 1.0, 5.0, 20.0, 100.0])
def test_round_trip_ppf_of_cdf(mu):
    p = Poisson(mu)
    for k in range(0, int(mu + 8 * math.sqrt(mu) + 10)):
        c = p.cdf(k)
        r = p.ppf(c)
        if c == 1.0:                       # saturated: ppf(1) is inf, the support has no top
            assert r == math.inf
            continue
        assert r <= k and p.cdf(r) == c
        if k == 0 or p.cdf(k - 1) < c:
            assert r == k


def test_ppf_non_decreasing_in_q():
    p = Poisson(30.0)
    r = [p.ppf(i / 500) for i in range(500)]
    assert all(r[i] <= r[i + 1] for i in range(len(r) - 1))


def test_ppf_very_close_to_one_is_finite_and_in_the_tail():
    p = Poisson(5.0)
    k = p.ppf(1.0 - 1e-15)
    assert isinstance(k, int) and 20 <= k <= 40
    assert p.sf(k) <= 1.2e-15 and p.sf(k - 1) > 1e-16


# ----------------------------------------------------------------------- rvs
def test_rvs_same_seed_same_values_and_different_seed_differs():
    p = Poisson(5.0)
    assert p.rvs(50, seed=1) == p.rvs(50, seed=1)
    assert p.rvs(50, seed=1) != p.rvs(50, seed=2)


def test_rvs_values_and_sizes():
    p = Poisson(5.0)
    xs = p.rvs(200, seed=3)
    assert len(xs) == 200 and all(isinstance(x, int) and x >= 0 for x in xs)
    assert p.rvs(0, seed=1) == [] and len(p.rvs(seed=1)) == 1
    assert len(p.rvs(3)) == 3          # seed None is allowed


@pytest.mark.parametrize("bad", [-1, 2.5, True, "3", None, math.nan])
def test_rvs_bad_size_raises_domain_error(bad):
    with pytest.raises(DomainError):
        Poisson(5.0).rvs(bad)


def test_rvs_frequencies_match_the_pmf():
    p, n = Poisson(2.0), 20000
    xs = p.rvs(n, seed=11)
    for k in range(0, 7):
        freq = xs.count(k) / n
        se = math.sqrt(p.pmf(k) * (1 - p.pmf(k)) / n)
        assert abs(freq - p.pmf(k)) < 5 * se


# ------------------------------------------------------------ scipy reference
def test_scipy_parity():
    st = pytest.importorskip("scipy.stats")
    worst = 0.0
    for mu in (0.1, 1.0, 5.0, 20.0, 100.0, 1000.0):
        p, ref = Poisson(mu), st.poisson(mu)
        for k in k_range(mu, 40):
            for got, want, kk in ((p.pmf(k), ref.pmf(k), k), (p.cdf(k), ref.cdf(k), k + 1),
                                  (p.sf(k), ref.sf(k), k + 1)):
                if want < 1e-300:
                    continue
                err = abs(got - want) / want
                assert err <= 2 * tol(mu, kk) + 4e-15, (mu, k, err)
        for q in (0.001, 0.05, 0.25, 0.5, 0.75, 0.95, 0.999):
            assert p.ppf(q) == int(ref.ppf(q)), (mu, q)
        assert p.mean() == ref.mean() and p.var() == ref.var()

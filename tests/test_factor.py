"""Tests for integer factorization, Mersenne orders, and GF(2)[x] polynomial factorization."""

from __future__ import annotations

import math
import random
import time

import pytest

from gf2_schedule_audit.factor import (
    distinct_degree_factor,
    equal_degree_factor,
    factor_poly,
    is_irreducible,
    is_primitive,
    split_x_power,
    square_free_factor,
)
from gf2_schedule_audit.gf2_poly import (
    X,
    deg,
    deriv,
    from_exponents,
    gcd,
    mod,
    mul,
    parse_poly,
    powmod,
)
from gf2_schedule_audit.int_factor import (
    _factor_int_cached,
    _mersenne_factors_cached,
    factor_int,
    is_prime_int,
    mersenne_order_factors,
    prime_divisors,
)


def _poly_pow(base: int, exp: int) -> int:
    acc = 1
    cur = base
    e = exp
    while e > 0:
        if e & 1:
            acc = mul(acc, cur)
        e >>= 1
        if e:
            cur = mul(cur, cur)
    return acc


def _reconstruct_poly(factors: list[tuple[int, int]]) -> int:
    acc = 1
    for g, e in factors:
        acc = mul(acc, _poly_pow(g, e))
    return acc


def _sample_irreducible(degree: int, rng: random.Random) -> int:
    if degree == 1:
        return 0b11
    high = 1 << degree
    while True:
        candidate = high | (rng.randrange(0, 1 << (degree - 1)) << 1) | 1
        if is_irreducible(candidate):
            return candidate


def test_is_prime_int_and_factor_int_basics() -> None:
    assert not is_prime_int(-7)
    assert not is_prime_int(0)
    assert not is_prime_int(1)
    assert is_prime_int(2)
    assert is_prime_int(3)
    assert not is_prime_int(4)
    assert is_prime_int(997)
    assert is_prime_int(1009)
    # Strong pseudoprimes and Carmichael numbers must be rejected
    for composite in (561, 1105, 1729, 2047, 341550071728321, (1 << 67) - 1):
        assert not is_prime_int(composite)
    # Mersenne primes M_61, M_89, M_107, M_127
    for exp in (61, 89, 107, 127):
        assert is_prime_int((1 << exp) - 1)

    assert factor_int(1) == {}
    assert prime_divisors(1) == ()
    with pytest.raises(ValueError, match="n >= 1"):
        factor_int(0)
    with pytest.raises(ValueError, match="n >= 1"):
        prime_divisors(-3)

    # Cache mutation isolation: mutating returned dict must not corrupt subsequent calls
    f360 = factor_int(360)
    assert f360 == {2: 3, 3: 2, 5: 1}
    f360[99991] = 7
    assert factor_int(360) == {2: 3, 3: 2, 5: 1}
    assert prime_divisors(360) == (2, 3, 5)

    # Perfect square of a large prime and a 96-bit semiprime
    big_prime_a = 1000000007
    big_prime_b = 4294967311
    assert factor_int(big_prime_a * big_prime_a) == {big_prime_a: 2}
    assert factor_int(big_prime_a * big_prime_b) == {big_prime_a: 1, big_prime_b: 1}


def test_mersenne_order_factors_1_to_128_speed_and_exactness() -> None:
    with pytest.raises(ValueError, match="d >= 1"):
        mersenne_order_factors(0)

    _mersenne_factors_cached.cache_clear()
    _factor_int_cached.cache_clear()

    t0 = time.perf_counter()
    all_results = [mersenne_order_factors(d) for d in range(1, 129)]
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"mersenne_order_factors(1..128) took {elapsed:.3f}s"

    assert all_results[0] == {}
    for d, factors in enumerate(all_results, start=1):
        keys = list(factors.keys())
        assert keys == sorted(keys)
        expected = (1 << d) - 1
        prod = 1
        for p, e in factors.items():
            assert e >= 1
            assert is_prime_int(p), f"non-prime factor {p} for d={d}"
            prod *= p**e
        assert prod == expected, f"product mismatch at d={d}"


def test_exhaustive_irreducibility_and_primitivity_degrees_1_to_10() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        is_irreducible(-1)
    with pytest.raises(ValueError, match="non-negative"):
        is_primitive(-1)

    assert not is_irreducible(0)
    assert not is_irreducible(1)
    assert not is_primitive(0)
    assert not is_primitive(1)

    irred_set: set[int] = set()
    for d in range(1, 11):
        lo = 1 << d
        hi = 1 << (d + 1)
        order = (1 << d) - 1
        proper_order_divisors = [k for k in range(1, order) if order % k == 0]
        for f in range(lo, hi):
            # Brute-force irreducibility by trial division against irreducibles of deg <= d // 2
            limit_deg = d // 2
            brute_irred = all(mod(f, g) != 0 for g in irred_set if deg(g) <= limit_deg)
            assert is_irreducible(f) is brute_irred, f"irreducibility mismatch for f={f:#b}"
            if brute_irred:
                irred_set.add(f)

            # Brute-force primitivity check
            if not brute_irred or (f & 1) == 0:
                brute_prim = False
            elif d == 1:
                brute_prim = f == 0b11
            else:
                brute_prim = powmod(X, order, f) == 1 and all(
                    powmod(X, k, f) != 1 for k in proper_order_divisors
                )
            assert is_primitive(f) is brute_prim, f"primitivity mismatch for f={f:#b}"


def test_standard_64_and_128_bit_polynomials() -> None:
    # IEEE P1619 XTS-AES / GCM primitive degree-128 pentanomial
    xts_gcm_128 = parse_poly("x^128 + x^7 + x^2 + x + 1")
    assert is_irreducible(xts_gcm_128)
    assert is_primitive(xts_gcm_128)

    # ECMA-182 degree-64 primitive polynomial x^64 + x^4 + x^3 + x + 1 and its square
    poly_64 = parse_poly("x^64 + x^4 + x^3 + x + 1")
    assert is_irreducible(poly_64)
    assert is_primitive(poly_64)

    poly_64_sq = mul(poly_64, poly_64)
    assert not is_irreducible(poly_64_sq)
    assert not is_primitive(poly_64_sq)
    assert factor_poly(poly_64_sq) == [(poly_64, 2)]

    # Non-primitive irreducibles: cyclotomic Phi_5(x) of order 5, x^6 + x^3 + 1 of order 9
    phi_5 = parse_poly("x^4 + x^3 + x^2 + x + 1")
    assert is_irreducible(phi_5)
    assert not is_primitive(phi_5)
    assert powmod(X, 5, phi_5) == 1

    ord_9 = parse_poly("x^6 + x^3 + 1")
    assert is_irreducible(ord_9)
    assert not is_primitive(ord_9)
    assert powmod(X, 9, ord_9) == 1

    # Degree-127 Mersenne-degree irreducible trinomial x^127 + x + 1 (order 2^127 - 1 is prime)
    trinom_127 = from_exponents((127, 1, 0))
    assert is_irreducible(trinom_127)
    assert is_primitive(trinom_127)


def test_pipeline_stages_and_validation() -> None:
    with pytest.raises(ValueError, match="f > 0"):
        split_x_power(0)
    with pytest.raises(ValueError, match="f > 0"):
        square_free_factor(0)
    with pytest.raises(ValueError, match="f >= 1"):
        distinct_degree_factor(0b110)
    with pytest.raises(ValueError, match="square-free"):
        distinct_degree_factor(mul(0b111, 0b111))
    with pytest.raises(ValueError, match="degree must be >= 1"):
        equal_degree_factor(0b111, 0)
    with pytest.raises(ValueError, match="f >= 1"):
        equal_degree_factor(0b10, 1)
    with pytest.raises(ValueError, match="divisible by degree"):
        equal_degree_factor(0b111, 3)
    with pytest.raises(ValueError, match="square-free"):
        equal_degree_factor(mul(0b111, 0b111), 2)
    with pytest.raises(ValueError, match="f > 0"):
        factor_poly(0)

    assert split_x_power(0b11000) == (3, 0b11)
    assert square_free_factor(1) == []
    assert distinct_degree_factor(1) == []
    assert equal_degree_factor(1, 4) == []
    assert equal_degree_factor(0b11, 1) == [0b11]
    assert factor_poly(1) == []
    assert factor_poly(0b10) == [(0b10, 1)]

    # Equal multiplicity merging between x^2 and (x + 1)^2 in square_free_factor
    merged = mul(_poly_pow(X, 2), _poly_pow(0b11, 2))
    sff = square_free_factor(merged)
    assert sff == [(mul(X, 0b11), 2)]
    for sf_poly, _ in sff:
        assert gcd(sf_poly, deriv(sf_poly)) == 1


def test_exhaustive_small_factor_poly() -> None:
    for f in range(1, 512):
        factors = factor_poly(f)
        assert _reconstruct_poly(factors) == f
        keys = [(deg(g), g) for g, _ in factors]
        assert keys == sorted(keys)
        assert len({g for g, _ in factors}) == len(factors)
        for g, e in factors:
            assert e >= 1
            assert is_irreducible(g)


def test_randomized_500_plus_composites_and_equal_degree_splits() -> None:
    rng = random.Random(0x6F25C4ED)

    # Pre-build pools of distinct irreducibles across degrees including d = 8, 16, 32
    pools: dict[int, list[int]] = {}
    for d, count in ((1, 1), (2, 1), (3, 2), (4, 3), (5, 6), (8, 12), (16, 10), (32, 8)):
        seen: set[int] = set()
        while len(seen) < count:
            seen.add(_sample_irreducible(d, rng))
        pools[d] = sorted(seen)

    # Explicit multi-factor equal-degree splits for d = 8, 16, 32
    for d in (8, 16, 32):
        chosen = pools[d][:5]
        prod = 1
        for g in chosen:
            prod = mul(prod, g)
        edf = equal_degree_factor(prod, d, seed=42)
        assert edf == sorted(chosen)
        assert factor_poly(prod) == [(g, 1) for g in sorted(chosen)]

    # 520 randomized composite trials with nilpotent x^m, high multiplicities, and same-degree sets
    available_degrees = tuple(pools.keys())
    total_trials = 520
    for trial in range(total_trials):
        chosen_factors: dict[int, int] = {}
        if trial % 3 == 0:
            x_exp = rng.choice((1, 2, 3, 5, 7))
            chosen_factors[X] = x_exp

        # Force same-degree collisions (2 to 4 distinct irreducibles of the same degree)
        same_deg = rng.choice((5, 8, 16, 32))
        k_same = rng.randint(2, min(4, len(pools[same_deg])))
        for g in rng.sample(pools[same_deg], k_same):
            chosen_factors[g] = rng.choice((1, 1, 2, 3))

        # Mix additional random factors with high multiplicities (g^2, g^3, g^5)
        extra = rng.randint(1, 3)
        for _ in range(extra):
            d = rng.choice(available_degrees)
            g = rng.choice(pools[d])
            mult = rng.choice((1, 2, 3, 5))
            chosen_factors[g] = chosen_factors.get(g, 0) + mult

        expected = sorted(chosen_factors.items(), key=lambda item: (deg(item[0]), item[0]))
        composite = _reconstruct_poly(expected)
        actual = factor_poly(composite)
        assert actual == expected
        assert _reconstruct_poly(actual) == composite
        assert all(is_irreducible(g) and e >= 1 for g, e in actual)

    # Large 128-bit and 256-bit composites
    irred_64_a = _sample_irreducible(64, rng)
    irred_64_b = _sample_irreducible(64, rng)
    while irred_64_b == irred_64_a:
        irred_64_b = _sample_irreducible(64, rng)
    comp_128 = mul(irred_64_a, irred_64_b)
    assert deg(comp_128) == 128
    res_128 = factor_poly(comp_128)
    assert res_128 == sorted([(irred_64_a, 1), (irred_64_b, 1)], key=lambda t: (deg(t[0]), t[0]))

    irred_96 = _sample_irreducible(96, rng)
    comp_256 = mul(mul(_poly_pow(X, 4), _poly_pow(irred_64_a, 2)), mul(irred_96, pools[32][0]))
    assert deg(comp_256) == 4 + 128 + 96 + 32 == 260
    res_256 = factor_poly(comp_256)
    assert _reconstruct_poly(res_256) == comp_256
    assert all(is_irreducible(g) for g, _ in res_256)
    assert math.prod(e for _, e in res_256) == 4 * 2 * 1 * 1

"""Comprehensive unit and algebraic property tests for ``gf2_schedule_audit.dlog_crt``."""

from __future__ import annotations

import math
import random

import pytest

from gf2_schedule_audit.dlog_crt import (
    ComponentObstruction,
    DLogBudgetExceeded,
    WindowCollisionMetrics,
    crt_pair,
    crt_system,
    multiplicative_order_irreducible,
    multiplicative_order_prime_power,
    poly_power,
    poly_valuation,
    solve_prime_power_dlog,
    window_collision_metrics,
    windowed_bsgs_min_exponent,
)
from gf2_schedule_audit.gf2_poly import (
    GF2Modulus,
    X,
    deg,
    gcd,
    mod,
    mul,
    mulmod,
    parse_poly,
    powmod,
)
from gf2_schedule_audit.int_factor import prime_divisors


def _is_irreducible_rabin(g: int) -> bool:
    """Rabin irreducibility check for test polynomials over GF(2)."""
    d = deg(g)
    if d < 1:
        return False
    if g in (2, 3):
        return True
    if (g & 1) == 0:
        return False
    for p in prime_divisors(d):
        h = powmod(X, 1 << (d // p), g) ^ X
        if gcd(h, g) != 1:
            return False
    return (powmod(X, 1 << d, g) ^ X) == 0


def _brute_window_metrics(
    d0: int,
    period: int,
    blocks_a: int,
    blocks_b: int,
) -> WindowCollisionMetrics:
    """Exhaustive O(blocks_a * blocks_b) reference oracle for window_collision_metrics."""
    hits: list[tuple[int, int]] = [
        (i, j) for i in range(blocks_a) for j in range(blocks_b) if (i - j) % period == d0
    ]
    if not hits:
        return WindowCollisionMetrics(
            earliest_reuse=None,
            earliest_horizon=None,
            lexicographical_first=None,
            collision_count=0,
        )
    earliest = min(hits, key=lambda pair: (max(pair[0], pair[1]), pair[0], pair[1]))
    lex_first = min(hits)
    return WindowCollisionMetrics(
        earliest_reuse=earliest,
        earliest_horizon=max(earliest[0], earliest[1]),
        lexicographical_first=lex_first,
        collision_count=len(hits),
    )


# CRT tests


def test_crt_pair_and_system_edge_cases() -> None:
    assert crt_system([]) == (0, 1)
    assert crt_system([(7, 5)]) == (2, 5)
    assert crt_system([(-3, 5)]) == (2, 5)

    # Classic coprime system
    assert crt_system([(2, 3), (3, 5), (2, 7)]) == (23, 105)

    # Non-coprime compatible system: x == 2 (mod 6), x == 8 (mod 9), x == 14 (mod 15) -> 32 (mod 90)
    assert crt_pair(2, 6, 8, 9) == (8, 18)
    assert crt_system([(2, 6), (8, 9), (14, 15)]) == (44, 90)
    x, n = (44, 90)
    assert x % 6 == 2
    assert x % 9 == 8
    assert x % 15 == 14
    assert n == math.lcm(6, 9, 15)

    # Non-coprime incompatible system
    assert crt_pair(1, 6, 2, 9) is None
    assert crt_system([(2, 6), (3, 9), (14, 15)]) is None

    with pytest.raises(ValueError, match=">= 1"):
        crt_pair(0, 0, 1, 2)


def test_crt_system_randomized_against_bruteforce() -> None:
    rng = random.Random(20261223)
    for _ in range(250):
        k = rng.randint(1, 5)
        moduli = [rng.randint(1, 18) for _ in range(k)]
        lcm = math.lcm(*moduli)
        if rng.random() < 0.7:
            secret = rng.randint(-50, 200)
            congs = [(secret + rng.randint(-2, 2) * m, m) for m in moduli]
        else:
            congs = [(rng.randint(-10, 30), m) for m in moduli]

        got = crt_system(congs)
        brute = [x for x in range(lcm) if all((x - a) % m == 0 for a, m in congs)]
        if not brute:
            assert got is None
        else:
            assert len(brute) == 1
            assert got == (brute[0], lcm)


# Polynomial powers, valuations, and characteristic-2 multiplicative orders


def test_poly_power_and_valuation() -> None:
    g = parse_poly("x^3 + x + 1")
    assert _is_irreducible_rabin(g)
    assert poly_power(g, 0) == 1
    assert poly_power(g, 1) == g
    assert poly_power(g, 5) == mul(mul(mul(g, g), mul(g, g)), g)

    u = parse_poly("x^5 + x^2 + 1")
    assert mod(u, g) != 0
    g6 = poly_power(g, 6)
    for v in range(6):
        sample = mod(mul(poly_power(g, v), u), g6)
        got_v, got_u = poly_valuation(sample, g, 6)
        assert got_v == v
        assert mod(got_u, g) != 0
        assert mod(mul(poly_power(g, got_v), got_u), g6) == sample

    assert poly_valuation(0, g, 6) == (6, 0)
    assert poly_valuation(g6, g, 6) == (6, 0)
    assert poly_valuation(mul(g6, u), g, 6) == (6, 0)


def test_characteristic_2_general_multiplier_order_counterexample() -> None:
    # Degree-1 irreducibles including g = x (0b10) and g = x + 1 (0b11)
    assert multiplicative_order_irreducible(1, X) == 1
    assert multiplicative_order_prime_power(X ^ 1, X, 5) == 8
    g_lin = parse_poly("x + 1")
    assert multiplicative_order_irreducible(X, g_lin) == 1
    assert multiplicative_order_prime_power(X, g_lin, 1) == 1
    assert multiplicative_order_prime_power(X, g_lin, 2) == 2
    assert multiplicative_order_prime_power(X, g_lin, 3) == 4
    assert multiplicative_order_prime_power(X, g_lin, 5) == 8
    assert multiplicative_order_prime_power(X, g_lin, 128) == 128

    # Critical characteristic-2 Frobenius counterexample:
    # g = x^2 + x + 1, A = x^2 + 1 = (x + 1)^2 satisfies A' = 0 (so g | A').
    # ord_g(A) = 3 and A^3 == 1 (mod g^2), so ord_{g^2}(A) == 3 (NOT 6!),
    # whereas ord_{g^3}(A) == ord_{g^4}(A) == 6 (NOT 12!).
    g = parse_poly("x^2 + x + 1")
    a_frob = parse_poly("x^2 + 1")
    assert multiplicative_order_irreducible(a_frob, g) == 3
    assert multiplicative_order_prime_power(a_frob, g, 2) == 3
    assert multiplicative_order_prime_power(a_frob, g, 3) == 6
    assert multiplicative_order_prime_power(a_frob, g, 4) == 6
    assert multiplicative_order_prime_power(a_frob, g, 5) == 12

    # Standard shift multiplier A = x has A' = 1 (g does not divide A'):
    assert multiplicative_order_prime_power(X, g, 1) == 3
    assert multiplicative_order_prime_power(X, g, 2) == 6
    assert multiplicative_order_prime_power(X, g, 3) == 12
    assert multiplicative_order_prime_power(X, g, 4) == 12
    assert multiplicative_order_prime_power(X, g, 5) == 24

    # Cross-check against exact brute-force order modulo g^exp
    for base in (a_frob, X):
        for exp in range(1, 6):
            ge = poly_power(g, exp)
            expected = next(k for k in range(1, 40) if powmod(base, k, ge) == 1)
            assert multiplicative_order_prime_power(base, g, exp) == expected


# Discrete logarithm tiers: BSGS, Pollard-Rho (bsgs_limit=64), and budget limit


@pytest.mark.parametrize(
    ("poly_str", "prime_q"),
    [
        ("x^7 + x + 1", 127),
        ("x^13 + x^4 + x^3 + x + 1", 8191),
        ("x^32 + x^22 + x^2 + x + 1", 65537),
        ("x^17 + x^3 + 1", 131071),
        ("x^19 + x^5 + x^2 + x + 1", 524287),
    ],
)
def test_dlog_bsgs_and_pollard_rho_tiers(poly_str: str, prime_q: int) -> None:
    g = parse_poly(poly_str)
    assert _is_irreducible_rabin(g)
    full_order = (1 << deg(g)) - 1
    assert full_order % prime_q == 0

    # Subgroup generator of exact prime order prime_q (tests direct cyclic subgroup DLog!)
    gamma = powmod(X, full_order // prime_q, g)
    if gamma == 1:
        # Find a primitive element if X was non-primitive
        gamma = powmod(X ^ 1, full_order // prime_q, g)
    assert multiplicative_order_irreducible(gamma, g) == prime_q

    rng = random.Random(prime_q)
    src = parse_poly("x^4 + x + 1")
    for secret in (0, 1, prime_q - 1, prime_q // 2, rng.randrange(2, prime_q - 1)):
        dst = mulmod(powmod(gamma, secret, g), src, g)

        # Tier 1: default cached BSGS
        res_bsgs = solve_prime_power_dlog(gamma, src, dst, g, 1)
        assert res_bsgs == (secret % prime_q, prime_q)

        # Tier 2: O(1)-memory Pollard-Rho forced via bsgs_limit=64
        res_rho = solve_prime_power_dlog(gamma, src, dst, g, 1, bsgs_limit=64)
        assert res_rho == (secret % prime_q, prime_q)

    # Full-group Pohlig-Hellman across composite 2^32 - 1 = 3 * 5 * 17 * 257 * 65537 with Rho
    if deg(g) == 32:
        o_x = multiplicative_order_irreducible(X, g)
        secret_full = 0xCAFEBABE % o_x
        dst_full = mulmod(powmod(X, secret_full, g), src, g)
        assert solve_prime_power_dlog(X, src, dst_full, g, 1, bsgs_limit=64) == (secret_full, o_x)


def test_pohlig_hellman_prime_power_subgroup_order() -> None:
    # deg = 18 -> 2^18 - 1 = 262143 = 3^3 * 7 * 19 * 73 (exercises q^3 = 27 in Pohlig-Hellman!)
    g = parse_poly("x^18 + x^7 + 1")
    assert _is_irreducible_rabin(g)
    o1 = multiplicative_order_irreducible(X, g)
    assert o1 == (1 << 18) - 1
    assert o1 % 27 == 0

    src = parse_poly("x^11 + x^5 + x^2 + 1")
    for secret in (0, 1, 26, 27, 123456, o1 - 1):
        dst = mulmod(powmod(X, secret, g), src, g)
        assert solve_prime_power_dlog(X, src, dst, g, 1, bsgs_limit=50) == (secret, o1)


def test_dlog_default_tier_crossover_gf2_64() -> None:
    # 2^64 - 1 = 3 * 5 * 17 * 257 * 641 * 65537 * 6700417; 6700417 > (1 << 22) naturally triggers
    # O(1)-memory Pollard-Rho under the default bsgs_limit while smaller primes use cached BSGS.
    g64 = parse_poly("x^64 + x^4 + x^3 + x + 1")
    assert _is_irreducible_rabin(g64)
    o64 = multiplicative_order_irreducible(X, g64)
    assert o64 == (1 << 64) - 1

    src = parse_poly("x^53 + x^19 + x^5 + 1")
    secret = 0x1234_5678_9ABC_DEF1 % o64
    dst = mulmod(powmod(X, secret, g64), src, g64)
    assert solve_prime_power_dlog(X, src, dst, g64, 1) == (secret, o64)


def test_dlog_budget_exceeded() -> None:
    g = parse_poly("x^19 + x^5 + x^2 + x + 1")
    assert _is_irreducible_rabin(g)
    src = parse_poly("x^3 + 1")
    dst = mulmod(powmod(X, 12345, g), src, g)

    with pytest.raises(DLogBudgetExceeded) as exc_info:
        solve_prime_power_dlog(X, src, dst, g, 1, bsgs_limit=64, max_prime=100_000)

    assert exc_info.value.prime_factor == 524287
    assert exc_info.value.max_prime == 100_000

    # Trivial identity h == 1 (d == 0) requires zero DLog search and succeeds immediately
    assert solve_prime_power_dlog(X, src, src, g, 1, max_prime=100) == (0, 524287)


# Obstructions and high-multiplicity Hensel lifting (g^3, g^4, g^7)


def test_component_obstructions_all_three_kinds() -> None:
    # 1. VALUATION_MISMATCH
    g = parse_poly("x^3 + x + 1")
    src_v1 = mul(g, parse_poly("x + 1"))
    dst_v2 = mul(poly_power(g, 2), parse_poly("x^2 + 1"))
    obs_val = solve_prime_power_dlog(X, src_v1, dst_v2, g, 4)
    assert isinstance(obs_val, ComponentObstruction)
    assert obs_val.kind == "VALUATION_MISMATCH"
    assert (obs_val.factor_poly, obs_val.factor_exp, obs_val.val_a, obs_val.val_b) == (g, 4, 1, 2)

    # Both zero mod g^4 -> (0, 1)
    assert solve_prime_power_dlog(X, poly_power(g, 4), poly_power(g, 5), g, 4) == (0, 1)

    # 2. COSET_DISJOINT: AES polynomial x^8 + x^4 + x^3 + x + 1 has ord(X) = 51 < 255
    g_aes = parse_poly("x^8 + x^4 + x^3 + x + 1")
    assert _is_irreducible_rabin(g_aes)
    assert multiplicative_order_irreducible(X, g_aes) == 51
    obs_coset = solve_prime_power_dlog(X, 1, parse_poly("x + 1"), g_aes, 1)
    assert isinstance(obs_coset, ComponentObstruction)
    assert obs_coset.kind == "COSET_DISJOINT"
    assert obs_coset.order_mod_g == 51
    assert (obs_coset.val_a, obs_coset.val_b) == (0, 0)

    # 3. LIFT_OBSTRUCTION at level 2 and higher levels (g^3, g^4, g^7)
    g2 = parse_poly("x^2 + x + 1")
    # 1 + g2 == 1 (mod g2), so base_dlog = 0, while <X> mod g2^2 has {1, x^3} != 1 + g2
    obs_lift2 = solve_prime_power_dlog(X, 1, 1 ^ g2, g2, 2)
    assert isinstance(obs_lift2, ComponentObstruction)
    assert obs_lift2.kind == "LIFT_OBSTRUCTION"
    assert obs_lift2.order_mod_g == 3
    assert obs_lift2.base_dlog == 0
    assert obs_lift2.lift_level == 2
    assert obs_lift2.order_mod_level == 6

    # Succeeds at level 2 (1 + g2^2 == 1 mod g2^2), obstructs at higher level mod g2^3, g2^4, g2^7
    # Since X^6 = 1 + x*g2^2 + g2^3, 1 + g2^2 is unreachable in <X> mod g2^3.
    dst_lvl3_fail = 1 ^ poly_power(g2, 2)
    for high_exp in (3, 4, 7):
        obs_high = solve_prime_power_dlog(X, 1, dst_lvl3_fail, g2, high_exp)
        assert isinstance(obs_high, ComponentObstruction)
        assert obs_high.kind == "LIFT_OBSTRUCTION"
        assert obs_high.factor_exp == high_exp
        assert obs_high.lift_level is not None
        assert obs_high.lift_level >= 3
        assert obs_high.base_dlog == 0
        # Certify witness: no exponent in [0, order_mod_level) == base_dlog (mod o1) works.
        mod_lvl = poly_power(g2, obs_high.lift_level)
        assert obs_high.order_mod_level is not None
        assert obs_high.order_mod_g is not None
        for cand in range(obs_high.base_dlog, obs_high.order_mod_level, obs_high.order_mod_g):
            assert powmod(X, cand, mod_lvl) != mod(dst_lvl3_fail, mod_lvl)

    # LIFT_OBSTRUCTION with Frobenius-stabilized multiplier A = x^2 + 1 (nm_next == nm == 3 at m=2)
    a_frob = parse_poly("x^2 + 1")
    obs_frob = solve_prime_power_dlog(a_frob, 1, 1 ^ g2, g2, 2)
    assert isinstance(obs_frob, ComponentObstruction)
    assert obs_frob.kind == "LIFT_OBSTRUCTION"
    assert obs_frob.lift_level == 2
    assert obs_frob.order_mod_level == 3


@pytest.mark.parametrize("exp", [1, 2, 3, 4, 7])
def test_hensel_prime_power_dlog_high_multiplicity_positive(exp: int) -> None:
    g = parse_poly("x^3 + x + 1")
    a_frob = parse_poly("x^2 + x")  # test general base as well as X
    g2 = parse_poly("x^2 + x + 1")
    a_stabilized = parse_poly("x^2 + 1")

    # Case A: base = X, g = x^3 + x + 1, shared valuation v = min(2, exp - 1)
    v = min(2, exp - 1)
    ge = poly_power(g, exp)
    ring_ge = GF2Modulus.of(ge)
    src = mul(poly_power(g, v), parse_poly("x^4 + x^2 + 1"))
    true_period = multiplicative_order_prime_power(X, g, exp - v)
    for secret in (0, 1, true_period // 2, true_period - 1):
        dst = ring_ge.mul(ring_ge.pow(X, secret), ring_ge.reduce(src))
        solved = solve_prime_power_dlog(X, src, dst, g, exp)
        assert solved == (secret % true_period, true_period)

    # Case B: general base on x^3 + x + 1
    p_b = multiplicative_order_prime_power(a_frob, g, exp)
    src_b = parse_poly("x^2 + 1")
    secret_b = (5 * exp + 3) % p_b
    dst_b = ring_ge.mul(ring_ge.pow(a_frob, secret_b), src_b)
    assert solve_prime_power_dlog(a_frob, src_b, dst_b, g, exp) == (secret_b, p_b)

    # Case C: Frobenius-stabilized base A = x^2 + 1 modulo (x^2 + x + 1)^exp
    g2_e = poly_power(g2, exp)
    ring_g2e = GF2Modulus.of(g2_e)
    p_c = multiplicative_order_prime_power(a_stabilized, g2, exp)
    src_c = parse_poly("x + 1")
    for secret_c in range(p_c):
        dst_c = ring_g2e.mul(ring_g2e.pow(a_stabilized, secret_c), src_c)
        assert solve_prime_power_dlog(a_stabilized, src_c, dst_c, g2, exp) == (secret_c, p_c)


# 2D windowed collision congruence metrics & windowed BSGS tests


def test_window_collision_metrics_exhaustive_and_random_1200() -> None:
    # Deterministic edge-case grid including 0, 1, tie-breaks (d0 == P - d0), asymmetric windows
    edge_cases = [
        (0, 1, 0, 0),
        (0, 1, 0, 5),
        (0, 1, 5, 0),
        (0, 1, 1, 1),
        (0, 1, 4, 7),
        (3, 6, 5, 5),  # Tie-break: (3, 0) vs (0, 3) -> earliest_reuse must be (0, 3)
        (3, 6, 4, 3),  # Only (3, 0) in window
        (3, 6, 3, 4),  # Only (0, 3) in window
        (3, 6, 3, 3),  # Empty intersection
        (0, 8, 8, 8),
        (7, 8, 8, 8),
        (1, 8, 2, 50),
        (7, 8, 50, 2),
    ]
    for d0, p, wa, wb in edge_cases:
        assert window_collision_metrics(d0, p, wa, wb) == _brute_window_metrics(d0, p, wa, wb)
    assert window_collision_metrics(3, 6, 5, 5).earliest_reuse == (0, 3)

    # 1,200+ randomized tuples covering Wa < P, Wa == P, Wa > 5*P, d0 == 0, asymmetric windows
    rng = random.Random(0x5EED1234)
    for idx in range(1250):
        if idx < 300:
            p = rng.randint(1, 12)
            wa = rng.randint(0, 70)  # covers Wa > 5*P
            wb = rng.randint(0, 70)
        elif idx < 700:
            p = rng.randint(1, 35)
            wa = rng.choice([0, 1, p - 1, p, p + 1, rng.randint(0, 45)])
            wb = rng.choice([0, 1, p - 1, p, p + 1, rng.randint(0, 45)])
        else:
            p = rng.randint(1, 25)
            wa = rng.randint(0, 60)
            wb = rng.randint(0, 60)
        d0 = 0 if (idx % 9 == 0) else rng.randrange(p)
        got = window_collision_metrics(d0, p, wa, wb)
        expected = _brute_window_metrics(d0, p, wa, wb)
        assert got == expected, f"Mismatch at {(d0, p, wa, wb)}: {got} != {expected}"


def test_window_collision_metrics_64bit_closed_form() -> None:
    huge = 1 << 63
    # Period 1: every pair in [0, W_a) x [0, W_b) collides
    m1 = window_collision_metrics(0, 1, huge, huge - 7)
    assert m1.earliest_reuse == (0, 0)
    assert m1.earliest_horizon == 0
    assert m1.lexicographical_first == (0, 0)
    assert m1.collision_count == huge * (huge - 7)

    # Huge period > 2^62 with asymmetric huge windows
    big_p = (1 << 62) + 101
    d0 = 500
    m2 = window_collision_metrics(d0, big_p, huge, huge)
    assert m2.earliest_reuse == (500, 0)
    assert m2.earliest_horizon == 500
    assert m2.lexicographical_first == (0, big_p - d0)
    # Manually verify exact diagonals t in {0, 1} and s in {0, 1}:
    expected_count = (
        (huge - d0) + (huge - (d0 + big_p)) + (huge - (big_p - d0)) + (huge - (2 * big_p - d0))
    )
    assert m2.collision_count == expected_count


def test_windowed_bsgs_min_exponent() -> None:
    # Composite + repeated factor modulus: f = (x^3 + x + 1) * (x^2 + x + 1)^2
    g1 = parse_poly("x^3 + x + 1")
    g2 = parse_poly("x^2 + x + 1")
    f = mul(g1, poly_power(g2, 2))  # ord_f(X) = lcm(7, 6) = 42
    ring = GF2Modulus.of(f)

    # Empty intervals and modulus == 1
    assert windowed_bsgs_min_exponent(X, 1, 1, f, 10, 10) is None
    assert windowed_bsgs_min_exponent(X, 1, 1, f, 12, 5) is None
    assert windowed_bsgs_min_exponent(X, 5, 9, 1, 7, 20) == 7

    rng = random.Random(424242)
    # Test both invertible src and non-invertible src (divisible by g1 or g2, and src == 0)
    srcs = [
        1,
        parse_poly("x^5 + x + 1"),
        g1,  # non-invertible: orbit period is 6 instead of 42.
        g2,  # non-invertible: orbit period is 14.
        0,  # zero state
    ]
    for src in srcs:
        for _ in range(30):
            lo = rng.randint(-15, 50)
            hi = lo + rng.randint(1, 130)
            if rng.random() < 0.75:
                e_pick = rng.randint(lo, hi - 1)
                b_pow = ring.pow(X, e_pick) if e_pick >= 0 else ring.pow(ring.inv(X), -e_pick)
                dst = ring.mul(b_pow, ring.reduce(src))
            else:
                dst = rng.randrange(1 << deg(f))

            got = windowed_bsgs_min_exponent(X, src, dst, f, lo, hi)
            expected: int | None = None
            for e in range(lo, hi):
                bp = ring.pow(X, e) if e >= 0 else ring.pow(ring.inv(X), -e)
                if ring.mul(bp, ring.reduce(src)) == ring.reduce(dst):
                    expected = e
                    break
            assert got == expected

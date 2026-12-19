"""Unit tests for bit-packed GF(2)[x] polynomial arithmetic and LFSR transforms."""

from __future__ import annotations

import random

import pytest

from gf2_schedule_audit.gf2_poly import (
    GF2Modulus,
    X,
    deg,
    deriv,
    divmod_poly,
    exact_div,
    fibonacci_step,
    fibonacci_taps_to_poly,
    fibonacci_to_galois_state,
    format_poly,
    from_exponents,
    galois_step,
    galois_to_fibonacci_state,
    gcd,
    invmod,
    is_square,
    mod,
    mul,
    mulmod,
    parse_poly,
    powmod,
    reciprocal,
    sqr,
    sqrt_poly,
    to_exponents,
    xgcd,
)


def _naive_mul(a: int, b: int) -> int:
    res = 0
    while b:
        if b & 1:
            res ^= a
        a <<= 1
        b >>= 1
    return res


def _naive_mod(a: int, f: int) -> int:
    df = f.bit_length()
    while a.bit_length() >= df:
        a ^= f << (a.bit_length() - df)
    return a


def test_degree_and_parse_format_roundtrip() -> None:
    assert deg(0) == -1
    assert deg(1) == 0
    assert deg(X) == 1
    xts = from_exponents([128, 7, 2, 1, 0])
    assert deg(xts) == 128
    assert format_poly(xts) == "x^128 + x^7 + x^2 + x + 1"
    assert parse_poly(format_poly(xts)) == xts
    assert parse_poly("x**128 + x**7 + x**2 + x + 1") == xts
    assert parse_poly(hex(xts)) == xts
    assert parse_poly("0") == 0
    assert format_poly(0) == "0"
    assert to_exponents(xts) == (128, 7, 2, 1, 0)


def test_mul_across_tier_boundaries() -> None:
    rng = random.Random(20261223)
    # Exercise small (<=15 bits), medium (<=255 bits), and Karatsuba (>255 bits) tiers
    sizes = [1, 2, 7, 14, 15, 16, 32, 64, 128, 254, 255, 256, 300, 520]
    for la in sizes:
        for lb in (1, 15, 16, 128, 255, 256, la):
            a = rng.getrandbits(la)
            b = rng.getrandbits(lb)
            assert mul(a, b) == _naive_mul(a, b)
            assert mul(b, a) == mul(a, b)
        assert sqr(a) == _naive_mul(a, a)


def test_divmod_xgcd_and_invmod() -> None:
    rng = random.Random(1337)
    for _ in range(300):
        a = rng.getrandbits(rng.randint(1, 160))
        b = rng.getrandbits(rng.randint(1, 130)) | 1
        q, r = divmod_poly(a, b)
        assert deg(r) < deg(b)
        assert (mul(q, b) ^ r) == a
        assert mod(a, b) == r
        if q != 0:
            assert exact_div(mul(q, b), b) == q

        g, s, t = xgcd(a, b)
        assert g == gcd(a, b)
        assert (mul(s, a) ^ mul(t, b)) == g
        if g == 1 and deg(b) >= 1:
            inv = invmod(a, b)
            assert mulmod(a, inv, b) == 1


def test_deriv_square_sqrt_and_reciprocal() -> None:
    rng = random.Random(99)
    assert deriv(0) == 0
    assert deriv(1) == 0
    assert deriv(0b1111) == 0b101  # (x^3 + x^2 + x + 1)' = x^2 + 1
    for _ in range(250):
        p = rng.getrandbits(rng.randint(1, 140))
        p2 = sqr(p)
        assert is_square(p2)
        assert sqrt_poly(p2) == p
        # Product rule over GF(2): (a*b)' = a'*b + a*b'
        q = rng.getrandbits(rng.randint(1, 80))
        assert deriv(mul(p, q)) == (mul(deriv(p), q) ^ mul(p, deriv(q)))
        if p != 0:
            d = deg(p)
            assert reciprocal(reciprocal(p, d), d) == p


def test_gf2_modulus_pow_and_fixed_multiplier() -> None:
    rng = random.Random(77)
    xts = parse_poly("x^128 + x^7 + x^2 + x + 1")
    ring = GF2Modulus.of(xts)
    # xts is primitive of degree 128 => x^(2^128 - 1) == 1 mod f
    order_full = (1 << 128) - 1
    assert ring.pow(X, order_full) == 1
    for _ in range(100):
        a = rng.getrandbits(260)
        assert ring.reduce(a) == _naive_mod(a, xts)
        c = rng.getrandbits(128)
        lin = ring.fixed_multiplier(c)
        x_val = rng.getrandbits(128)
        assert lin(x_val) == _naive_mod(_naive_mul(c, x_val), xts)
        # Also test unreduced inputs val >= (1 << 200)
        huge_val = (1 << 200) | rng.getrandbits(340)
        assert huge_val >= (1 << 200)
        assert lin(huge_val) == _naive_mod(_naive_mul(c, huge_val), xts)
        e = rng.randint(0, 5000)
        assert powmod(c, e, xts) == ring.pow(c, e)


def test_gf2_modulus_immutability() -> None:
    f64 = parse_poly("x^64 + x^4 + x^3 + x + 1")
    ring = GF2Modulus(f64)
    with pytest.raises(AttributeError, match="immutable"):
        ring.f = 0b11  # type: ignore[misc]
    with pytest.raises(AttributeError, match="immutable"):
        ring.degree = 1  # type: ignore[misc]
    with pytest.raises(AttributeError, match="immutable"):
        del ring.f
    with pytest.raises(ValueError, match="GF2Modulus"):
        GF2Modulus(True)  # type: ignore[arg-type]


def test_fibonacci_galois_hankel_isomorphism_including_singular() -> None:
    """Verify H(fibonacci_step(v, f)) == galois_step(H(v), f) for arbitrary polynomials f."""
    rng = random.Random(2026)
    # Include primitive, reducible, repeated-factor, and singular f(0) == 0 feedbacks
    polys = [
        0b1011,  # x^3 + x + 1 (primitive)
        0b1010,  # x^3 + x (singular, f(0) = 0)
        0b10000,  # x^4 (pure shift nilpotent)
        0b10101,  # (x^2 + x + 1)^2
        fibonacci_taps_to_poly(8, 0b10001110),
        fibonacci_taps_to_poly(16, 0xB400),  # singular bit-0=0 tap mask.
        parse_poly("x^64 + x^4 + x^3 + x + 1"),
        parse_poly("x^128 + x^7 + x^2 + x"),  # 128-bit singular feedback (missing +1)
    ]
    for f in polys:
        w = deg(f)
        samples = range(1 << w) if w <= 5 else (rng.getrandbits(w) for _ in range(80))
        for v in samples:
            u = fibonacci_to_galois_state(v, f)
            assert galois_to_fibonacci_state(u, f) == v
            v_next = fibonacci_step(v, f)
            u_next = galois_step(u, f)
            assert fibonacci_to_galois_state(v_next, f) == u_next


def test_error_conditions() -> None:
    with pytest.raises(ZeroDivisionError):
        divmod_poly(5, 0)
    with pytest.raises(ValueError, match="not a square"):
        sqrt_poly(0b11)  # x + 1
    with pytest.raises(ValueError, match="not invertible"):
        invmod(0b11, 0b101)  # (x + 1) mod (x^2 + 1)
    with pytest.raises(ValueError, match="invalid"):
        parse_poly("x^3 + y + 1")

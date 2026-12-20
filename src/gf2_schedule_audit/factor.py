"""Polynomial irreducibility, primitivity, and canonical factorization over GF(2)[x].

Implements Characteristic-2 square-free decomposition, distinct-degree factorization,
Cantor-Zassenhaus trace equal-degree splitting, and Rabin irreducibility testing.
"""

from __future__ import annotations

import hashlib
import random
from functools import lru_cache

from gf2_schedule_audit.gf2_poly import (
    GF2Modulus,
    X,
    deg,
    deriv,
    exact_div,
    gcd,
    mod,
    mul,
    sqrt_poly,
)
from gf2_schedule_audit.int_factor import mersenne_order_factors, prime_divisors


def split_x_power(f: int) -> tuple[int, int]:
    """Factor ``f(x) > 0`` as ``(m, f_odd)`` with ``f(x) = x^m * f_odd(x)`` and ``f_odd(0) = 1``."""
    if f <= 0:
        raise ValueError("split_x_power requires a non-zero polynomial (f > 0)")
    m = (f & -f).bit_length() - 1
    return m, f >> m


def _sff_odd_map(f_odd: int) -> dict[int, int]:
    """Return ``{multiplicity: square_free_poly}`` for ``f_odd >= 1`` with ``f_odd(0) = 1``."""
    if f_odd == 1:
        return {}
    df = deriv(f_odd)
    if df == 0:
        return {2 * mult: poly for mult, poly in _sff_odd_map(sqrt_poly(f_odd)).items()}

    # Yun's characteristic-2 loop for odd-multiplicity factors followed by Frobenius sqrt
    # on the remaining pure-square cofactor.
    out: dict[int, int] = {}
    d = gcd(f_odd, df)
    w = exact_div(f_odd, d)
    mult = 1
    while w != 1:
        y = gcd(w, d)
        z = exact_div(w, y)
        if z != 1:
            out[mult] = z
        w = y
        d = exact_div(d, y)
        mult += 1

    if d != 1:
        for half_mult, poly in _sff_odd_map(sqrt_poly(d)).items():
            even_mult = 2 * half_mult
            out[even_mult] = mul(out[even_mult], poly) if even_mult in out else poly
    return out


def square_free_factor(f: int) -> list[tuple[int, int]]:
    """Return canonical ``[(square_free_poly, multiplicity), ...]`` sorted by multiplicity."""
    if f <= 0:
        raise ValueError("square_free_factor requires a non-zero polynomial (f > 0)")
    if f == 1:
        return []
    m, f_odd = split_x_power(f)
    parts = _sff_odd_map(f_odd)
    if m > 0:
        parts[m] = mul(parts[m], X) if m in parts else X
    return [(parts[mult], mult) for mult in sorted(parts)]


def distinct_degree_factor(f: int) -> list[tuple[int, int]]:
    """Factor square-free ``f >= 1`` with ``f(0) = 1`` by ascending irreducible degree."""
    if f < 1 or (f & 1) == 0:
        raise ValueError("distinct_degree_factor requires f >= 1 with f(0) = 1")
    if f == 1:
        return []
    if gcd(f, deriv(f)) != 1:
        raise ValueError("distinct_degree_factor requires a square-free polynomial")

    result: list[tuple[int, int]] = []
    rem = f
    h = mod(X, rem)
    d = 1
    while deg(rem) >= 2 * d:
        h = GF2Modulus.of(rem).sqr(h)
        g = gcd(h ^ X, rem)
        if g != 1:
            result.append((g, d))
            rem = exact_div(rem, g)
            if rem == 1:
                break
            h = mod(h, rem)
        d += 1

    if rem != 1:
        result.append((rem, deg(rem)))
    return result


def equal_degree_factor(f: int, degree: int, *, seed: int | None = None) -> list[int]:
    """Split a square-free odd product of degree-``degree`` irreducibles via trace splitting."""
    if degree < 1:
        raise ValueError("degree must be >= 1")
    if f < 1 or (f & 1) == 0:
        raise ValueError("equal_degree_factor requires f >= 1 with f(0) = 1")
    if f == 1:
        return []

    df = deg(f)
    if df % degree != 0:
        raise ValueError("deg(f) must be divisible by degree")
    if gcd(f, deriv(f)) != 1:
        raise ValueError("equal_degree_factor requires a square-free polynomial")
    if degree == 1:
        if f != 0b11:
            raise ValueError("x + 1 is the unique square-free odd polynomial of degree-1 factors")
        return [0b11]
    if df == degree:
        return [f]

    if seed is None:
        digest = hashlib.sha256(f"{f:x}:{degree}".encode("ascii")).digest()
        seed_val = int.from_bytes(digest[:8], "big")
    else:
        seed_val = seed
    rng = random.Random(seed_val)

    irreducibles: list[int] = []
    work: list[int] = [f]
    while work:
        cur = work.pop()
        d_cur = deg(cur)
        if d_cur == degree:
            irreducibles.append(cur)
            continue

        mod_ring = GF2Modulus(cur)
        split_divisor = 1
        for _ in range(512):
            a = rng.randrange(2, 1 << d_cur)
            g = gcd(a, cur)
            if 1 < g < cur:
                split_divisor = g
                break
            trace = a
            power = a
            for _ in range(degree - 1):
                power = mod_ring.sqr(power)
                trace ^= power
            g = gcd(trace, cur)
            if 1 < g < cur:
                split_divisor = g
                break

        if split_divisor == 1:
            raise ValueError(
                "failed to split polynomial; input may not be a product of degree-d irreducibles"
            )
        work.append(split_divisor)
        work.append(exact_div(cur, split_divisor))

    irreducibles.sort()
    return irreducibles


@lru_cache(maxsize=512)
def _factor_poly_cached(f: int) -> tuple[tuple[int, int], ...]:
    if f == 1:
        return ()
    m, f_odd = split_x_power(f)
    factors: list[tuple[int, int]] = []
    if m > 0:
        factors.append((X, m))
    if f_odd > 1:
        for sf_poly, mult in square_free_factor(f_odd):
            for dd_poly, irred_deg in distinct_degree_factor(sf_poly):
                for irred in equal_degree_factor(dd_poly, irred_deg):
                    factors.append((irred, mult))
    factors.sort(key=lambda item: (deg(item[0]), item[0]))
    return tuple(factors)


def factor_poly(f: int) -> list[tuple[int, int]]:
    """Return canonical irreducible factorization ``[(g, e), ...]`` sorted by ``(deg(g), g)``."""
    if f <= 0:
        raise ValueError("factor_poly requires a non-zero polynomial (f > 0)")
    return list(_factor_poly_cached(f))


@lru_cache(maxsize=1024)
def _is_irreducible_cached(f: int) -> bool:
    d = deg(f)
    if d < 1:
        return False
    if d == 1:
        return True
    if (f & 1) == 0:
        return False

    mod_ring = GF2Modulus.of(f)
    checkpoints = sorted({d // q for q in prime_divisors(d)})
    cur_exp = 0
    h = X
    for target in checkpoints:
        for _ in range(target - cur_exp):
            h = mod_ring.sqr(h)
        cur_exp = target
        if gcd(h ^ X, f) != 1:
            return False

    for _ in range(d - cur_exp):
        h = mod_ring.sqr(h)
    return h == X


def is_irreducible(f: int) -> bool:
    """Rabin's irreducibility test over GF(2)[x]."""
    if f < 0:
        raise ValueError("GF(2)[x] polynomial representative must be non-negative")
    return _is_irreducible_cached(f)


def is_primitive(f: int) -> bool:
    """Return True iff ``f`` is irreducible of degree ``d >= 1`` and ``ord_f(x) == 2^d - 1``."""
    d = deg(f)
    if d < 1 or (f & 1) == 0:
        return False
    if d == 1:
        return True
    if not is_irreducible(f):
        return False

    order = (1 << d) - 1
    mod_ring = GF2Modulus.of(f)
    return all(mod_ring.pow(X, order // p) != 1 for p in mersenne_order_factors(d))

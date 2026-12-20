"""Primality testing, Pollard-Brent factorization, Mersenne order factoring, and Pratt proofs.

``is_prime_int`` uses strong Miller-Rabin over the first 15 prime bases (2..47), which is
proven deterministic for all ``n < 3.317e24`` (> 2^81; Sorenson & Webster, 2017) and serves as
a fast probable-prime screen above 2^81. For unconditional arbitrary-width proof certificates,
``generate_pratt_certificates`` constructs recursive Lucas-Pratt primality proof trees that are
verified deterministically without probabilistic bases.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from functools import lru_cache

PrattStep = tuple[int, int, tuple[tuple[int, int], ...]]

_MR_BASES: tuple[int, ...] = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47)


def _sieve_small_primes(limit: int) -> tuple[int, ...]:
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for p in range(2, math.isqrt(limit) + 1):
        if sieve[p]:
            sieve[p * p : limit + 1 : p] = b"\x00" * (((limit - p * p) // p) + 1)
    return tuple(i for i, is_p in enumerate(sieve) if is_p)


_SMALL_PRIMES: tuple[int, ...] = _sieve_small_primes(997)
_ODD_SMALL_PRIMES: tuple[int, ...] = _SMALL_PRIMES[1:]
_TRIAL_SQUARE_CUTOFF: int = 1009 * 1009

# Dynamically verified Cunningham factors for 2^d - 1 whose smallest primitive prime factor
# exceeds fast Pollard-Brent range (all d <= 128 plus F_7 for d = 256).
_CUNNINGHAM_HINTS: dict[int, tuple[int, ...]] = {
    67: (193707721,),
    71: (228479, 48544121),
    79: (2687, 202029703),
    91: (911, 112901153),
    95: (420778751,),
    101: (7432339208719,),
    103: (2550183799,),
    109: (745988807,),
    119: (20231, 62983048367),
    125: (269089806001,),
    256: (59649589127497217,),
}


def is_prime_int(n: int) -> bool:
    """Strong Miller-Rabin check over bases 2..47 (deterministic for ``n < 3.317e24``)."""
    if n < 2:
        return False
    for p in _MR_BASES:
        if n == p:
            return True
        if n % p == 0:
            return False
    if n < 53 * 53:
        return True

    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in _MR_BASES:
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _pollard_brent(n: int) -> int:
    """Find a non-trivial divisor of odd composite ``n`` via batched Pollard-Brent rho."""
    if (n & 1) == 0:
        return 2
    m = 64
    c = 1
    while True:
        if c % n == 0 or (c + 2) % n == 0:
            c += 1
            continue
        y = 2 % n
        r = 1
        q = 1
        g = 1
        x = y
        ys = y
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                step = m if m < r - k else r - k
                for _ in range(step):
                    y = (y * y + c) % n
                    diff = x - y if x >= y else y - x
                    q = (q * diff) % n
                g = math.gcd(q, n)
                k += m
            r <<= 1
        if g == n:
            while True:
                ys = (ys * ys + c) % n
                diff = x - ys if x >= ys else ys - x
                g = math.gcd(diff, n)
                if g > 1:
                    break
        if 1 < g < n:
            return g
        c += 1


@lru_cache(maxsize=1024)
def _factor_int_cached(n: int) -> tuple[tuple[int, int], ...]:
    if n == 1:
        return ()

    counts: dict[int, int] = {}
    rem = n

    tz = (rem & -rem).bit_length() - 1
    if tz:
        counts[2] = tz
        rem >>= tz

    for p in _ODD_SMALL_PRIMES:
        if p * p > rem:
            break
        if rem % p == 0:
            e = 1
            rem //= p
            while rem % p == 0:
                rem //= p
                e += 1
            counts[p] = e

    if 1 < rem < _TRIAL_SQUARE_CUTOFF:
        counts[rem] = counts.get(rem, 0) + 1
        rem = 1

    stack: list[int] = [rem] if rem > 1 else []
    while stack:
        cur = stack.pop()
        if cur <= 1:
            continue
        if is_prime_int(cur):
            counts[cur] = counts.get(cur, 0) + 1
            continue
        root = math.isqrt(cur)
        if root * root == cur:
            stack.append(root)
            stack.append(root)
            continue
        divisor = _pollard_brent(cur)
        stack.append(divisor)
        stack.append(cur // divisor)

    return tuple(sorted(counts.items()))


def factor_int(n: int) -> dict[int, int]:
    """Return the prime factorization ``{prime: exponent}`` of ``n >= 1`` in ascending order."""
    if n < 1:
        raise ValueError("factor_int requires n >= 1")
    return dict(_factor_int_cached(n))


def _proper_divisors(d: int) -> list[int]:
    """Return sorted proper divisors ``1 < a < d`` of ``d``."""
    low: list[int] = []
    high: list[int] = []
    for a in range(2, math.isqrt(d) + 1):
        if d % a == 0:
            low.append(a)
            other = d // a
            if other != a:
                high.append(other)
    low.extend(reversed(high))
    return low


@lru_cache(maxsize=512)
def _mersenne_factors_cached(d: int) -> tuple[tuple[int, int], ...]:
    if d == 1:
        return ()

    if (d & 1) == 0:
        k = d >> 1
        counts: dict[int, int] = dict(_mersenne_factors_cached(k))
        rem = (1 << k) + 1
        for a in _proper_divisors(d):
            if k % a != 0:
                for p, _ in _mersenne_factors_cached(a):
                    while rem % p == 0:
                        rem //= p
                        counts[p] = counts.get(p, 0) + 1
    else:
        counts = {}
        rem = (1 << d) - 1
        for a in _proper_divisors(d):
            for p, _ in _mersenne_factors_cached(a):
                while rem % p == 0:
                    rem //= p
                    counts[p] = counts.get(p, 0) + 1

    for hint in _CUNNINGHAM_HINTS.get(d, ()):
        if rem % hint == 0 and is_prime_int(hint):
            while rem % hint == 0:
                rem //= hint
                counts[hint] = counts.get(hint, 0) + 1

    if rem > 1:
        for p, e in _factor_int_cached(rem):
            counts[p] = counts.get(p, 0) + e

    return tuple(sorted(counts.items()))


def mersenne_order_factors(d: int) -> dict[int, int]:
    """Return the sorted prime factorization ``{prime: exponent}`` of ``2^d - 1`` for ``d >= 1``."""
    if d < 1:
        raise ValueError("mersenne_order_factors requires d >= 1")
    return dict(_mersenne_factors_cached(d))


def prime_divisors(n: int) -> tuple[int, ...]:
    """Return the sorted distinct prime divisors of ``n >= 1``."""
    if n < 1:
        raise ValueError("prime_divisors requires n >= 1")
    return tuple(p for p, _ in _factor_int_cached(n))


def _factor_p_minus_1(p: int) -> tuple[tuple[int, int], ...]:
    """Factor ``p - 1`` for odd prime ``p >= 3`` (using Mersenne splitting if ``p = 2^k - 1``)."""
    if p > 3 and (p & (p + 1)) == 0:
        k = p.bit_length()
        counts = dict(_mersenne_factors_cached(k - 1))
        counts[2] = counts.get(2, 0) + 1
        return tuple(sorted(counts.items()))
    return _factor_int_cached(p - 1)


@lru_cache(maxsize=1024)
def _pratt_witness_for_prime(p: int) -> PrattStep:
    """Construct a single unconditional Lucas-Pratt primality witness ``(p, a, factors_of_p_1)``."""
    if p <= 2 or (p & 1) == 0:
        raise ValueError(f"Lucas-Pratt witness applies to odd primes > 2, got {p}")
    pm1 = p - 1
    q_exps = _factor_p_minus_1(p)
    for a in range(2, p):
        if pow(a, pm1, p) != 1:
            raise ValueError(f"integer {p} failed Fermat check at base {a} and is composite")
        if all(pow(a, pm1 // q, p) != 1 for q, _ in q_exps):
            return (p, a, q_exps)
    raise ValueError(f"no Lucas-Pratt primitive root witness exists for {p}")


def generate_pratt_certificates(primes: Iterable[int]) -> tuple[PrattStep, ...]:
    """Build a topologically ordered recursive Lucas-Pratt primality proof tree for ``primes``.

    Every odd prime ``p > 2`` in ``primes`` (and recursively every odd prime dividing ``p - 1``)
    appears after all odd primes dividing ``p - 1``, enabling single-pass unconditional
    primality verification from the base prime ``2`` alone.
    """
    visited: set[int] = {2}
    ordered: list[PrattStep] = []

    def _visit(p: int) -> None:
        if isinstance(p, bool) or not isinstance(p, int) or p < 2:
            raise ValueError(f"invalid prime candidate for Pratt certification: {p!r}")
        if p in visited:
            return
        step = _pratt_witness_for_prime(p)
        for q, _ in step[2]:
            if q not in visited:
                _visit(q)
        visited.add(p)
        ordered.append(step)

    for target in sorted(set(primes)):
        _visit(target)
    return tuple(ordered)

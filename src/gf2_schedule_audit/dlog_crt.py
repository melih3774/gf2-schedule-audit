"""Multiplicative orders, Pohlig-Hellman/BSGS/Pollard-Rho discrete logarithms,
characteristic-2 Hensel prime-power lifting, generalized non-coprime CRT,
and 2D windowed collision congruence metrics over GF(2)[x].
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from .gf2_poly import GF2Modulus, divmod_poly, gcd, mod, mul, sqr
from .int_factor import factor_int, mersenne_order_factors

_RHO_BRANCHES: int = 16
_MASK64: int = 0xFFFFFFFFFFFFFFFF


class DLogBudgetExceeded(RuntimeError):
    """Raised when a prime subgroup order exceeds the configured discrete-log budget."""

    prime_factor: int
    max_prime: int

    def __init__(self, prime_factor: int, max_prime: int) -> None:
        self.prime_factor = prime_factor
        self.max_prime = max_prime
        super().__init__(
            f"Prime subgroup order {prime_factor} exceeds max_prime budget {max_prime}"
        )


@dataclass(frozen=True, slots=True)
class ComponentObstruction:
    """Algebraic witness certifying insolubility of ``base^d * src == dst (mod g^exp)``."""

    kind: Literal["VALUATION_MISMATCH", "COSET_DISJOINT", "LIFT_OBSTRUCTION"]
    factor_poly: int
    factor_exp: int
    val_a: int
    val_b: int
    order_mod_g: int | None = None
    lift_level: int | None = None
    base_dlog: int | None = None
    order_mod_level: int | None = None


@dataclass(frozen=True, slots=True)
class WindowCollisionMetrics:
    """Exact collision metrics for ``i - j == d0 (mod period)`` on ``[0, W_a) x [0, W_b)``."""

    earliest_reuse: tuple[int, int] | None
    earliest_horizon: int | None
    lexicographical_first: tuple[int, int] | None
    collision_count: int


# Generalized non-coprime Chinese Remainder Theorem


def crt_pair(a1: int, n1: int, a2: int, n2: int) -> tuple[int, int] | None:
    """Solve ``x == a1 (mod n1)`` and ``x == a2 (mod n2)`` for ``n1, n2 >= 1``.

    Returns ``(x_mod_lcm, lcm)`` with ``0 <= x_mod_lcm < lcm``, or ``None`` if
    ``a1 !== a2 (mod gcd(n1, n2))``.
    """
    if n1 < 1 or n2 < 1:
        raise ValueError("CRT moduli must be >= 1")
    g = math.gcd(n1, n2)
    diff = a2 - a1
    if diff % g != 0:
        return None
    m1 = n1 // g
    m2 = n2 // g
    lcm = m1 * n2
    if m2 == 1:
        return a1 % lcm, lcm
    inv_m1 = pow(m1, -1, m2)
    step = ((diff // g) * inv_m1) % m2
    return (a1 + n1 * step) % lcm, lcm


def crt_system(congruences: Sequence[tuple[int, int]]) -> tuple[int, int] | None:
    """Solve a system of congruences ``x == a_i (mod n_i)``, returning ``(0, 1)`` if empty."""
    cur_a = 0
    cur_n = 1
    for a_i, n_i in congruences:
        merged = crt_pair(cur_a, cur_n, a_i, n_i)
        if merged is None:
            return None
        cur_a, cur_n = merged
    return cur_a, cur_n


# Polynomial powers, valuations, and exact multiplicative orders


def poly_power(g: int, exp: int) -> int:
    """Compute exact ``g(x)^exp`` in ``GF(2)[x]`` for ``exp >= 0``."""
    if g < 0:
        raise ValueError("GF(2)[x] polynomial representative must be non-negative")
    if exp < 0:
        raise ValueError("exponent must be non-negative")
    if exp == 0:
        return 1
    if g <= 1 or exp == 1:
        return g
    acc = 1
    cur = g
    e = exp
    while e:
        if e & 1:
            acc = cur if acc == 1 else mul(acc, cur)
        e >>= 1
        if e:
            cur = sqr(cur)
    return acc


def poly_valuation(poly: int, g: int, max_exp: int) -> tuple[int, int]:
    """Return ``(v, unit_part)`` of ``poly mod g^max_exp`` with ``0 <= v <= max_exp``.

    If ``poly == 0 (mod g^max_exp)``, returns ``(max_exp, 0)``. Otherwise returns
    ``(v, unit_part)`` with ``v < max_exp``, ``poly == g^v * unit_part (mod g^max_exp)``,
    and ``unit_part != 0 (mod g)``.
    """
    if g <= 1:
        raise ValueError("factor polynomial g must have degree >= 1")
    if max_exp < 0:
        raise ValueError("max_exp must be non-negative")
    if max_exp == 0:
        return 0, 0
    c = mod(poly, poly_power(g, max_exp))
    if c == 0:
        return max_exp, 0
    v = 0
    while v < max_exp:
        q, r = divmod_poly(c, g)
        if r != 0:
            break
        c = q
        v += 1
    return v, c


def multiplicative_order_irreducible(base: int, g: int) -> int:
    """Exact multiplicative order of ``base`` in ``(GF(2)[x]/(g))^*`` for irreducible ``g``."""
    if g <= 1:
        raise ValueError("irreducible polynomial g must have degree >= 1")
    ring = GF2Modulus.of(g)
    b = ring.reduce(base)
    if b == 0 or gcd(b, g) != 1:
        raise ValueError("base must be coprime to g")
    order = (1 << ring.degree) - 1
    if ring.pow(b, order) != 1:
        raise ValueError("modulus g is not irreducible over GF(2)")
    for q in sorted(mersenne_order_factors(ring.degree)):
        while order % q == 0 and ring.pow(b, order // q) == 1:
            order //= q
    return order


def multiplicative_order_prime_power(base: int, g: int, exp: int) -> int:
    """Exact multiplicative order of ``base`` in ``(GF(2)[x]/(g^exp))^*`` for irreducible ``g``.

    Accounts for characteristic-2 Frobenius stabilization where ``base^{ord_g(base)}`` may
    already equal ``1 (mod g^m)`` for ``m >= 2`` when ``g | base'``.
    """
    if exp < 1:
        raise ValueError("exponent exp must be >= 1")
    o1 = multiplicative_order_irreducible(base, g)
    if exp == 1:
        return o1
    mod_ge = poly_power(g, exp)
    ring_ge = GF2Modulus.of(mod_ge)
    cur = ring_ge.pow(base, o1)
    order = o1
    max_lifts = (exp - 1).bit_length()
    lifts = 0
    while cur != 1:
        if lifts >= max_lifts:
            raise ValueError("order failed to lift; modulus g may not be irreducible")
        cur = ring_ge.sqr(cur)
        order <<= 1
        lifts += 1
    return order


# Prime-order discrete logarithm: cached BSGS + O(1)-memory Pollard's Rho


@lru_cache(maxsize=128)
def _bsgs_baby_table(
    g: int, gamma: int, q: int
) -> tuple[int, dict[int, int], Callable[[int], int]]:
    """Precompute baby-step lookup table and compiled giant-step operator for ``<gamma> mod g``."""
    ring = GF2Modulus.of(g)
    m = math.isqrt(q - 1) + 1
    step_gamma = ring.fixed_multiplier(gamma)
    table: dict[int, int] = {}
    cur = 1
    for j in range(m):
        if cur not in table:
            table[cur] = j
        if j + 1 < m:
            cur = step_gamma(cur)
    giant_factor = ring.pow(ring.inv(gamma), m)
    step_giant = ring.fixed_multiplier(giant_factor)
    return m, table, step_giant


def _bsgs_prime_order(ring: GF2Modulus, gamma: int, h: int, q: int) -> int:
    """Solve ``gamma^z == h (mod g)`` for ``0 <= z < q`` via table-accelerated BSGS."""
    m, table, step_giant = _bsgs_baby_table(ring.f, gamma, q)
    j0 = table.get(h)
    if j0 is not None and j0 < q:
        return j0
    cur = h
    max_i = (q - 1) // m
    for i in range(1, max_i + 1):
        cur = step_giant(cur)
        j = table.get(cur)
        if j is not None:
            z = i * m + j
            if z < q and ring.pow(gamma, z) == h:
                return z
    raise RuntimeError("BSGS failed to locate discrete logarithm in cyclic subgroup")


def _fold64(val: int) -> int:
    """Deterministically fold an arbitrary-width non-negative integer into 64 bits."""
    acc = 0
    v = val
    while v:
        acc ^= v & _MASK64
        acc = ((acc ^ (acc >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        v >>= 64
    return acc


def _splitmix64(state: int) -> tuple[int, int]:
    """Advance a 64-bit SplitMix64 state and return ``(next_state, output)``."""
    state = (state + 0x9E3779B97F4A7C15) & _MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    z = (z ^ (z >> 31)) & _MASK64
    return state, z


def _rho_bucket(x: int) -> int:
    """Partition field element ``x`` into ``0 .. _RHO_BRANCHES - 1``."""
    folded = (x ^ (x >> 32) ^ (x >> 64) ^ (x >> 96)) & _MASK64
    return (((folded * 0x9E3779B97F4A7C15) & _MASK64) >> 60) & (_RHO_BRANCHES - 1)


def _pollard_rho_prime_order(ring: GF2Modulus, gamma: int, h: int, q: int) -> int:
    """Solve ``gamma^z == h (mod g)`` for prime ``q >= 3`` in O(1) memory via Teske r-adding Rho."""
    seed_base = (
        _fold64(ring.f)
        ^ (_fold64(gamma) * 0x9E3779B97F4A7C15)
        ^ (_fold64(h) * 0xBF58476D1CE4E5B9)
        ^ q
    ) & _MASK64
    use_compiled = q >= 4096
    max_steps = max(256, 32 * (math.isqrt(q) + 1))

    for attempt in range(64):
        state, _ = _splitmix64(seed_base ^ (attempt * 0x94D049BB133111EB))
        u_tab: list[int] = []
        v_tab: list[int] = []
        mults: list[int] = []
        for r in range(_RHO_BRANCHES):
            state, rnd1 = _splitmix64(state)
            state, rnd2 = _splitmix64(state)
            # Mix pure gamma steps and mixed gamma*h steps; all steps stay inside <gamma>.
            u_r = (rnd1 % (q - 1)) + 1
            v_r = 0 if (r & 3) == 0 else (rnd2 % (q - 1)) + 1
            m_r = ring.pow(gamma, u_r)
            if v_r:
                m_r = ring.mul(m_r, ring.pow(h, v_r))
            u_tab.append(u_r)
            v_tab.append(v_r)
            mults.append(m_r)

        step_fns: list[Callable[[int], int]] | None = (
            [ring.fixed_multiplier(m_r) for m_r in mults] if use_compiled else None
        )

        state, rnd_a = _splitmix64(state)
        state, rnd_b = _splitmix64(state)
        a_t = (rnd_a % (q - 1)) + 1
        b_t = (rnd_b % (q - 1)) + 1
        x_t = ring.mul(ring.pow(gamma, a_t), ring.pow(h, b_t))

        idx = _rho_bucket(x_t)
        x_h = step_fns[idx](x_t) if step_fns is not None else ring.mul(x_t, mults[idx])
        a_h = a_t + u_tab[idx]
        if a_h >= q:
            a_h -= q
        b_h = b_t + v_tab[idx]
        if b_h >= q:
            b_h -= q

        power = 1
        lam = 1
        steps = 1
        while x_t != x_h and steps < max_steps:
            if power == lam:
                x_t, a_t, b_t = x_h, a_h, b_h
                power <<= 1
                lam = 0
            idx = _rho_bucket(x_h)
            x_h = step_fns[idx](x_h) if step_fns is not None else ring.mul(x_h, mults[idx])
            a_h += u_tab[idx]
            if a_h >= q:
                a_h -= q
            b_h += v_tab[idx]
            if b_h >= q:
                b_h -= q
            lam += 1
            steps += 1

        if x_t == x_h:
            db = (b_t - b_h) % q
            if db != 0:
                da = (a_h - a_t) % q
                z = (da * pow(db, -1, q)) % q
                if ring.pow(gamma, z) == h:
                    return z

    raise RuntimeError(f"Pollard-Rho discrete logarithm failed to converge for prime q={q}")


def _prime_order_dlog(
    ring: GF2Modulus,
    gamma: int,
    h: int,
    q: int,
    *,
    bsgs_limit: int,
    max_prime: int,
) -> int:
    """Solve ``gamma^z == h (mod g)`` where ``gamma`` has prime order ``q``."""
    if h == 1:
        return 0
    if q > max_prime:
        raise DLogBudgetExceeded(q, max_prime)
    if q == 2:
        if h == gamma:
            return 1
        raise RuntimeError("Invalid order-2 discrete logarithm target")
    if q <= bsgs_limit:
        return _bsgs_prime_order(ring, gamma, h, q)
    return _pollard_rho_prime_order(ring, gamma, h, q)


def _tree_pow_projections(ring: GF2Modulus, base: int, prime_powers: Sequence[int]) -> list[int]:
    """Compute ``[base^(prod(prime_powers) / m) mod g for m in prime_powers]`` via product tree."""
    n = len(prime_powers)
    if n == 0:
        return []
    if n == 1:
        return [base]
    out = [1] * n

    def _rec(cur: int, lo: int, hi: int) -> None:
        if hi - lo == 1:
            out[lo] = cur
            return
        mid = (lo + hi) >> 1
        right_prod = math.prod(prime_powers[mid:hi])
        left_prod = math.prod(prime_powers[lo:mid])
        _rec(ring.pow(cur, right_prod), lo, mid)
        _rec(ring.pow(cur, left_prod), mid, hi)

    _rec(base, 0, n)
    return out


@lru_cache(maxsize=256)
def _ph_subgroup_plan(
    g: int, alpha: int, order: int
) -> tuple[tuple[int, ...], tuple[tuple[int, int, int, int, int], ...]]:
    """Precompute Pohlig-Hellman subgroup generators and inverses for ``(g, alpha, order)``."""
    ring = GF2Modulus.of(g)
    items = sorted(factor_int(order).items())
    prime_powers = tuple(q**exp_q for q, exp_q in items)
    alpha_projs = _tree_pow_projections(ring, alpha, prime_powers)
    entries: list[tuple[int, int, int, int, int]] = []
    for (q, exp_q), q_pow_total, alpha_q in zip(items, prime_powers, alpha_projs, strict=True):
        gamma = alpha_q if exp_q == 1 else ring.pow(alpha_q, q ** (exp_q - 1))
        alpha_q_inv = ring.inv(alpha_q) if exp_q > 1 else 1
        entries.append((q, exp_q, q_pow_total, gamma, alpha_q_inv))
    return prime_powers, tuple(entries)


def _pohlig_hellman_cyclic(
    ring: GF2Modulus,
    alpha: int,
    w: int,
    order: int,
    *,
    bsgs_limit: int,
    max_prime: int,
) -> int:
    """Solve ``alpha^d == w (mod g)`` for ``0 <= d < order`` given ``w in <alpha>``."""
    if order == 1 or w == 1:
        return 0
    prime_powers, entries = _ph_subgroup_plan(ring.f, alpha, order)
    w_projs = _tree_pow_projections(ring, w, prime_powers)
    congruences: list[tuple[int, int]] = []
    for (q, exp_q, q_pow_total, gamma, alpha_q_inv), w_q in zip(entries, w_projs, strict=True):
        x_q = 0
        q_step = 1
        cur_w = w_q
        for j in range(exp_q):
            proj_exp = q ** (exp_q - 1 - j)
            h_j = cur_w if proj_exp == 1 else ring.pow(cur_w, proj_exp)
            z_j = _prime_order_dlog(
                ring,
                gamma,
                h_j,
                q,
                bsgs_limit=bsgs_limit,
                max_prime=max_prime,
            )
            if z_j != 0:
                delta = z_j * q_step
                x_q += delta
                if j + 1 < exp_q:
                    cur_w = ring.mul(cur_w, ring.pow(alpha_q_inv, delta))
            q_step *= q
        congruences.append((x_q, q_pow_total))

    solved = crt_system(congruences)
    if solved is None:
        raise RuntimeError("Internal CRT inconsistency in Pohlig-Hellman")
    d, mod_n = solved
    if mod_n != order or ring.pow(alpha, d) != w:
        raise RuntimeError("Pohlig-Hellman verification failed")
    return d


# Prime-power DLog with characteristic-2 Hensel doubling lift


def solve_prime_power_dlog(
    base: int,
    src: int,
    dst: int,
    g: int,
    exp: int,
    *,
    bsgs_limit: int = 1 << 25,
    max_prime: int = 1 << 38,
) -> tuple[int, int] | ComponentObstruction:
    """Solve ``base^d * src == dst (mod g^exp)`` for irreducible ``g`` and ``gcd(base, g) == 1``.

    Returns ``(d_mod_period, period)`` characterizing all solutions ``d >= 0``, or a
    proof-carrying :class:`ComponentObstruction` witness if no solution exists.
    """
    if g <= 1:
        raise ValueError("irreducible polynomial g must have degree >= 1")
    if exp < 1:
        raise ValueError("factor exponent exp must be >= 1")
    if gcd(mod(base, g), g) != 1:
        raise ValueError("base must be coprime to g")

    va, qa = poly_valuation(src, g, exp)
    vb, qb = poly_valuation(dst, g, exp)
    if va != vb:
        return ComponentObstruction(
            kind="VALUATION_MISMATCH",
            factor_poly=g,
            factor_exp=exp,
            val_a=va,
            val_b=vb,
        )
    if va == exp:
        return 0, 1

    k = exp - va
    ring_g = GF2Modulus.of(g)
    alpha = ring_g.reduce(base)
    o1 = multiplicative_order_irreducible(alpha, g)
    w1 = ring_g.mul(ring_g.reduce(qb), ring_g.inv(ring_g.reduce(qa)))
    if ring_g.pow(w1, o1) != 1:
        return ComponentObstruction(
            kind="COSET_DISJOINT",
            factor_poly=g,
            factor_exp=exp,
            val_a=va,
            val_b=vb,
            order_mod_g=o1,
        )

    d1 = _pohlig_hellman_cyclic(
        ring_g,
        alpha,
        w1,
        o1,
        bsgs_limit=bsgs_limit,
        max_prime=max_prime,
    )

    m = 1
    dm = d1
    nm = o1
    while m < k:
        m_next = min(2 * m, k)
        mod_m = poly_power(g, m_next)
        ring_m = GF2Modulus.of(mod_m)
        nm_next = nm if ring_m.pow(base, nm) == 1 else 2 * nm
        qa_m = ring_m.reduce(qa)
        qb_m = ring_m.reduce(qb)
        candidates = (dm,) if nm_next == nm else (dm, dm + nm)

        matched: int | None = None
        for cand in candidates:
            if ring_m.mul(ring_m.pow(base, cand), qa_m) == qb_m:
                matched = cand
                break

        if matched is None:
            return ComponentObstruction(
                kind="LIFT_OBSTRUCTION",
                factor_poly=g,
                factor_exp=exp,
                val_a=va,
                val_b=vb,
                order_mod_g=o1,
                lift_level=m_next,
                base_dlog=d1,
                order_mod_level=nm_next,
            )

        dm = matched % nm_next
        nm = nm_next
        m = m_next

    return dm % nm, nm


# O(1) closed-form 2D windowed congruence metrics & small-window BSGS


def _sum_diagonal_lengths(offset: int, period: int, limit_main: int, cap: int) -> int:
    """Compute ``sum_{t >= 0} max(0, min(limit_main - (offset + t * period), cap))`` in O(1)."""
    rem = limit_main - offset
    if rem <= 0 or cap <= 0:
        return 0
    t_max = (rem - 1) // period
    if rem <= cap:
        count = t_max + 1
        return count * (2 * rem - t_max * period) // 2
    t_cap = (rem - cap) // period
    n_cap = t_cap + 1
    n_rem = t_max - t_cap
    total = n_cap * cap
    if n_rem > 0:
        first = rem - (t_cap + 1) * period
        last = rem - t_max * period
        total += n_rem * (first + last) // 2
    return total


def window_collision_metrics(
    d0: int,
    period: int,
    blocks_a: int,
    blocks_b: int,
) -> WindowCollisionMetrics:
    """Exact collision metrics for ``(i, j) in [0, blocks_a) x [0, blocks_b)``
    satisfying ``i - j == d0 (mod period)`` in O(1) integer arithmetic.
    """
    if period < 1:
        raise ValueError("period must be >= 1")
    if d0 < 0 or d0 >= period:
        raise ValueError("d0 must satisfy 0 <= d0 < period")
    if blocks_a < 0 or blocks_b < 0:
        raise ValueError("block counts must be non-negative")
    if blocks_a == 0 or blocks_b == 0:
        return WindowCollisionMetrics(
            earliest_reuse=None,
            earliest_horizon=None,
            lexicographical_first=None,
            collision_count=0,
        )

    candidates: list[tuple[int, int]] = []
    if d0 < blocks_a:
        candidates.append((d0, 0))
    neg_offset = period - d0
    if d0 > 0 and neg_offset < blocks_b:
        candidates.append((0, neg_offset))

    if not candidates:
        return WindowCollisionMetrics(
            earliest_reuse=None,
            earliest_horizon=None,
            lexicographical_first=None,
            collision_count=0,
        )

    earliest = min(candidates, key=lambda pair: (max(pair[0], pair[1]), pair[0], pair[1]))
    horizon = max(earliest[0], earliest[1])

    j0 = (-d0) % period
    lex_first: tuple[int, int] | None
    if j0 < blocks_b:
        lex_first = (0, j0)
    elif period - j0 < blocks_a:
        lex_first = (period - j0, 0)
    else:
        lex_first = None

    count = _sum_diagonal_lengths(d0, period, blocks_a, blocks_b) + _sum_diagonal_lengths(
        neg_offset, period, blocks_b, blocks_a
    )
    return WindowCollisionMetrics(
        earliest_reuse=earliest,
        earliest_horizon=horizon,
        lexicographical_first=lex_first,
        collision_count=count,
    )


def windowed_bsgs_min_exponent(
    base: int,
    src: int,
    dst: int,
    modulus: int,
    lo: int,
    hi: int,
) -> int | None:
    """Return the minimum ``e in [lo, hi)`` with ``base^e * src == dst (mod modulus)``,
    or ``None`` if no solution exists in ``[lo, hi)``, for invertible ``base``.
    """
    if modulus <= 0:
        raise ValueError("modulus polynomial must be non-zero")
    if hi <= lo:
        return None
    if modulus == 1:
        return lo
    ring = GF2Modulus.of(modulus)
    b = ring.reduce(base)
    if b == 0 or gcd(b, modulus) != 1:
        raise ValueError("base must be invertible modulo modulus")

    width = hi - lo
    s = ring.reduce(src)
    t = ring.reduce(dst)
    b_inv = ring.inv(b)
    b_lo = ring.pow(b, lo) if lo >= 0 else ring.pow(b_inv, -lo)
    s_lo = ring.mul(s, b_lo)

    m = math.isqrt(width - 1) + 1
    step_b = ring.fixed_multiplier(b)
    baby: dict[int, int] = {}
    cur = s_lo
    baby_steps = min(m, width)
    for j in range(baby_steps):
        if cur not in baby:
            baby[cur] = j
        if j + 1 < baby_steps:
            cur = step_b(cur)

    j_direct = baby.get(t)
    if j_direct is not None:
        return lo + j_direct

    max_i = (width - 1) // m
    if max_i == 0:
        return None

    giant_factor = ring.pow(b_inv, m)
    step_giant = ring.fixed_multiplier(giant_factor)
    cur_rhs = t
    for i in range(1, max_i + 1):
        cur_rhs = step_giant(cur_rhs)
        j_hit = baby.get(cur_rhs)
        if j_hit is not None:
            k = i * m + j_hit
            if k < width:
                return lo + k
    return None

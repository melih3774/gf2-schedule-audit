"""Independent zero-shared-code black-box register stepping oracle and adversarial test suite.

This test module intentionally imports ZERO arithmetic, polynomial, stepping, Hankel-transform,
factorization, multiplicative-order, CRT, or discrete-logarithm helpers from
``gf2_schedule_audit``. Every algebraic claim and proof certificate emitted by
``audit_polynomial`` and ``audit_schedule`` is checked against literal register bit-stepping
simulations and adversarial certificate mutation attacks.
"""

from __future__ import annotations

import dataclasses
import math
import random
import time
from typing import Literal

import pytest

import gf2_schedule_audit as _pkg
from gf2_schedule_audit import (
    CERT_VERSION,
    AuditReport,
    PairAudit,
    PairCertificate,
    ScheduleSpec,
    StreamCertificate,
    StreamSpec,
    audit_polynomial,
    audit_schedule,
    verify_certificate,
)

ScheduleMode = Literal["galois", "fibonacci"]

_ALLOWED_IMPORTED_SYMBOLS: frozenset[str] = frozenset(
    {
        "CERT_VERSION",
        "AuditCertificate",
        "AuditReport",
        "PairAudit",
        "PairCertificate",
        "PolynomialAudit",
        "ScheduleSpec",
        "StreamAudit",
        "StreamCertificate",
        "StreamSpec",
        "WeakSubspaceInfo",
        "audit_polynomial",
        "audit_schedule",
        "verify_certificate",
    }
)


# 1. Zero-Shared-Code Literal Bit-Stepping & Schoolbook GF(2)[x] Oracle


def _bb_deg(poly: int) -> int:
    return poly.bit_length() - 1


def _bb_galois_step(state: int, feedback: int, width: int) -> int:
    """Literal shift-and-conditional-XOR Galois LFSR step."""
    mask = (1 << width) - 1
    shifted = (state << 1) & mask
    if (state >> (width - 1)) & 1:
        return shifted ^ (feedback & mask)
    return shifted


def _bb_fibonacci_step(state: int, feedback: int, width: int) -> int:
    """Literal right-shift-and-tap-parity Fibonacci LFSR step."""
    taps = feedback & ((1 << width) - 1)
    parity = (state & taps).bit_count() & 1
    return (state >> 1) | (parity << (width - 1))


def _bb_poly_mul(a: int, b: int) -> int:
    """Schoolbook bit-loop carry-less product in GF(2)[x]."""
    acc = 0
    lhs = a
    rhs = b
    while rhs:
        if rhs & 1:
            acc ^= lhs
        lhs <<= 1
        rhs >>= 1
    return acc


def _bb_poly_divmod(a: int, b: int) -> tuple[int, int]:
    """Schoolbook bit-loop division (q, r) in GF(2)[x]."""
    if b <= 0:
        raise ZeroDivisionError("zero divisor in _bb_poly_divmod")
    db = b.bit_length()
    q = 0
    rem = a
    while rem.bit_length() >= db:
        shift = rem.bit_length() - db
        q |= 1 << shift
        rem ^= b << shift
    return q, rem


def _bb_poly_mod(a: int, f: int) -> int:
    db = f.bit_length()
    rem = a
    while rem.bit_length() >= db:
        rem ^= f << (rem.bit_length() - db)
    return rem


def _bb_poly_step(state: int, step_poly: int, feedback: int) -> int:
    """Literal schoolbook polynomial multiplication step (A * s) mod f."""
    return _bb_poly_mod(_bb_poly_mul(step_poly, state), feedback)


def _bb_poly_pow(g: int, exp: int) -> int:
    acc = 1
    cur = g
    e = exp
    while e > 0:
        if e & 1:
            acc = _bb_poly_mul(acc, cur)
        e >>= 1
        if e > 0:
            cur = _bb_poly_mul(cur, cur)
    return acc


def _bb_poly_powmod(base: int, exp: int, mod_poly: int) -> int:
    if mod_poly == 1:
        return 0
    acc = 1
    cur = _bb_poly_mod(base, mod_poly)
    e = exp
    while e > 0:
        if e & 1:
            acc = _bb_poly_mod(_bb_poly_mul(acc, cur), mod_poly)
        e >>= 1
        if e > 0:
            cur = _bb_poly_mod(_bb_poly_mul(cur, cur), mod_poly)
    return acc


def _bb_poly_gcd(a: int, b: int) -> int:
    x, y = a, b
    while y:
        x, y = y, _bb_poly_mod(x, y)
    return x


def _bb_poly_invmod(a: int, mod_poly: int) -> int:
    r0, r1 = _bb_poly_mod(a, mod_poly), mod_poly
    s0, s1 = 1, 0
    while r1:
        q, r2 = _bb_poly_divmod(r0, r1)
        r0, r1 = r1, r2
        s0, s1 = s1, s0 ^ _bb_poly_mul(q, s1)
    if r0 != 1:
        raise ValueError("not invertible in GF(2)[x]")
    return _bb_poly_mod(s0, mod_poly)


def _bb_poly_crt(residues: list[tuple[int, int]]) -> int:
    """Combine pairwise-coprime GF(2)[x] congruences x == r_i (mod m_i)."""
    m_all = 1
    for _, m_i in residues:
        m_all = _bb_poly_mul(m_all, m_i)
    acc = 0
    for r_i, m_i in residues:
        if m_i == 1:
            continue
        q_i, _ = _bb_poly_divmod(m_all, m_i)
        inv_i = _bb_poly_invmod(q_i, m_i)
        term = _bb_poly_mul(_bb_poly_mod(r_i, m_i), _bb_poly_mul(q_i, inv_i))
        acc ^= term
    return _bb_poly_mod(acc, m_all)


def _bb_hankel_fib_to_galois(seed: int, f: int) -> int:
    """Direct bit-by-bit Hankel product u_i = sum_j [x^{i+j+1}](f) * v_j (mod 2)."""
    w = _bb_deg(f)
    mask = (1 << w) - 1
    out = 0
    for i in range(w):
        row = (f >> (i + 1)) & mask
        if (row & seed).bit_count() & 1:
            out |= 1 << i
    return out


@dataclasses.dataclass(frozen=True, slots=True)
class _BBStreamSim:
    name: str
    seed: int
    max_blocks: int
    preperiod: int
    cycle_period: int
    collapses_to_zero: bool
    first_self_reuse: tuple[int, int] | None
    has_window_reuse: bool
    cycle_states: tuple[int, ...]
    cycle_pos: dict[int, int]
    emitted: tuple[int, ...]


def _bb_step_once(state: int, f: int, w: int, step_a: int, mode: ScheduleMode) -> int:
    if mode == "fibonacci":
        return _bb_fibonacci_step(state, f, w)
    if step_a == 2:
        return _bb_galois_step(state, f, w)
    return _bb_poly_step(state, step_a, f)


def _bb_simulate_stream(
    s_spec: StreamSpec,
    f: int,
    w: int,
    step_a: int,
    mode: ScheduleMode,
) -> _BBStreamSim:
    """Simulate a stream step-by-step from block 0 with zero algebraic shortcuts."""
    mask = (1 << w) - 1
    f_low = f & mask
    msb_shift = w - 1

    seen: dict[int, int] = {}
    traj: list[int] = []
    cur = s_spec.seed
    if mode == "fibonacci":
        while cur not in seen:
            seen[cur] = len(traj)
            traj.append(cur)
            parity = (cur & f_low).bit_count() & 1
            cur = (cur >> 1) | (parity << msb_shift)
    elif step_a == 2:
        while cur not in seen:
            seen[cur] = len(traj)
            traj.append(cur)
            cur = (((cur << 1) & mask) ^ f_low) if ((cur >> msb_shift) & 1) else ((cur << 1) & mask)
    else:
        while cur not in seen:
            seen[cur] = len(traj)
            traj.append(cur)
            cur = _bb_poly_mod(_bb_poly_mul(step_a, cur), f)

    mu = seen[cur]
    period = len(traj) - mu
    cycle_states = tuple(traj[mu:])
    cycle_pos = {st: idx for idx, st in enumerate(cycle_states)}
    collapses = (s_spec.seed != 0) and (cycle_states == (0,))

    # Literally step from block 0 for max_blocks blocks and scan for first duplicate state.
    emitted_list: list[int] = []
    window_seen: dict[int, int] = {}
    first_reuse: tuple[int, int] | None = None
    cur_w = s_spec.seed
    n_blk = s_spec.max_blocks
    if mode == "fibonacci":
        for blk in range(n_blk):
            emitted_list.append(cur_w)
            if first_reuse is None:
                prev_blk = window_seen.get(cur_w)
                if prev_blk is not None:
                    first_reuse = (prev_blk, blk)
                else:
                    window_seen[cur_w] = blk
            if blk + 1 < n_blk:
                parity = (cur_w & f_low).bit_count() & 1
                cur_w = (cur_w >> 1) | (parity << msb_shift)
    elif step_a == 2:
        for blk in range(n_blk):
            emitted_list.append(cur_w)
            if first_reuse is None:
                prev_blk = window_seen.get(cur_w)
                if prev_blk is not None:
                    first_reuse = (prev_blk, blk)
                else:
                    window_seen[cur_w] = blk
            if blk + 1 < n_blk:
                cur_w = (
                    (((cur_w << 1) & mask) ^ f_low)
                    if ((cur_w >> msb_shift) & 1)
                    else ((cur_w << 1) & mask)
                )
    else:
        for blk in range(n_blk):
            emitted_list.append(cur_w)
            if first_reuse is None:
                prev_blk = window_seen.get(cur_w)
                if prev_blk is not None:
                    first_reuse = (prev_blk, blk)
                else:
                    window_seen[cur_w] = blk
            if blk + 1 < n_blk:
                cur_w = _bb_poly_mod(_bb_poly_mul(step_a, cur_w), f)

    return _BBStreamSim(
        name=s_spec.name,
        seed=s_spec.seed,
        max_blocks=s_spec.max_blocks,
        preperiod=mu,
        cycle_period=period,
        collapses_to_zero=collapses,
        first_self_reuse=first_reuse,
        has_window_reuse=first_reuse is not None,
        cycle_states=cycle_states,
        cycle_pos=cycle_pos,
        emitted=tuple(emitted_list),
    )


@dataclasses.dataclass(frozen=True, slots=True)
class _BBPairExpected:
    stream_a: str
    stream_b: str
    status: str
    same_steady_orbit: bool
    steady_phase_offset: int | None
    shared_steady_period: int | None
    earliest_reuse: tuple[int, int] | None
    earliest_reuse_horizon: int | None
    lexicographical_first: tuple[int, int] | None
    window_collision_count: int


def _bb_simulate_pair(sim_a: _BBStreamSim, sim_b: _BBStreamSim) -> _BBPairExpected:
    """Compute exact pairwise orbit and window collision metrics from stepped trajectories."""
    entry_b = sim_b.cycle_states[0]
    same_orbit = entry_b in sim_a.cycle_pos
    if same_orbit:
        assert sim_a.cycle_period == sim_b.cycle_period
        assert set(sim_a.cycle_states) == set(sim_b.cycle_states)
        d0: int | None = sim_a.cycle_pos[entry_b]
        p_shared: int | None = sim_a.cycle_period
    else:
        assert set(sim_a.cycle_states).isdisjoint(sim_b.cycle_states)
        d0 = None
        p_shared = None

    first_a: dict[int, int] = {}
    count_a: dict[int, int] = {}
    for i, st in enumerate(sim_a.emitted):
        if st not in first_a:
            first_a[st] = i
            count_a[st] = 1
        else:
            count_a[st] += 1

    first_b: dict[int, int] = {}
    count_b: dict[int, int] = {}
    for j, st in enumerate(sim_b.emitted):
        if st not in first_b:
            first_b[st] = j
            count_b[st] = 1
        else:
            count_b[st] += 1

    total_collisions = 0
    min_rep_pairs: list[tuple[int, int]] = []
    for st in first_a.keys() & first_b.keys():
        total_collisions += count_a[st] * count_b[st]
        min_rep_pairs.append((first_a[st], first_b[st]))

    if total_collisions == 0:
        earliest = None
        horizon = None
        lex_first = None
        status = "WINDOW_FREE" if same_orbit else "DISJOINT"
    else:
        earliest = min(min_rep_pairs, key=lambda p: (max(p[0], p[1]), p[0], p[1]))
        horizon = max(earliest[0], earliest[1])
        lex_first = min(min_rep_pairs)
        status = "COLLISION"

    # Cross-check with literal quadratic loop on small windows.
    if len(sim_a.emitted) * len(sim_b.emitted) <= 1600:
        raw_hits = [
            (i, j)
            for i, va in enumerate(sim_a.emitted)
            for j, vb in enumerate(sim_b.emitted)
            if va == vb
        ]
        assert len(raw_hits) == total_collisions
        if raw_hits:
            assert earliest == min(raw_hits, key=lambda p: (max(p[0], p[1]), p[0], p[1]))
            assert lex_first == min(raw_hits)
        else:
            assert earliest is None
            assert lex_first is None

    return _BBPairExpected(
        stream_a=sim_a.name,
        stream_b=sim_b.name,
        status=status,
        same_steady_orbit=same_orbit,
        steady_phase_offset=d0,
        shared_steady_period=p_shared,
        earliest_reuse=earliest,
        earliest_reuse_horizon=horizon,
        lexicographical_first=lex_first,
        window_collision_count=total_collisions,
    )


_FULL_GRAPH_CACHE: dict[
    tuple[int, int, ScheduleMode],
    tuple[bool, int, bool, int, int, int],
] = {}


def _bb_full_state_graph_summary(
    f: int,
    step_a: int,
    mode: ScheduleMode,
) -> tuple[bool, int, bool, int, int, int]:
    """Exhaustively step all 2^w states for small width w <= 9 (cached per domain)."""
    key = (f, step_a, mode)
    cached = _FULL_GRAPH_CACHE.get(key)
    if cached is not None:
        return cached

    w = _bb_deg(f)
    n_states = 1 << w
    nxt = [_bb_step_once(s, f, w, step_a, mode) for s in range(n_states)]
    is_nonsingular = len(set(nxt)) == n_states

    zero_basin = 0
    max_pre = 0
    max_per = 1
    nontrivial_periods: list[int] = []

    for s in range(n_states):
        seen: dict[int, int] = {}
        cur = s
        step_idx = 0
        while cur not in seen:
            seen[cur] = step_idx
            step_idx += 1
            cur = nxt[cur]
        mu = seen[cur]
        per = step_idx - mu
        if mu > max_pre:
            max_pre = mu
        if per > max_per:
            max_per = per
        if cur == 0:
            zero_basin += 1
        else:
            nontrivial_periods.append(per)

    assert zero_basin >= 1
    assert (zero_basin & (zero_basin - 1)) == 0
    nilp_deg = zero_basin.bit_length() - 1
    has_zero_attr = zero_basin > 1
    min_nontrivial = min(nontrivial_periods) if nontrivial_periods else 1
    res = (is_nonsingular, nilp_deg, has_zero_attr, max_pre, max_per, min_nontrivial)
    _FULL_GRAPH_CACHE[key] = res
    return res


def _assert_schedule_matches_blackbox(spec: ScheduleSpec) -> tuple[AuditReport, int]:
    """Run audit_schedule + verify_certificate and assert 100% black-box oracle agreement.

    Returns ``(report, verdict_count)`` where ``verdict_count`` counts verified polynomial,
    stream, and pairwise verdicts.
    """
    f = spec.feedback if isinstance(spec.feedback, int) else int(spec.feedback, 0)
    step_a = spec.step_poly if isinstance(spec.step_poly, int) else int(spec.step_poly, 0)
    w = _bb_deg(f)

    report = audit_schedule(spec)
    assert report.certificate is not None
    cert_errors = verify_certificate(spec, report, report.certificate)
    assert cert_errors == [], f"Certificate failed on spec={spec}: {cert_errors}"

    # Verify weak_subspaces sample states directly by literal stepping.
    for ws in report.polynomial.weak_subspaces:
        assert 0 < ws.sample_state < (1 << w)
        ws_sim = _bb_simulate_stream(
            StreamSpec("_ws", ws.sample_state, 0),
            f,
            w,
            step_a,
            spec.mode,
        )
        assert ws_sim.preperiod == 0
        assert ws_sim.cycle_period == ws.orbit_period < report.polynomial.max_cycle_period

    # Exhaustive 2^w state-space graph check whenever w <= 7.
    if w <= 7:
        (
            exp_nonsing,
            exp_nilp_deg,
            exp_zero_attr,
            exp_max_pre,
            exp_max_per,
            exp_min_per,
        ) = _bb_full_state_graph_summary(f, step_a, spec.mode)
        pa = report.polynomial
        assert pa.is_nonsingular == exp_nonsing
        assert pa.nilpotent_degree == exp_nilp_deg
        assert pa.has_zero_attractor == exp_zero_attr
        assert pa.max_preperiod == exp_max_pre
        assert pa.max_cycle_period == exp_max_per
        assert pa.min_nontrivial_cycle_period == exp_min_per

    # Simulate all streams via literal register stepping.
    sims = [_bb_simulate_stream(s_spec, f, w, step_a, spec.mode) for s_spec in spec.streams]
    assert len(report.streams) == len(sims)
    for rep_s, sim_s in zip(report.streams, sims, strict=True):
        assert rep_s.name == sim_s.name
        assert rep_s.seed == sim_s.seed
        assert rep_s.max_blocks == sim_s.max_blocks
        assert rep_s.preperiod == sim_s.preperiod
        assert rep_s.cycle_period == sim_s.cycle_period
        assert rep_s.collapses_to_zero == sim_s.collapses_to_zero
        assert rep_s.first_self_reuse == sim_s.first_self_reuse
        assert rep_s.has_window_reuse == sim_s.has_window_reuse

    # Simulate all stream pairs and assert field-by-field exact agreement.
    expected_pairs: list[_BBPairExpected] = []
    for ia in range(len(sims)):
        for ib in range(ia + 1, len(sims)):
            expected_pairs.append(_bb_simulate_pair(sims[ia], sims[ib]))

    assert len(report.pairs) == len(expected_pairs)
    for rep_p, exp_p in zip(report.pairs, expected_pairs, strict=True):
        assert rep_p.stream_a == exp_p.stream_a
        assert rep_p.stream_b == exp_p.stream_b
        assert rep_p.status == exp_p.status
        assert rep_p.same_steady_orbit == exp_p.same_steady_orbit
        assert rep_p.steady_phase_offset == exp_p.steady_phase_offset
        assert rep_p.shared_steady_period == exp_p.shared_steady_period
        assert rep_p.earliest_reuse == exp_p.earliest_reuse
        assert rep_p.earliest_reuse_horizon == exp_p.earliest_reuse_horizon
        assert rep_p.lexicographical_first == exp_p.lexicographical_first
        assert rep_p.window_collision_count == exp_p.window_collision_count
        if exp_p.same_steady_orbit:
            assert rep_p.obstruction is None
        else:
            assert rep_p.obstruction in {
                "VALUATION_MISMATCH",
                "COSET_DISJOINT",
                "LIFT_OBSTRUCTION",
                "CRT_INCONSISTENT",
            }

    verdicts = 1 + len(report.streams) + len(report.pairs)
    return report, verdicts


# 2. Zero-Shared-Code Small/Medium Irreducible & Adversarial Catalog (w=1..14)


def _build_irreducible_catalog() -> tuple[
    dict[int, list[int]],
    dict[int, list[int]],
    dict[int, list[int]],
    dict[int, int],
]:
    """Build irreducible/primitive/non-primitive catalogs for deg 1..14 via schoolbook division."""
    irreds_by_deg: dict[int, list[int]] = {d: [] for d in range(1, 15)}
    all_small_irreds: list[int] = []

    # Exhaustively sieve all monic polynomials of degrees 1..7.
    for d in range(1, 8):
        lo = 1 << d
        hi = 1 << (d + 1)
        for cand in range(lo, hi):
            if d > 1 and (cand & 1) == 0:
                continue
            is_irr = True
            for g in all_small_irreds:
                if 2 * _bb_deg(g) > d:
                    break
                if _bb_poly_mod(cand, g) == 0:
                    is_irr = False
                    break
            if is_irr:
                irreds_by_deg[d].append(cand)
                all_small_irreds.append(cand)

    # Sample irreducibles of degrees 8..14 (both sparse low-weight and dense/non-primitive).
    for d in range(8, 15):
        lo = (1 << d) | 1
        hi = 1 << (d + 1)
        # Scan low end and high end (all-ones cyclotomic-like polynomials often live near hi).
        candidates = list(range(lo, min(hi, lo + 260), 2)) + list(range(max(lo, hi - 160), hi, 2))
        seen_c: set[int] = set()
        for cand in candidates:
            if cand in seen_c:
                continue
            seen_c.add(cand)
            is_irr = True
            for g in all_small_irreds:
                if 2 * _bb_deg(g) > d:
                    break
                if _bb_poly_mod(cand, g) == 0:
                    is_irr = False
                    break
            if is_irr:
                irreds_by_deg[d].append(cand)
                if len(irreds_by_deg[d]) >= 14:
                    break

    prim_by_deg: dict[int, list[int]] = {d: [] for d in range(1, 15)}
    nonprim_by_deg: dict[int, list[int]] = {d: [] for d in range(1, 15)}
    orders: dict[int, int] = {}

    for d in range(1, 15):
        full_ord = (1 << d) - 1
        for g in irreds_by_deg[d]:
            if g == 2:
                orders[g] = 0
                continue
            # Measure exact order of x mod g by literal Galois stepping from 1.
            cur = _bb_galois_step(1, g, d)
            steps = 1
            while cur != 1:
                cur = _bb_galois_step(cur, g, d)
                steps += 1
            orders[g] = steps
            if steps == full_ord:
                prim_by_deg[d].append(g)
            else:
                nonprim_by_deg[d].append(g)

    return irreds_by_deg, prim_by_deg, nonprim_by_deg, orders


_IRREDS_BY_DEG, _PRIM_BY_DEG, _NONPRIM_BY_DEG, _X_ORDERS = _build_irreducible_catalog()


def _generate_adversarial_schedule(
    rng: random.Random,
    family: int,
    *,
    min_streams: int,
    max_streams: int,
    max_width: int = 14,
) -> ScheduleSpec:
    """Deterministically sample a targeted adversarial ScheduleSpec across 10 families."""
    n_streams = rng.randint(min_streams, max_streams)
    mode: ScheduleMode = "galois"
    step_a = 2

    if family == 0:
        # Repeated irreducible factor g^e (e in {2, 3, 4}) * optional cofactor h.
        exp = rng.choice((2, 2, 3, 3, 4))
        max_d = max(1, min(4, max_width // exp))
        d_g = rng.randint(1, max_d)
        g = rng.choice(_PRIM_BY_DEG[d_g] or _IRREDS_BY_DEG[d_g])
        ge = _bb_poly_pow(g, exp)
        rem_w = max_width - exp * d_g
        if rem_w >= 2 and rng.random() < 0.55:
            d_h = rng.randint(1, min(4, rem_w))
            choices_h = [x for x in _IRREDS_BY_DEG[d_h] if x != g and x != 2]
            h = rng.choice(choices_h) if choices_h else 1
        else:
            h = 1
        f = _bb_poly_mul(ge, h)
        mode = rng.choice(("galois", "galois", "fibonacci"))

        w = _bb_deg(f)
        base_seed = rng.randrange(1, 1 << w)
        if _bb_poly_mod(base_seed, g) == 0:
            base_seed ^= 1
        d_shift = rng.randint(0, 25)
        shifted = _bb_poly_mod(_bb_poly_mul(_bb_poly_powmod(2, d_shift, f), base_seed), f)
        # Perturb by g or g^2 to trigger LIFT_OBSTRUCTION alongside VALUATION_MISMATCH.
        lift_break_lvl = rng.randint(1, exp - 1)
        perturbed = shifted ^ _bb_poly_mod(_bb_poly_pow(g, lift_break_lvl), f)
        subspace_seed = _bb_poly_mod(_bb_poly_mul(g, rng.randrange(1, 1 << max(1, w - d_g))), f)

        raw_seeds = [base_seed, shifted, perturbed, subspace_seed, 0]
        while len(raw_seeds) < n_streams:
            raw_seeds.append(rng.randrange(0, 1 << w))

    elif family == 1:
        # Singular f(0) == 0: x^m * f_odd with asymmetric pre-periods mu_a != mu_b.
        m = rng.randint(1, min(4, max_width - 1))
        rem = max_width - m
        d1 = rng.randint(1, min(6, rem))
        g1 = rng.choice([x for x in _IRREDS_BY_DEG[d1] if x != 2])
        f_odd = g1
        if rem - d1 >= 2 and rng.random() < 0.5:
            d2 = rng.randint(1, min(4, rem - d1))
            g2_pool = [x for x in _IRREDS_BY_DEG[d2] if x != 2]
            f_odd = _bb_poly_mul(f_odd, rng.choice(g2_pool))
        x_m = 1 << m
        f = _bb_poly_mul(x_m, f_odd)
        mode = rng.choice(("galois", "fibonacci"))

        w = _bb_deg(f)
        # Construct seeds sharing or differing on f_odd while having distinct x-valuations.
        u_steady = rng.randrange(1, 1 << _bb_deg(f_odd))
        s0 = _bb_poly_crt([(1, x_m), (u_steady, f_odd)])  # val_x = 0 -> mu = m
        v_mid = rng.randint(0, m)
        nilp_res = 0 if v_mid == m else (1 << v_mid)
        d_shift = rng.randint(0, 18)
        u_shifted = _bb_poly_mod(_bb_poly_mul(_bb_poly_powmod(2, d_shift, f_odd), u_steady), f_odd)
        s1 = _bb_poly_crt([(nilp_res, x_m), (u_shifted, f_odd)])
        # Pure zero-attractor seed: non-zero mod x^m, zero mod f_odd.
        s_collapse = _bb_poly_crt([(1, x_m), (0, f_odd)])
        # Transient collision partner: s_trans_b = x * s0 mod f.
        s_trans = _bb_poly_step(s0, 2, f)
        raw_seeds = [s0, s1, s_collapse, s_trans, rng.randrange(0, 1 << w)]

    elif family == 2:
        # Shared-order non-coprime CRT trap (equal-degree or nested-degree irreducibles).
        pair_kind = rng.randint(0, 3)
        if pair_kind == 0:
            d = rng.choice([d for d in (3, 4, 5) if 2 * d <= max_width])
            g1, g2 = rng.sample(_PRIM_BY_DEG[d], 2)
            e1, e2 = 1, 1
        elif pair_kind == 1:
            g1 = _PRIM_BY_DEG[2][0]  # order 3
            g2 = rng.choice(_PRIM_BY_DEG[4])  # order 15, gcd(3, 15) = 3
            e1, e2 = 1, 1
        elif pair_kind == 2 and max_width >= 9:
            g1 = rng.choice(_PRIM_BY_DEG[3])  # order 7
            g2 = rng.choice(_PRIM_BY_DEG[6])  # order 63, gcd(7, 63) = 7
            e1, e2 = 1, 1
        else:
            g1 = _PRIM_BY_DEG[2][0]  # g1^2 has order 6
            g2 = rng.choice(_PRIM_BY_DEG[3])  # g2^2 has order 14, gcd(6, 14) = 2
            e1, e2 = 2, 2

        m1 = _bb_poly_pow(g1, e1)
        m2 = _bb_poly_pow(g2, e2)
        f = _bb_poly_mul(m1, m2)
        mode = rng.choice(("galois", "fibonacci"))
        w = _bb_deg(f)

        sa = _bb_poly_crt([(1, m1), (1, m2)])
        d1_exp = rng.randint(0, 30)
        # Incompatible d2_exp = d1_exp + 1 forces CRT conflict whenever gcd(n1, n2) > 1.
        d2_conflict = d1_exp + 1
        sb_conflict = _bb_poly_crt(
            [
                (_bb_poly_powmod(2, d1_exp, m1), m1),
                (_bb_poly_powmod(2, d2_conflict, m2), m2),
            ]
        )
        sb_compat = _bb_poly_crt(
            [
                (_bb_poly_powmod(2, d1_exp, m1), m1),
                (_bb_poly_powmod(2, d1_exp, m2), m2),
            ]
        )
        raw_seeds = [sa, sb_conflict, sb_compat, rng.randrange(0, 1 << w), 1]

    elif family == 3:
        # Non-primitive irreducible cosets (COSET_DISJOINT and same-coset STEADY_ORBIT).
        avail_degs = [d for d in range(4, max_width + 1) if _NONPRIM_BY_DEG[d]]
        d = rng.choice(avail_degs) if avail_degs else 4
        g = rng.choice(_NONPRIM_BY_DEG[d])
        exp = 2 if (2 * d <= max_width and rng.random() < 0.35) else 1
        f = _bb_poly_pow(g, exp)
        mode = rng.choice(("galois", "fibonacci"))
        w = _bb_deg(f)
        sa = 1
        sb_same = _bb_poly_powmod(2, rng.randint(1, 20), f)
        # Scan a few small integers to grab a seed in a disjoint coset.
        raw_seeds = [sa, sb_same]
        for cand in range(3, min(1 << w, 40)):
            raw_seeds.append(cand)
            if len(raw_seeds) >= n_streams + 2:
                break

    elif family == 4:
        # Frobenius stabilization g | A' on g^2, g^3, g^4 (both square A and non-square A!).
        d_g = rng.choice([1, 2, 3])
        g = rng.choice([x for x in _IRREDS_BY_DEG[d_g] if x != 2])
        max_e = min(4, max_width // d_g)
        exp = rng.randint(2, max(2, max_e))
        f = _bb_poly_pow(g, exp)
        w = _bb_deg(f)
        g_sq = _bb_poly_mul(g, g)
        if rng.random() < 0.5:
            # Non-square A(x) = x * g(x)^2 + E(x)^2 -> A'(x) = g(x)^2, so g | A' and A' != 0.
            even_part = rng.choice((1, 4, 5, 16, 17, 20, 21))
            step_a = _bb_poly_mul(2, g_sq) ^ even_part
            if _bb_poly_mod(step_a, g) == 0:
                step_a ^= 1
        else:
            # Pure square step multiplier A(x) = B(x)^2 -> A'(x) == 0.
            b_poly = rng.randrange(2, 16)
            if _bb_poly_mod(b_poly, g) == 0:
                b_poly ^= 1
            step_a = _bb_poly_mul(b_poly, b_poly)

        sa = rng.randrange(1, 1 << w)
        if _bb_poly_mod(sa, g) == 0:
            sa ^= 1
        d_shift = rng.randint(0, 15)
        sb_hit = _bb_poly_mod(_bb_poly_mul(_bb_poly_powmod(step_a, d_shift, f), sa), f)
        sb_lift_fail = sb_hit ^ _bb_poly_mod(g, f)
        sb_lift_fail2 = sb_hit ^ (_bb_poly_mod(g_sq, f) if exp >= 3 else _bb_poly_mod(g, f))
        raw_seeds = [sa, sb_hit, sb_lift_fail, sb_lift_fail2, _bb_poly_mod(g, f)]

    elif family == 5:
        # General polynomial multiplier A(x) with non-x nilpotent factor g | A (e.g. (x+1) | A).
        g_nilp = rng.choice((3, 7))  # (x + 1) or (x^2 + x + 1)
        d_n = _bb_deg(g_nilp)
        e_n = rng.randint(1, min(3, max(1, (max_width - 2) // d_n)))
        rem = max_width - e_n * d_n
        d_u = rng.randint(1, max(1, min(5, rem)))
        u_choices = [x for x in _IRREDS_BY_DEG[d_u] if x != g_nilp]
        if not u_choices:
            u_choices = [x for x in _IRREDS_BY_DEG[1] if x != g_nilp]
        g_unit = rng.choice(u_choices)
        f = _bb_poly_mul(_bb_poly_pow(g_nilp, e_n), g_unit)
        # Choose step_a divisible by g_nilp^v_a (v_a in {1, 2}) and coprime to g_unit.
        v_a = rng.choice((1, 2))
        mult_extra = 2 if g_unit != 2 else 3
        step_a = _bb_poly_mul(_bb_poly_pow(g_nilp, v_a), mult_extra)
        if _bb_poly_mod(step_a, g_unit) == 0:
            step_a = _bb_poly_pow(g_nilp, v_a)
        w = _bb_deg(f)
        raw_seeds = [rng.randrange(0, 1 << w) for _ in range(n_streams + 2)]
        raw_seeds[0] = _bb_poly_mod(g_unit, f)  # pure zero-attractor state.

    elif family == 6:
        # High-degree step_poly (deg(A) >= deg(f)) or pure-nilpotent A == 0 (mod f).
        w_target = rng.randint(2, min(9, max_width))
        f = (1 << w_target) | rng.randrange(0, 1 << w_target)
        w = _bb_deg(f)
        if rng.random() < 0.25:
            step_a = _bb_poly_mul(f, rng.randint(1, 5))
        else:
            step_a = (1 << (w + rng.randint(0, 4))) | rng.randrange(0, 1 << w)
        raw_seeds = [rng.randrange(0, 1 << w) for _ in range(n_streams + 2)]

    else:
        # Unrestricted random feedback bitmask of width 2..max_width in Galois or Fibonacci mode.
        w_target = rng.randint(2, max_width)
        f = (1 << w_target) | rng.randrange(0, 1 << w_target)
        mode = rng.choice(("galois", "fibonacci"))
        if mode == "galois" and rng.random() < 0.35:
            step_a = rng.randrange(1, 1 << min(10, w_target + 2))
        w = _bb_deg(f)
        raw_seeds = [rng.randrange(0, 1 << w) for _ in range(n_streams + 2)]

    w = _bb_deg(f)
    mask = (1 << w) - 1
    chosen_seeds = [s & mask for s in raw_seeds[:n_streams]]
    if mode == "fibonacci" and family in {0, 1, 2, 3}:
        # Sometimes keep raw seeds, sometimes map via inverse/forward variety; all valid in [0,2^w).
        pass

    # Plant boundary-heavy max_blocks values (including 0, 1, transient, and multi-period spans).
    # Probe only stream 0 for exact (mu, per) so s0 hits exact mu + per +/- 1 boundaries while
    # avoiding 2x duplicate stepping on the remaining streams.
    probe0 = _bb_simulate_stream(StreamSpec("_p", chosen_seeds[0], 0), f, w, step_a, mode)
    mu0 = probe0.preperiod
    per0 = probe0.cycle_period
    boundary_choices = (
        0,
        1,
        max(0, mu0 - 1),
        mu0,
        mu0 + 1,
        max(0, mu0 + per0 - 1),
        mu0 + per0,
        mu0 + per0 + 1,
        min(400, mu0 + 2 * per0 + rng.randint(0, 5)),
        rng.randint(0, min(200, mu0 + per0 + 15)),
    )
    streams: list[StreamSpec] = []
    for idx, sd in enumerate(chosen_seeds):
        max_blk = min(rng.choice(boundary_choices), 1200)
        streams.append(StreamSpec(f"s{idx}", sd, max_blk))

    return ScheduleSpec.create(f, streams, step_poly=step_a, mode=mode)


# 3. Unit & Sanity Checks on Zero-Shared-Code Isolation & Stepper Equivalence


def test_zero_shared_arithmetic_imports() -> None:
    """Ensure this test module imports ZERO arithmetic/DLog/factorization helpers."""
    leaked: list[str] = []
    for name, val in globals().items():
        if name.startswith("_") or name in {"pytest", "dataclasses", "math", "random", "time"}:
            continue
        if name in {"ScheduleMode"}:
            continue
        mod_name = getattr(val, "__module__", "")
        if mod_name.startswith("gf2_schedule_audit") and name not in _ALLOWED_IMPORTED_SYMBOLS:
            leaked.append(f"{name} ({mod_name})")
    assert leaked == [], f"Forbidden library helper(s) imported into oracle module: {leaked}"
    assert hasattr(_pkg, "audit_schedule")


def test_blackbox_steppers_and_hankel_equivalence() -> None:
    """Verify literal Galois bit-shift, schoolbook (2*s) mod f, and Fibonacci Hankel conjugacy."""
    for f in (
        0b11,  # x + 1
        0b100,  # x^2 (purely nilpotent)
        0b111,  # x^2 + x + 1
        0b1011,  # x^3 + x + 1
        0b10110,  # x^4 + x^2 + x (singular)
        0b101001,  # (x^2 + x + 1) * (x^3 + x^2 + 1)
        0b100011101,  # x^8 + x^4 + x^3 + x^2 + 1
    ):
        w = _bb_deg(f)
        seen_galois: set[int] = set()
        for s in range(1 << w):
            # 1. Galois shift-XOR equals schoolbook (2 * s) mod f on every state.
            g_shift = _bb_galois_step(s, f, w)
            g_poly = _bb_poly_step(s, 2, f)
            assert g_shift == g_poly

            # 2. Hankel H: Fib -> Galois bijection with H(fib_step(v)) == gal_step(H(v)).
            u = _bb_hankel_fib_to_galois(s, f)
            seen_galois.add(u)
            v_next = _bb_fibonacci_step(s, f, w)
            u_next = _bb_hankel_fib_to_galois(v_next, f)
            assert u_next == _bb_galois_step(u, f, w)

        assert len(seen_galois) == (1 << w), f"Hankel map was not bijective on f=0x{f:x}"


def test_targeted_edge_cases_against_blackbox_oracle() -> None:
    """Deterministic regression vectors covering all 5 pair verdicts, Frobenius stabilization,
    singular asymmetric pre-periods, Fibonacci Hankel equivalence, and window boundary hits.
    """
    # 1. Purely nilpotent f = x^3 (f_unit = 1) with asymmetric pre-periods mu = 0, 1, 2, 3.
    spec_nilp = ScheduleSpec.create(
        0b1000,
        [
            StreamSpec("zero", 0, 4),
            StreamSpec("val2", 0b100, 4),
            StreamSpec("val1", 0b010, 4),
            StreamSpec("val0", 0b001, 4),
        ],
    )
    rep_nilp, _ = _assert_schedule_matches_blackbox(spec_nilp)
    assert [s.preperiod for s in rep_nilp.streams] == [0, 1, 2, 3]
    assert [s.collapses_to_zero for s in rep_nilp.streams] == [False, True, True, True]

    # 2. Non-square Frobenius stabilization g | A' on g^4 where g = x^2 + x + 1 (0b111):
    # A(x) = x * g(x)^2 + x^2 + 1 = x^5 + x^3 + x^2 + x + 1 (0b101111).
    # Here A'(x) = x^4 + x^2 + 1 = g(x)^2 != 0, so g | A', collapsing ord_{g^2}(A) to 3,
    # while ord_{g^3}(A) = 6 and ord_{g^4}(A) = 6.
    g = 0b111
    f_g4 = _bb_poly_pow(g, 4)
    step_frob = _bb_poly_mul(2, _bb_poly_pow(g, 2)) ^ 0b101  # x^5 + x^3 + x^2 + x + 1
    s_base = 1
    s_lvl2_hit = _bb_poly_powmod(step_frob, 2, f_g4)
    s_lvl2_fail = s_lvl2_hit ^ g  # matches mod g, fails at g^2 (single candidate!)
    s_lvl3_fail = s_lvl2_hit ^ _bb_poly_pow(g, 2)  # matches mod g^2, check lift to g^3/g^4
    s_lvl4_fail = s_lvl2_hit ^ _bb_poly_pow(g, 3)  # matches mod g^3, fails at g^4.
    spec_frob = ScheduleSpec.create(
        f_g4,
        [
            StreamSpec("base", s_base, 20),
            StreamSpec("hit", s_lvl2_hit, 20),
            StreamSpec("fail_g2", s_lvl2_fail, 20),
            StreamSpec("cand_g3", s_lvl3_fail, 20),
            StreamSpec("fail_g4", s_lvl4_fail, 20),
        ],
        step_poly=step_frob,
    )
    rep_frob, _ = _assert_schedule_matches_blackbox(spec_frob)
    assert rep_frob.polynomial.min_nontrivial_cycle_period == 3
    obstructions = {(p.stream_a, p.stream_b): p.obstruction for p in rep_frob.pairs}
    assert obstructions[("base", "hit")] is None
    assert obstructions[("base", "fail_g2")] == "LIFT_OBSTRUCTION"
    assert obstructions[("base", "fail_g4")] == "LIFT_OBSTRUCTION"

    # 3. Fibonacci vs Galois exact Hankel trajectory isomorphism on singular composite
    # f = x^2 * (x^2 + x + 1)^2 * (x^3 + x + 1).
    f_mix = _bb_poly_mul(0b100, _bb_poly_mul(_bb_poly_pow(0b111, 2), 0b1011))
    fib_seeds = [1, 7, 19, 42, 128]
    fib_spec = ScheduleSpec.create(
        f_mix,
        [StreamSpec(f"s{i}", sd, 35 + i) for i, sd in enumerate(fib_seeds)],
        mode="fibonacci",
    )
    gal_spec = ScheduleSpec.create(
        f_mix,
        [
            StreamSpec(f"s{i}", _bb_hankel_fib_to_galois(sd, f_mix), 35 + i)
            for i, sd in enumerate(fib_seeds)
        ],
        mode="galois",
    )
    rep_fib, _ = _assert_schedule_matches_blackbox(fib_spec)
    rep_gal, _ = _assert_schedule_matches_blackbox(gal_spec)
    for sf, sg in zip(rep_fib.streams, rep_gal.streams, strict=True):
        assert sf.preperiod == sg.preperiod
        assert sf.cycle_period == sg.cycle_period
        assert sf.collapses_to_zero == sg.collapses_to_zero
        assert sf.first_self_reuse == sg.first_self_reuse
        assert sf.has_window_reuse == sg.has_window_reuse
    assert rep_fib.pairs == rep_gal.pairs


# 4. High-Volume Randomized Differential Fuzzing (Fast CI Tier + Slow Tier)


def test_randomized_blackbox_differential_ci_tier() -> None:
    """Fast default CI tier: 3,050 randomized schedules across widths 2..14 (< 8 s)."""
    rng = random.Random(0x6F32_A0D1_2026)
    total_schedules = 3050
    total_verdicts = 0
    seen_obstructions: set[str | None] = set()

    for idx in range(total_schedules):
        family = idx % 8
        # Weight widths across 2..14 so all widths 2..14 are exercised in < 4.5 s.
        if idx % 25 < 21:
            max_w = 8
        elif idx % 25 < 24:
            max_w = 11
        else:
            max_w = 14
        spec = _generate_adversarial_schedule(
            rng,
            family,
            min_streams=2,
            max_streams=4,
            max_width=max_w,
        )
        rep, v_cnt = _assert_schedule_matches_blackbox(spec)
        total_verdicts += v_cnt
        for p in rep.pairs:
            seen_obstructions.add(p.obstruction)

    assert total_schedules >= 3000
    assert total_verdicts >= 15000
    # Confirm every algebraic verdict class was actively triggered and verified.
    assert seen_obstructions >= {
        None,
        "VALUATION_MISMATCH",
        "COSET_DISJOINT",
        "LIFT_OBSTRUCTION",
        "CRT_INCONSISTENT",
    }


@pytest.mark.slow
def test_randomized_blackbox_differential_stress_50k_verdicts() -> None:
    """Stress tier: 5,500+ randomized domains and > 50,000 verified verdicts."""
    rng = random.Random(0x510F_BEEF_CAFE_77)
    total_domains = 5500
    total_pair_verdicts = 0
    total_all_verdicts = 0
    seen_obstructions: set[str | None] = set()

    for idx in range(total_domains):
        family = idx % 8
        if idx % 20 < 16:
            max_w = 8
        elif idx % 20 < 19:
            max_w = 11
        else:
            max_w = 14
        spec = _generate_adversarial_schedule(
            rng,
            family,
            min_streams=5,
            max_streams=5,
            max_width=max_w,
        )
        rep, v_cnt = _assert_schedule_matches_blackbox(spec)
        total_pair_verdicts += len(rep.pairs)
        total_all_verdicts += v_cnt
        for p in rep.pairs:
            seen_obstructions.add(p.obstruction)

    assert total_domains >= 5000
    assert total_pair_verdicts >= 50000
    assert total_all_verdicts >= 80000
    assert seen_obstructions >= {
        None,
        "VALUATION_MISMATCH",
        "COSET_DISJOINT",
        "LIFT_OBSTRUCTION",
        "CRT_INCONSISTENT",
    }


# 5. 128-bit & 256-bit Cryptographic & High-Multiplicity Adversarial Vectors

# Canonical primitive polynomials (each factor's irreducibility and exact multiplicative order are
# independently proven inside verify_certificate on every composite schedule below):
_G26_PRIM = 0x4000047  # x^26 + x^6 + x^2 + x + 1
_G30_PRIM = 0x40000053  # x^30 + x^6 + x^4 + x + 1
_G32_A_PRIM = 0x1000000AF  # x^32 + x^7 + x^5 + x^3 + x^2 + x + 1
_G32_B_PRIM = 0x1000000C5  # x^32 + x^7 + x^6 + x^2 + 1
_G34_PRIM = 0x4000000E7  # x^34 + x^7 + x^6 + x^5 + x^2 + x + 1
_G36_PRIM = 0x1000000077  # x^36 + x^6 + x^5 + x^4 + x^2 + x + 1
_G40_PRIM = 0x10000000039  # x^40 + x^5 + x^4 + x^3 + 1
_G44_PRIM = 0x100000000065  # x^44 + x^6 + x^5 + x^2 + 1
_G48_PRIM = 0x10000000000B7  # x^48 + x^7 + x^5 + x^4 + x^2 + x + 1


def test_128bit_xts_aes_and_127bit_mersenne_vectors() -> None:
    """Verify IEEE P1619 XTS-AES / GCM (128-bit) and 127-bit Mersenne cryptographic schedules."""
    # 1. IEEE P1619 XTS-AES / GCM: x^128 + x^7 + x^2 + x + 1
    f_xts = "x^128 + x^7 + x^2 + x + 1"
    f_xts_int = (1 << 128) | (1 << 7) | (1 << 2) | (1 << 1) | 1
    pa_xts = audit_polynomial(f_xts)
    assert pa_xts.degree == 128
    assert pa_xts.is_irreducible is True
    assert pa_xts.is_primitive is True
    assert pa_xts.max_cycle_period == (1 << 128) - 1
    assert pa_xts.weak_subspaces == ()

    # Deep ~2^55 smooth-subgroup collision on XTS-AES:
    q_f6 = 67_280_421_310_721
    deep_xts_offset = 537 * q_f6  # ~3.61e16 > 2^55
    assert deep_xts_offset > (1 << 55)
    sa_xts = 0x0123456789ABCDEF_FEDCBA9876543211
    sb_xts = _bb_poly_mod(
        _bb_poly_mul(_bb_poly_powmod(2, deep_xts_offset, f_xts_int), sa_xts),
        f_xts_int,
    )
    spec_xts = ScheduleSpec.create(
        f_xts,
        [
            StreamSpec("tweak_a", sa_xts, 1 << 60),
            StreamSpec("tweak_b", sb_xts, 1 << 60),
        ],
    )
    t0 = time.perf_counter()
    rep_xts = audit_schedule(spec_xts)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 150.0, f"XTS-AES deep audit took {elapsed_ms:.2f} ms"
    assert rep_xts.certificate is not None
    assert verify_certificate(spec_xts, rep_xts, rep_xts.certificate) == []
    assert rep_xts.pairs[0].status == "COLLISION"
    assert rep_xts.pairs[0].same_steady_orbit is True
    assert rep_xts.pairs[0].steady_phase_offset == deep_xts_offset
    assert rep_xts.pairs[0].earliest_reuse == (deep_xts_offset, 0)

    # Also test within-window arbitrary-offset XTS-AES collision recovered via windowed BSGS.
    win_offset = 42_424
    sb_xts_win = _bb_poly_mod(
        _bb_poly_mul(_bb_poly_powmod(2, win_offset, f_xts_int), sa_xts),
        f_xts_int,
    )
    spec_xts_win = ScheduleSpec.create(
        f_xts,
        [StreamSpec("a", sa_xts, 100_000), StreamSpec("b", sb_xts_win, 100_000)],
    )
    rep_xts_win = audit_schedule(spec_xts_win)
    assert rep_xts_win.certificate is not None
    assert verify_certificate(spec_xts_win, rep_xts_win, rep_xts_win.certificate) == []
    assert rep_xts_win.pairs[0].steady_phase_offset == win_offset

    # 2. 127-bit Mersenne prime polynomial: x^127 + x + 1 (period M_127 = 2^127 - 1, prime).
    f_m127 = "x^127 + x + 1"
    f_m127_int = (1 << 127) | 2 | 1
    m127_prime = (1 << 127) - 1
    pa_m127 = audit_polynomial(f_m127)
    assert pa_m127.is_irreducible is True
    assert pa_m127.is_primitive is True
    assert pa_m127.max_cycle_period == m127_prime

    # Within-window planted hit on M_127 -> exact STEADY_ORBIT proof via windowed BSGS.
    sa_m = 0x5555_AAAA_1234_5678_9ABC_DEF0_1357_9BDF
    m_off = 31_337
    sb_m = _bb_poly_mod(_bb_poly_mul(_bb_poly_powmod(2, m_off, f_m127_int), sa_m), f_m127_int)
    spec_m_hit = ScheduleSpec.create(
        f_m127,
        [StreamSpec("a", sa_m, 65_536), StreamSpec("b", sb_m, 65_536)],
    )
    t0 = time.perf_counter()
    rep_m_hit = audit_schedule(spec_m_hit)
    elapsed_m_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_m_ms < 150.0, f"127-bit Mersenne BSGS audit took {elapsed_m_ms:.2f} ms"
    assert rep_m_hit.certificate is not None
    assert verify_certificate(spec_m_hit, rep_m_hit, rep_m_hit.certificate) == []
    assert rep_m_hit.pairs[0].steady_phase_offset == m_off

    # Distant seeds on M_127 with small window -> window verified free + BUDGET_EXCEEDED witness.
    sb_m_far = _bb_poly_mod(
        _bb_poly_mul(_bb_poly_powmod(2, 1 << 90, f_m127_int), sa_m),
        f_m127_int,
    )
    spec_m_far = ScheduleSpec.create(
        f_m127,
        [StreamSpec("a", sa_m, 2048), StreamSpec("b", sb_m_far, 2048)],
    )
    rep_m_far = audit_schedule(spec_m_far)
    assert rep_m_far.certificate is not None
    assert rep_m_far.pairs[0].status == "BUDGET_EXCEEDED"
    assert rep_m_far.certificate.pairs[0].window_verified_free is True
    assert rep_m_far.certificate.pairs[0].budget_prime == m127_prime
    assert (
        verify_certificate(
            spec_m_far,
            rep_m_far,
            rep_m_far.certificate,
            allow_budget_exceeded=True,
        )
        == []
    )
    assert verify_certificate(spec_m_far, rep_m_far, rep_m_far.certificate) != []


@pytest.mark.parametrize(
    ("label", "deg_rep", "rep_exp", "deg_other", "rep_poly", "other_poly"),
    [
        ("g44^2 * g36", 44, 2, 36, _G44_PRIM, _G36_PRIM),
        ("g48^2 * g30", 48, 2, 30, _G48_PRIM, _G30_PRIM),
        ("g34^3 * g26", 34, 3, 26, _G34_PRIM, _G26_PRIM),
    ],
)
def test_128bit_repeated_factor_planted_2pow55_nonunit_and_unit_collisions(
    label: str,
    deg_rep: int,
    rep_exp: int,
    deg_other: int,
    rep_poly: int,
    other_poly: int,
) -> None:
    """Verify exact < 150 ms recovery of planted ~2^55 non-unit & unit collisions on
    g_44^2 * g_36, g_48^2 * g_30, and 128-bit g_34^3 * g_26.
    """
    g_rep = rep_poly
    g_other = other_poly
    g_rep_pow = _bb_poly_pow(g_rep, rep_exp)
    f = _bb_poly_mul(g_rep_pow, g_other)
    assert _bb_deg(f) == deg_rep * rep_exp + deg_other

    planted_offset = (1 << 55) + 0x13579BDF2468ACE

    # Non-unit seed divisible by g_rep (valuation 1 mod g_rep^rep_exp, unit mod g_other):
    # lies in a proper weak subspace with period >= lcm(2^deg_rep - 1, 2^deg_other - 1) >> 2^55.
    sa_nonunit = _bb_poly_crt(
        [
            (_bb_poly_mul(g_rep, 0x12345), g_rep_pow),
            (0x9BDF1, g_other),
        ]
    )
    assert _bb_poly_gcd(sa_nonunit, f) == g_rep
    sb_nonunit = _bb_poly_mod(
        _bb_poly_mul(_bb_poly_powmod(2, planted_offset, f), sa_nonunit),
        f,
    )

    # Full unit seed exercising full Hensel doubling lift mod g_rep^rep_exp + Hensel obstruction,
    # audited together with the non-unit weak-subspace streams in a single 5-stream schedule:
    sa_unit = _bb_poly_crt([(0xACE1357, g_rep_pow), (0x2468BDF, g_other)])
    assert _bb_poly_gcd(sa_unit, f) == 1
    sb_unit = _bb_poly_mod(
        _bb_poly_mul(_bb_poly_powmod(2, planted_offset, f), sa_unit),
        f,
    )
    sb_lift_obs = _bb_poly_crt(
        [
            (_bb_poly_mod(sb_unit, g_rep_pow) ^ _bb_poly_pow(g_rep, rep_exp - 1), g_rep_pow),
            (_bb_poly_mod(sb_unit, g_other), g_other),
        ]
    )
    spec_all = ScheduleSpec.create(
        f,
        [
            StreamSpec("nonunit_a", sa_nonunit, 1 << 60),
            StreamSpec("nonunit_b", sb_nonunit, 1 << 60),
            StreamSpec("unit_a", sa_unit, 1 << 60),
            StreamSpec("unit_b", sb_unit, 1 << 60),
            StreamSpec("lift_obs", sb_lift_obs, 1 << 60),
        ],
    )
    t0 = time.perf_counter()
    rep_all = audit_schedule(spec_all)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert dt_ms < 150.0, f"{label} 5-stream deep audit took {dt_ms:.2f} ms"
    assert rep_all.certificate is not None
    assert verify_certificate(spec_all, rep_all, rep_all.certificate) == []

    pair_map = {(p.stream_a, p.stream_b): p for p in rep_all.pairs}
    p_nu = pair_map[("nonunit_a", "nonunit_b")]
    assert p_nu.status == "COLLISION"
    assert p_nu.same_steady_orbit is True
    assert p_nu.steady_phase_offset == planted_offset
    assert p_nu.earliest_reuse == (planted_offset, 0)
    assert p_nu.earliest_reuse_horizon == planted_offset
    assert rep_all.streams[0].cycle_period < rep_all.polynomial.max_cycle_period

    p_u = pair_map[("unit_a", "unit_b")]
    assert p_u.steady_phase_offset == planted_offset

    p_lift = pair_map[("unit_a", "lift_obs")]
    assert p_lift.status == "DISJOINT"
    assert p_lift.obstruction == "LIFT_OBSTRUCTION"

    p_val = pair_map[("nonunit_a", "unit_a")]
    assert p_val.status == "DISJOINT"
    assert p_val.obstruction == "VALUATION_MISMATCH"


def test_104bit_equal_degree_g32a_g32b_g40_crt_trap() -> None:
    """104-bit equal-degree g_32_a * g_32_b * g_40 CRT trap where two distinct degree-32
    irreducibles share order 2^32 - 1 = 3 * 5 * 17 * 257 * 65537 and conflict ONLY mod 65537!
    """
    g32_a = _G32_A_PRIM
    g32_b = _G32_B_PRIM
    assert g32_a != g32_b
    g40 = _G40_PRIM
    f = _bb_poly_mul(_bb_poly_mul(g32_a, g32_b), g40)
    assert _bb_deg(f) == 104

    sa = _bb_poly_crt([(0x13579BDF, g32_a), (0x2468ACE1, g32_b), (0x55AA55AA1, g40)])
    # Agree modulo 3 * 5 * 17 * 257 = 65535 (including gcd(2^32 - 1, 2^40 - 1) = 255!),
    # but conflict modulo Fermat prime 65537.
    d1 = 1_234_567_890
    d2_trap = d1 + 65535  # d2 - d1 = 65535 != 0 (mod 65537), while == 0 (mod 65535).
    assert math.gcd((1 << 32) - 1, (1 << 40) - 1) == 255
    assert (d2_trap - d1) % 255 == 0
    assert (d2_trap - d1) % 65537 != 0

    sb_trap = _bb_poly_crt(
        [
            (_bb_poly_mod(_bb_poly_mul(_bb_poly_powmod(2, d1, g32_a), sa), g32_a), g32_a),
            (_bb_poly_mod(_bb_poly_mul(_bb_poly_powmod(2, d2_trap, g32_b), sa), g32_b), g32_b),
            (_bb_poly_mod(_bb_poly_mul(_bb_poly_powmod(2, d1, g40), sa), g40), g40),
        ]
    )
    deep_offset = (1 << 55) + 77_777_777_777
    sb_hit = _bb_poly_mod(_bb_poly_mul(_bb_poly_powmod(2, deep_offset, f), sa), f)

    spec = ScheduleSpec.create(
        f,
        [
            StreamSpec("base", sa, 1 << 60),
            StreamSpec("crt_trap", sb_trap, 1 << 60),
            StreamSpec("deep_hit", sb_hit, 1 << 60),
        ],
    )
    t0 = time.perf_counter()
    rep = audit_schedule(spec)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 150.0, f"104-bit CRT trap audit took {elapsed_ms:.2f} ms"
    assert rep.certificate is not None
    assert verify_certificate(spec, rep, rep.certificate) == []

    pair_map = {(p.stream_a, p.stream_b): p for p in rep.pairs}
    p_trap = pair_map[("base", "crt_trap")]
    assert p_trap.status == "DISJOINT"
    assert p_trap.same_steady_orbit is False
    assert p_trap.obstruction == "CRT_INCONSISTENT"

    p_hit = pair_map[("base", "deep_hit")]
    assert p_hit.status == "COLLISION"
    assert p_hit.same_steady_orbit is True
    assert p_hit.steady_phase_offset == deep_offset


def test_256bit_composite_repeated_factor_deep_collision() -> None:
    """256-bit composite schedule g_48^2 * g_44^2 * g_40 * g_32 with ~2^55 planted offset."""
    g48 = _G48_PRIM
    g44 = _G44_PRIM
    g40 = _G40_PRIM
    g32 = _G32_A_PRIM

    g48_2 = _bb_poly_pow(g48, 2)
    g44_2 = _bb_poly_pow(g44, 2)
    f = _bb_poly_mul(_bb_poly_mul(g48_2, g44_2), _bb_poly_mul(g40, g32))
    assert _bb_deg(f) == 256

    planted_offset = (1 << 55) + 0x7654_3210_FEDC
    # Non-unit seed divisible by g48 (valuation 1 mod g48^2, unit elsewhere).
    sa = _bb_poly_crt(
        [
            (_bb_poly_mul(g48, 0x13579B), g48_2),
            (0x2468ACE135, g44_2),
            (0x9ABCDEF01, g40),
            (0x5A5A5A5B, g32),
        ]
    )
    sb = _bb_poly_mod(_bb_poly_mul(_bb_poly_powmod(2, planted_offset, f), sa), f)

    spec = ScheduleSpec.create(
        f,
        [
            StreamSpec("s256_a", sa, 1 << 60),
            StreamSpec("s256_b", sb, 1 << 60),
        ],
    )
    t0 = time.perf_counter()
    rep = audit_schedule(spec)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 150.0, f"256-bit composite audit took {elapsed_ms:.2f} ms"
    assert rep.certificate is not None
    assert verify_certificate(spec, rep, rep.certificate) == []
    assert rep.polynomial.degree == 256
    assert rep.pairs[0].status == "COLLISION"
    assert rep.pairs[0].same_steady_orbit is True
    assert rep.pairs[0].steady_phase_offset == planted_offset
    assert rep.pairs[0].earliest_reuse == (planted_offset, 0)


# 6. Adversarial Certificate Forgery & Report Desynchronization Attacks


@pytest.mark.parametrize(
    "forged_prime",
    [
        0,
        1,
        -13,
        True,  # bool is a subclass of int in Python.
        341,  # 11 * 31 (base-2 Fermat pseudoprime)
        561,  # 3 * 11 * 17 (Carmichael number)
        1105,  # 5 * 13 * 17 (Carmichael number)
        1729,  # 7 * 13 * 19 (Hardy-Ramanujan Carmichael number)
        2047,  # 2^11 - 1 = 23 * 89 (composite Mersenne & base-2 strong pseudoprime!)
        41041,  # 7 * 11 * 13 * 41 (Carmichael number)
        1_373_653,  # strong pseudoprime to bases {2, 3}
        25_326_001,  # strong pseudoprime to bases {2, 3, 5}
        3_215_031_751,  # strong pseudoprime to bases {2, 3, 5, 7}
        2_152_302_898_747,  # strong pseudoprime to bases {2, 3, 5, 7, 11}
        3_474_749_660_383,  # strong pseudoprime to bases {2, 3, 5, 7, 11, 13}
        (1 << 67) - 1,  # M_67 = 193707721 * 761838257287 (composite Mersenne number!)
    ],
)
def test_forged_known_primes_carmichael_and_pseudoprimes_rejected(
    forged_prime: int | bool,
) -> None:
    """verify_certificate must reject Carmichael numbers, strong pseudoprimes, and booleans."""
    spec = ScheduleSpec.create(0b1011, [StreamSpec("a", 1, 10), StreamSpec("b", 2, 10)])
    rep = audit_schedule(spec)
    assert rep.certificate is not None
    assert verify_certificate(spec, rep, rep.certificate) == []

    forged_cert = dataclasses.replace(
        rep.certificate,
        known_primes=(*rep.certificate.known_primes, forged_prime),  # type: ignore[arg-type]
    )
    errors = verify_certificate(spec, rep, forged_cert)
    assert any("known_primes" in err for err in errors), f"Accepted {forged_prime!r}: {errors}"


def test_forged_pratt_certificates_unconditional_rejection() -> None:
    """verify_certificate must unconditionally reject forged Lucas-Pratt steps."""
    spec = ScheduleSpec.create(0b1011, [StreamSpec("a", 1, 10), StreamSpec("b", 2, 10)])
    rep = audit_schedule(spec)
    assert rep.certificate is not None
    base_cert = rep.certificate
    assert verify_certificate(spec, rep, base_cert) == []

    # Valid prefix certifying {3, 5, 7} so we can forge composite 561 (560 = 2^4 * 5 * 7)
    valid_small_pratt = (
        (3, 2, ((2, 1),)),
        (5, 2, ((2, 2),)),
        (7, 3, ((2, 1), (3, 1))),
    )
    forged_pratt_cases = [
        # Carmichael number 561 = 3 * 11 * 17 with true factorization of 560 = 2^4 * 5 * 7
        (*valid_small_pratt, (561, 2, ((2, 4), (5, 1), (7, 1)))),
        # Composite Mersenne 2047 = 2^11 - 1 = 23 * 89 (2046 = 2 * 3 * 11 * 31)
        (
            *valid_small_pratt,
            (11, 2, ((2, 1), (5, 1))),
            (31, 3, ((2, 1), (3, 1), (5, 1))),
            (2047, 2, ((2, 1), (3, 1), (11, 1), (31, 1))),
        ),
        # Non-primitive witness a=4 for prime 5 (4^2 == 1 mod 5, order 2 != 4)
        ((3, 2, ((2, 1),)), (5, 4, ((2, 2),)), (7, 3, ((2, 1), (3, 1)))),
        # Topological violation: 7 depends on 3 before 3 is certified
        ((7, 3, ((2, 1), (3, 1))), (3, 2, ((2, 1),))),
    ]
    for bad_steps in forged_pratt_cases:
        bad_cert = dataclasses.replace(base_cert, pratt_certificates=bad_steps)
        errs = verify_certificate(
            spec,
            dataclasses.replace(rep, certificate=bad_cert),
            bad_cert,
        )
        assert any("pratt_certificates" in e for e in errs), f"Failed to reject {bad_steps!r}"


def test_forged_reducible_factors_and_modulus_partition_rejected() -> None:
    """verify_certificate must catch reducible factor claims and corrupted unit/nilpotent splits."""
    # f = x^2 * (x^2 + x + 1) * (x^3 + x + 1)
    g2 = 0b111
    g3 = 0b1011
    f_unit = _bb_poly_mul(g2, g3)
    f = _bb_poly_mul(0b100, f_unit)
    spec = ScheduleSpec.create(f, [StreamSpec("a", 1, 12), StreamSpec("b", 3, 12)])
    rep = audit_schedule(spec)
    assert rep.certificate is not None
    cert = rep.certificate
    assert verify_certificate(spec, rep, cert) == []

    # Attack 1: Claim product g2 * g3 is a single degree-5 irreducible factor.
    forged_reducible = dataclasses.replace(cert, factors=((2, 2), (f_unit, 1)))
    errs_1 = verify_certificate(spec, rep, forged_reducible)
    assert any("Rabin irreducibility" in e for e in errs_1)

    # Attack 2: Claim g2^2 is a single degree-4 irreducible on f_sq = g2^2.
    f_sq = _bb_poly_pow(g2, 2)
    spec_sq = ScheduleSpec.create(f_sq, [StreamSpec("a", 1, 10)])
    rep_sq = audit_schedule(spec_sq)
    assert rep_sq.certificate is not None
    forged_sq = dataclasses.replace(rep_sq.certificate, factors=((f_sq, 1),))
    errs_2 = verify_certificate(spec_sq, rep_sq, forged_sq)
    assert any("Rabin irreducibility" in e for e in errs_2)

    # Attack 3: Duplicate factor entries ((g2, 1), (g2, 1)) instead of ((g2, 2),).
    forged_dup = dataclasses.replace(rep_sq.certificate, factors=((g2, 1), (g2, 1)))
    errs_3 = verify_certificate(spec_sq, rep_sq, forged_dup)
    assert any("duplicate factor" in e for e in errs_3)

    # Attack 4: Preserve unit_modulus * nilpotent_modulus == f while moving x into unit_modulus.
    forged_split = dataclasses.replace(
        cert,
        unit_modulus=_bb_poly_mul(2, f_unit),
        nilpotent_modulus=2,
    )
    assert _bb_poly_mul(forged_split.unit_modulus, forged_split.nilpotent_modulus) == f
    errs_4 = verify_certificate(spec, rep, forged_split)
    assert errs_4 != []

    # Attack 5: Wrong certificate version.
    forged_ver = dataclasses.replace(cert, version=CERT_VERSION + 1)
    assert any("version" in e for e in verify_certificate(spec, rep, forged_ver))


def test_forged_stream_and_pair_witness_mutations_rejected() -> None:
    """Exhaustively mutate steady_offset, stream preperiod/period minimality, VALUATION_MISMATCH,
    COSET_DISJOINT, LIFT_OBSTRUCTION, CRT_INCONSISTENT, and report fields.
    """
    # Build one schedule exhibiting STEADY_ORBIT, VALUATION_MISMATCH, COSET_DISJOINT,
    # LIFT_OBSTRUCTION, and asymmetric preperiods: f = x^2 * (x^2 + x + 1)^3 * (x^4+x^3+x^2+x+1).
    g_rep = 0b111  # deg 2, order 3
    g_np = 0b11111  # deg 4 non-primitive, order 5 (3 cosets!)
    m_nilp = 0b100  # x^2
    m_rep = _bb_poly_pow(g_rep, 3)  # order 12
    f = _bb_poly_mul(m_nilp, _bb_poly_mul(m_rep, g_np))

    sa = _bb_poly_crt([(1, m_nilp), (1, m_rep), (1, g_np)])
    # sb_orbit: shifted by 7 on steady state, different transient nilpotent part
    sb_orbit = _bb_poly_crt(
        [
            (2, m_nilp),
            (_bb_poly_powmod(2, 7, m_rep), m_rep),
            (_bb_poly_powmod(2, 7, g_np), g_np),
        ]
    )
    # sc_val: valuation 1 at g_rep -> VALUATION_MISMATCH vs sa
    sc_val = _bb_poly_crt([(0, m_nilp), (g_rep, m_rep), (1, g_np)])
    # sd_coset: same valuation 0, but x+1 (0b11) is in a disjoint order-5 coset mod g_np.
    sd_coset = _bb_poly_crt([(0, m_nilp), (1, m_rep), (0b11, g_np)])
    # se_lift: matches sa mod g_rep^2 (d1 = 0), perturbed by g_rep^2 -> LIFT_OBSTRUCTION at level 3.
    se_lift = _bb_poly_crt(
        [
            (0, m_nilp),
            (1 ^ _bb_poly_pow(g_rep, 2), m_rep),
            (1, g_np),
        ]
    )

    spec = ScheduleSpec.create(
        f,
        [
            StreamSpec("sa", sa, 80),
            StreamSpec("sb_orbit", sb_orbit, 80),
            StreamSpec("sc_val", sc_val, 80),
            StreamSpec("sd_coset", sd_coset, 80),
            StreamSpec("se_lift", se_lift, 80),
        ],
    )
    rep = audit_schedule(spec)
    assert rep.certificate is not None
    cert = rep.certificate
    assert verify_certificate(spec, rep, cert) == []

    # --- Stream witness forgeries ---
    s0_cert: StreamCertificate = cert.streams[0]
    assert s0_cert.preperiod == 2
    # 1. Non-minimal period 2 * P (still satisfies A^(mu + 2P) S == A^mu S!)
    bad_s_per = dataclasses.replace(s0_cert, period=2 * s0_cert.period)
    bad_rep_s_per = dataclasses.replace(rep.streams[0], cycle_period=2 * s0_cert.period)
    errs = verify_certificate(
        spec,
        dataclasses.replace(rep, streams=(bad_rep_s_per, *rep.streams[1:])),
        dataclasses.replace(cert, streams=(bad_s_per, *cert.streams[1:])),
    )
    assert any("not minimal" in e for e in errs)

    # 2. Non-minimal preperiod mu + 1 (still periodic from mu + 1!)
    bad_s_mu_hi = dataclasses.replace(s0_cert, preperiod=s0_cert.preperiod + 1)
    bad_rep_s_mu_hi = dataclasses.replace(rep.streams[0], preperiod=s0_cert.preperiod + 1)
    errs = verify_certificate(
        spec,
        dataclasses.replace(rep, streams=(bad_rep_s_mu_hi, *rep.streams[1:])),
        dataclasses.replace(cert, streams=(bad_s_mu_hi, *cert.streams[1:])),
    )
    assert any("preperiod" in e and "not minimal" in e for e in errs)

    # 3. Sub-minimal preperiod mu - 1
    bad_s_mu_lo = dataclasses.replace(s0_cert, preperiod=s0_cert.preperiod - 1)
    bad_rep_s_mu_lo = dataclasses.replace(rep.streams[0], preperiod=s0_cert.preperiod - 1)
    errs = verify_certificate(
        spec,
        dataclasses.replace(rep, streams=(bad_rep_s_mu_lo, *rep.streams[1:])),
        dataclasses.replace(cert, streams=(bad_s_mu_lo, *cert.streams[1:])),
    )
    assert errs != []

    def _mutate_pair(
        idx: int,
        new_pc: PairCertificate,
        new_pa: PairAudit | None = None,
    ) -> list[str]:
        pcs = list(cert.pairs)
        pcs[idx] = new_pc
        pas = list(rep.pairs)
        if new_pa is not None:
            pas[idx] = new_pa
        return verify_certificate(
            spec,
            dataclasses.replace(rep, pairs=tuple(pas)),
            dataclasses.replace(cert, pairs=tuple(pcs)),
        )

    pair_idx_by_names = {(p.stream_a, p.stream_b): i for i, p in enumerate(cert.pairs)}

    # --- Pair 1: STEADY_ORBIT off-by-one steady_offset & out-of-range d0 + P ---
    # Note: mu(sa) = 2 while mu(sb_orbit) = 1 (sb_orbit == x mod x^2), so
    # sa_steady = x^2 * sa and sb_steady = x^1 * x^7 = x^8, giving steady_offset = 8 - 2 = 6.
    idx_orb = pair_idx_by_names[("sa", "sb_orbit")]
    pc_orb = cert.pairs[idx_orb]
    assert pc_orb.verdict == "STEADY_ORBIT"
    assert pc_orb.steady_offset == 6
    assert pc_orb.steady_period is not None

    for bad_d0 in (5, 7, -1, pc_orb.steady_offset + pc_orb.steady_period):
        errs = _mutate_pair(idx_orb, dataclasses.replace(pc_orb, steady_offset=bad_d0))
        assert errs != [], f"Failed to reject forged steady_offset={bad_d0}"

    # Forged transient_collisions entry on STEADY_ORBIT
    errs = _mutate_pair(
        idx_orb,
        dataclasses.replace(pc_orb, transient_collisions=((0, 0),)),
    )
    assert any("transient_collisions" in e for e in errs)

    # Report desynchronization: tamper window_collision_count by +1 while keeping cert untouched
    pa_orb = rep.pairs[idx_orb]
    errs = _mutate_pair(
        idx_orb,
        pc_orb,
        dataclasses.replace(pa_orb, window_collision_count=pa_orb.window_collision_count + 1),
    )
    assert any("window_collision_count" in e for e in errs)

    # --- Pair 2: VALUATION_MISMATCH off-by-one val_a and equal-valuation forgery ---
    idx_val = pair_idx_by_names[("sa", "sc_val")]
    pc_val = cert.pairs[idx_val]
    assert pc_val.verdict == "VALUATION_MISMATCH"
    assert pc_val.val_a == 0
    assert pc_val.val_b == 1
    assert _mutate_pair(idx_val, dataclasses.replace(pc_val, val_a=1)) != []
    assert _mutate_pair(idx_val, dataclasses.replace(pc_val, val_b=2)) != []

    # --- Pair 3: COSET_DISJOINT forged order_mod_g & false coset claim on STEADY_ORBIT ---
    idx_cos = pair_idx_by_names[("sa", "sd_coset")]
    pc_cos = cert.pairs[idx_cos]
    assert pc_cos.verdict == "COSET_DISJOINT"
    assert pc_cos.order_mod_g == 5
    assert _mutate_pair(idx_cos, dataclasses.replace(pc_cos, order_mod_g=1)) != []
    assert _mutate_pair(idx_cos, dataclasses.replace(pc_cos, order_mod_g=15)) != []

    # Claim COSET_DISJOINT on ("sa", "sb_orbit") which are actually in the SAME coset.
    forged_false_coset = PairCertificate(
        stream_a="sa",
        stream_b="sb_orbit",
        verdict="COSET_DISJOINT",
        transient_collisions=pc_orb.transient_collisions,
        factor_poly=g_np,
        factor_exp=1,
        val_a=0,
        val_b=0,
        order_mod_g=5,
    )
    forged_pa_disjoint = PairAudit(
        stream_a="sa",
        stream_b="sb_orbit",
        status="DISJOINT",
        same_steady_orbit=False,
        steady_phase_offset=None,
        shared_steady_period=None,
        earliest_reuse=None,
        earliest_reuse_horizon=None,
        lexicographical_first=None,
        window_collision_count=0,
        obstruction="COSET_DISJOINT",
    )
    errs = _mutate_pair(idx_orb, forged_false_coset, forged_pa_disjoint)
    assert any("COSET_DISJOINT" in e for e in errs)

    # --- Pair 4: LIFT_OBSTRUCTION off-by-one lift_level, base_dlog, order_mod_level ---
    # Note: mu(sa) = 2 while mu(se_lift) = 0, so sa_steady = x^2 and se_steady = 1 + g_rep^2;
    # mod g_rep = x^2 + x + 1, x^1 * x^2 = x^3 == 1, so base_dlog = 1, lifting to cand = 4 at
    # level 2 (x^4 * x^2 = x^6 == 1 mod g_rep^2) and obstructed at lift_level = 3.
    idx_lift = pair_idx_by_names[("sa", "se_lift")]
    pc_lift = cert.pairs[idx_lift]
    assert pc_lift.verdict == "LIFT_OBSTRUCTION"
    assert pc_lift.lift_level == 3
    assert pc_lift.base_dlog == 1
    # Mutate lift_level to 2 (at level 2, cand=4 succeeds!), and to 1 / 4 (out of (1, 3] range):
    for bad_lvl, bad_ord in ((1, 3), (2, 6), (4, 12)):
        errs = _mutate_pair(
            idx_lift,
            dataclasses.replace(pc_lift, lift_level=bad_lvl, order_mod_level=bad_ord),
        )
        assert errs != [], f"Failed to reject forged lift_level={bad_lvl}"

    # Off-by-one base_dlog in {0, 2}
    assert _mutate_pair(idx_lift, dataclasses.replace(pc_lift, base_dlog=0)) != []
    assert _mutate_pair(idx_lift, dataclasses.replace(pc_lift, base_dlog=2)) != []
    # Forged order_mod_level = 6 (wrong order mod g^3, actual is 12)
    assert _mutate_pair(idx_lift, dataclasses.replace(pc_lift, order_mod_level=6)) != []


def test_forged_crt_inconsistent_compatible_and_corrupted_witnesses_rejected() -> None:
    """Forge CRT_INCONSISTENT where gcd(n1, n2) actually divides d1 - d2, or where d1/n1 lie."""
    # f = (x^2 + x + 1) * (x^4 + x + 1): orders n1 = 3, n2 = 15, gcd(3, 15) = 3.
    g1 = 0b111
    g2 = 0b10011
    f = _bb_poly_mul(g1, g2)

    sa = _bb_poly_crt([(1, g1), (1, g2)])
    # Compatible pair: d1 = 2 (mod 3), d2 = 5 (mod 15) -> d1 - d2 = -3, divisible by gcd = 3.
    sb_compat = _bb_poly_crt([(_bb_poly_powmod(2, 2, g1), g1), (_bb_poly_powmod(2, 5, g2), g2)])
    # True CRT conflict: d1 = 1 (mod 3), d2 = 5 (mod 15) -> d1 - d2 = -4, NOT divisible by 3.
    sc_conflict = _bb_poly_crt([(_bb_poly_powmod(2, 1, g1), g1), (_bb_poly_powmod(2, 5, g2), g2)])

    spec = ScheduleSpec.create(
        f,
        [
            StreamSpec("a", sa, 30),
            StreamSpec("compat", sb_compat, 30),
            StreamSpec("conflict", sc_conflict, 30),
        ],
    )
    rep = audit_schedule(spec)
    assert rep.certificate is not None
    cert = rep.certificate
    assert verify_certificate(spec, rep, cert) == []
    assert rep.pairs[0].same_steady_orbit is True
    assert rep.pairs[1].obstruction == "CRT_INCONSISTENT"

    # Attack 1: Claim CRT_INCONSISTENT on ("a", "compat") with true dlogs d1=2, n1=3, d2=5, n2=15
    # where gcd(3, 15) = 3 ACTUALLY divides 2 - 5 = -3.
    forged_compat_crt_pc = PairCertificate(
        stream_a="a",
        stream_b="compat",
        verdict="CRT_INCONSISTENT",
        crt_factor_1=(g1, 1),
        crt_factor_2=(g2, 1),
        crt_dlog_1=2,
        crt_period_1=3,
        crt_dlog_2=5,
        crt_period_2=15,
    )
    forged_compat_crt_pa = PairAudit(
        stream_a="a",
        stream_b="compat",
        status="DISJOINT",
        same_steady_orbit=False,
        steady_phase_offset=None,
        shared_steady_period=None,
        earliest_reuse=None,
        earliest_reuse_horizon=None,
        lexicographical_first=None,
        window_collision_count=0,
        obstruction="CRT_INCONSISTENT",
    )
    errs_compat = verify_certificate(
        spec,
        dataclasses.replace(rep, pairs=(forged_compat_crt_pa, *rep.pairs[1:])),
        dataclasses.replace(cert, pairs=(forged_compat_crt_pc, *cert.pairs[1:])),
    )
    assert any("compatible" in e for e in errs_compat)

    # Attack 2: Lie about crt_dlog_1 = 1 on ("a", "compat") to fake an incompatibility.
    forged_lie_dlog_pc = dataclasses.replace(forged_compat_crt_pc, crt_dlog_1=1)
    errs_lie = verify_certificate(
        spec,
        dataclasses.replace(rep, pairs=(forged_compat_crt_pa, *rep.pairs[1:])),
        dataclasses.replace(cert, pairs=(forged_lie_dlog_pc, *cert.pairs[1:])),
    )
    assert any("congruence 1 failed" in e for e in errs_lie)

    # Attack 3: On real CRT_INCONSISTENT pair ("a", "conflict"), forge crt_period_2 or same factor.
    real_crt_pc = cert.pairs[1]
    assert real_crt_pc.verdict == "CRT_INCONSISTENT"
    errs_per = verify_certificate(
        spec,
        rep,
        dataclasses.replace(
            cert,
            pairs=(
                cert.pairs[0],
                dataclasses.replace(real_crt_pc, crt_period_2=5),
                cert.pairs[2],
            ),
        ),
    )
    assert any("period mismatch" in e for e in errs_per)

    errs_same_fac = verify_certificate(
        spec,
        rep,
        dataclasses.replace(
            cert,
            pairs=(
                cert.pairs[0],
                dataclasses.replace(real_crt_pc, crt_factor_2=real_crt_pc.crt_factor_1),
                cert.pairs[2],
            ),
        ),
    )
    assert any("distinct unit factors" in e for e in errs_same_fac)

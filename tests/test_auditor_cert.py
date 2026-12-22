"""Tests for polynomial/schedule auditing (auditor.py) and independent certificates (cert.py)."""

from __future__ import annotations

import ast
import json
import time
from dataclasses import replace
from pathlib import Path

import pytest

import gf2_schedule_audit.cert as cert_mod
from gf2_schedule_audit.auditor import (
    AuditReport,
    PairAudit,
    PolynomialAudit,
    ScheduleSpec,
    StreamAudit,
    StreamSpec,
    WeakSubspaceInfo,
    audit_polynomial,
    audit_schedule,
    clear_caches,
)
from gf2_schedule_audit.cert import (
    AuditCertificate,
    PairCertificate,
    StreamCertificate,
    verify_certificate,
)
from gf2_schedule_audit.gf2_poly import (
    fibonacci_step,
    galois_step,
    mul,
    mulmod,
    parse_poly,
    powmod,
)


def _simulate_trajectory(
    seed: int,
    blocks: int,
    feedback: int,
    *,
    step_poly: int = 2,
    mode: str = "galois",
) -> list[int]:
    """Literal step-by-step reference trajectory oracle."""
    out: list[int] = []
    cur = seed
    for idx in range(blocks):
        out.append(cur)
        if idx + 1 < blocks:
            if mode == "fibonacci":
                cur = fibonacci_step(cur, feedback)
            elif step_poly == 2:
                cur = galois_step(cur, feedback)
            else:
                cur = mulmod(step_poly, cur, feedback)
    return out


def _oracle_first_self_reuse(seq: list[int]) -> tuple[int, int] | None:
    """First repeating pair (i, j) minimizing j (and then i), matching LFSR first repeat."""
    seen: dict[int, int] = {}
    for idx, val in enumerate(seq):
        if val in seen:
            return (seen[val], idx)
        seen[val] = idx
    return None


def _oracle_pair_metrics(
    seq_a: list[int],
    seq_b: list[int],
) -> tuple[tuple[int, int] | None, int | None, tuple[int, int] | None, int]:
    """Exact 2D brute-force pair collision oracle on [0, len(seq_a)) x [0, len(seq_b))."""
    b_positions: dict[int, list[int]] = {}
    for j, val in enumerate(seq_b):
        b_positions.setdefault(val, []).append(j)

    collisions: list[tuple[int, int]] = []
    for i, val in enumerate(seq_a):
        for j in b_positions.get(val, ()):
            collisions.append((i, j))

    if not collisions:
        return None, None, None, 0

    earliest = min(collisions, key=lambda pair: (max(pair[0], pair[1]), pair[0], pair[1]))
    horizon = max(earliest[0], earliest[1])
    lex_first = min(collisions)
    return earliest, horizon, lex_first, len(collisions)


# 1. Polynomial Audit & Runtime Performance


def test_cert_module_strict_zero_shared_imports() -> None:
    """Verify cert.py does not import sibling arithmetic/factoring/DLog modules at runtime."""
    cert_path = Path(cert_mod.__file__).resolve()
    tree = ast.parse(cert_path.read_text(encoding="utf-8"))
    forbidden = {"gf2_poly", "int_factor", "factor", "dlog_crt"}

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                for mod_name in forbidden:
                    assert mod_name not in alias.name
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            for mod_name in forbidden:
                assert mod_name not in node.module


def test_audit_polynomial_xts_aes_128_under_50ms() -> None:
    """IEEE P1619 XTS-AES polynomial x^128 + x^7 + x^2 + x + 1."""
    # Warm cache-free path and measure wall-clock execution
    t0 = time.perf_counter()
    res = audit_polynomial("x^128 + x^7 + x^2 + x + 1")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert elapsed_ms < 50.0
    assert res.degree == 128
    assert res.is_nonsingular is True
    assert res.nilpotent_degree == 0
    assert res.max_preperiod == 0
    assert res.has_zero_attractor is False
    assert res.is_irreducible is True
    assert res.is_primitive is True
    assert res.max_cycle_period == (1 << 128) - 1
    assert res.min_nontrivial_cycle_period == (1 << 128) - 1
    assert res.weak_subspaces == ()
    assert res.factors == ((res.feedback, 1),)


def test_audit_polynomial_mersenne_127_under_50ms() -> None:
    """127-bit Mersenne primitive trinomial x^127 + x + 1."""
    t0 = time.perf_counter()
    res = audit_polynomial("x^127 + x + 1")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert elapsed_ms < 50.0
    assert res.degree == 127
    assert res.is_nonsingular is True
    assert res.is_irreducible is True
    assert res.is_primitive is True
    assert res.max_cycle_period == (1 << 127) - 1
    assert res.min_nontrivial_cycle_period == (1 << 127) - 1
    assert res.weak_subspaces == ()


def test_audit_polynomial_composite_weak_subspaces_galois_and_fibonacci() -> None:
    """Composite polynomial (x^3 + x + 1)(x^4 + x + 1) exposes exact weak subspaces."""
    f = mul(parse_poly("x^3 + x + 1"), parse_poly("x^4 + x + 1"))

    t0 = time.perf_counter()
    gal = audit_polynomial(f, mode="galois")
    fib = audit_polynomial(f, mode="fibonacci")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert elapsed_ms < 50.0
    for mode_name, rep in (("galois", gal), ("fibonacci", fib)):
        assert rep.degree == 7
        assert rep.is_nonsingular is True
        assert rep.is_irreducible is False
        assert rep.is_primitive is False
        assert rep.max_cycle_period == 105
        assert rep.min_nontrivial_cycle_period == 7
        assert len(rep.weak_subspaces) == 2
        assert [ws.orbit_period for ws in rep.weak_subspaces] == [7, 15]
        assert [ws.dimension for ws in rep.weak_subspaces] == [3, 4]

        for ws in rep.weak_subspaces:
            assert 0 < ws.sample_state < (1 << rep.degree)
            traj = _simulate_trajectory(
                ws.sample_state,
                ws.orbit_period + 1,
                f,
                mode=mode_name,
            )
            assert traj[-1] == ws.sample_state
            assert len(set(traj[:-1])) == ws.orbit_period


def test_audit_polynomial_singular_under_50ms() -> None:
    """Singular f(x) = x^3 * (x^4 + x + 1)^2 with nilpotent transient and weak subspace."""
    g = parse_poly("x^4 + x + 1")
    f = mul(parse_poly("x^3"), mul(g, g))

    t0 = time.perf_counter()
    res = audit_polynomial(f)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert elapsed_ms < 50.0
    assert res.degree == 11
    assert res.is_nonsingular is False
    assert res.nilpotent_degree == 3
    assert res.max_preperiod == 3
    assert res.has_zero_attractor is True
    assert res.is_irreducible is False
    assert res.is_primitive is False
    assert res.max_cycle_period == 30
    assert res.min_nontrivial_cycle_period == 15
    assert len(res.weak_subspaces) == 1
    ws = res.weak_subspaces[0]
    assert ws.factor_modulus == g
    assert ws.dimension == 4
    assert ws.orbit_period == 15


def test_validation_errors() -> None:
    with pytest.raises(ValueError, match="degree >= 1"):
        audit_polynomial(1)
    with pytest.raises(ValueError, match="non-zero"):
        audit_polynomial("x^4 + x + 1", step_poly=0)
    with pytest.raises(ValueError, match="fibonacci mode requires"):
        audit_polynomial("x^4 + x + 1", step_poly="x^2", mode="fibonacci")

    dup_spec = ScheduleSpec.create(
        "x^4 + x + 1",
        [StreamSpec("s0", 1, 10), StreamSpec("s0", 2, 10)],
    )
    with pytest.raises(ValueError, match="duplicate stream name"):
        audit_schedule(dup_spec)

    oob_spec = ScheduleSpec.create("x^4 + x + 1", [StreamSpec("s0", 16, 10)])
    with pytest.raises(ValueError, match="seed must lie"):
        audit_schedule(oob_spec)


# 2. All Verdicts, Obstruction Types, Modes, and Certificate Verification


def test_steady_orbit_collision_and_window_free_certified() -> None:
    """STEADY_ORBIT both with in-window collisions and window-free separation."""
    f = parse_poly("x^8 + x^4 + x^3 + x^2 + 1")  # primitive degree-8, period 255
    s0 = 1
    s_near = powmod(2, 20, f)  # offset +20 from s0
    s_far = powmod(2, 120, f)  # offset +120 from s0 (no collision in [0, 50) x [0, 50))

    spec = ScheduleSpec.create(
        f,
        [
            StreamSpec("a", s0, 50),
            StreamSpec("b_near", s_near, 50),
            StreamSpec("c_far", s_far, 50),
        ],
    )
    report = audit_schedule(spec)
    assert report.certificate is not None
    assert verify_certificate(spec, report, report.certificate) == []

    pair_ab = report.pairs[0]
    assert pair_ab.status == "COLLISION"
    assert pair_ab.same_steady_orbit is True
    assert pair_ab.steady_phase_offset == 20
    assert pair_ab.shared_steady_period == 255
    assert pair_ab.earliest_reuse == (20, 0)
    assert pair_ab.earliest_reuse_horizon == 20
    assert pair_ab.lexicographical_first == (20, 0)
    assert pair_ab.window_collision_count == 30
    assert pair_ab.obstruction is None

    pair_ac = report.pairs[1]
    assert pair_ac.status == "WINDOW_FREE"
    assert pair_ac.same_steady_orbit is True
    assert pair_ac.steady_phase_offset == 120
    assert pair_ac.shared_steady_period == 255
    assert pair_ac.earliest_reuse is None
    assert pair_ac.window_collision_count == 0
    assert pair_ac.obstruction is None


def test_obstruction_valuation_mismatch_certified() -> None:
    """VALUATION_MISMATCH on f(x) = (x^2 + x + 1)^2."""
    g = parse_poly("x^2 + x + 1")
    f = mul(g, g)
    spec = ScheduleSpec.create(
        f,
        [
            StreamSpec("unit_stream", 1, 20),
            StreamSpec("subspace_stream", g, 20),
        ],
    )
    report = audit_schedule(spec)
    assert report.certificate is not None
    assert verify_certificate(spec, report, report.certificate) == []

    assert report.streams[0].cycle_period == 6
    assert report.streams[1].cycle_period == 3
    pair = report.pairs[0]
    assert pair.status == "DISJOINT"
    assert pair.same_steady_orbit is False
    assert pair.obstruction == "VALUATION_MISMATCH"
    assert report.certificate.pairs[0].verdict == "VALUATION_MISMATCH"


def test_obstruction_coset_disjoint_certified() -> None:
    """COSET_DISJOINT on irreducible non-primitive x^4 + x^3 + x^2 + x + 1 (order 5 < 15)."""
    f = parse_poly("x^4 + x^3 + x^2 + x + 1")
    spec = ScheduleSpec.create(
        f,
        [
            StreamSpec("coset_1", 1, 30),
            StreamSpec("coset_2", parse_poly("x + 1"), 30),
        ],
    )
    report = audit_schedule(spec)
    assert report.certificate is not None
    assert verify_certificate(spec, report, report.certificate) == []

    pair = report.pairs[0]
    assert pair.status == "DISJOINT"
    assert pair.same_steady_orbit is False
    assert pair.obstruction == "COSET_DISJOINT"
    assert report.certificate.pairs[0].verdict == "COSET_DISJOINT"
    assert report.certificate.pairs[0].order_mod_g == 5


def test_obstruction_lift_and_general_multiplier_frobenius_stabilization() -> None:
    """LIFT_OBSTRUCTION under A(x) = x (T = 6) and A(x) = x^2 + 1 (T = 3) on (x^2 + x + 1)^2."""
    g = parse_poly("x^2 + x + 1")
    f = mul(g, g)

    # 1. Standard multiplier A(x) = x: ord_g(x) = 3, ord_{g^2}(x) = 6 (2 lift candidates fail)
    spec_x = ScheduleSpec.create(
        f,
        [
            StreamSpec("s_a", 1, 25),
            StreamSpec("s_b", 1 ^ g, 25),  # 1 + (x^2 + x + 1) = x^2 + x
        ],
        step_poly="x",
    )
    rep_x = audit_schedule(spec_x)
    assert rep_x.certificate is not None
    assert verify_certificate(spec_x, rep_x, rep_x.certificate) == []
    assert rep_x.pairs[0].status == "DISJOINT"
    assert rep_x.pairs[0].obstruction == "LIFT_OBSTRUCTION"
    assert rep_x.certificate.pairs[0].order_mod_g == 3
    assert rep_x.certificate.pairs[0].order_mod_level == 6

    # 2. General multiplier A(x) = x^2 + 1: A'(x) = 0 -> ord_{g^2}(A) == ord_g(A) == 3.
    # Also include a third stream on the same orbit (A * 1 = x^2 + 1) to test STEADY_ORBIT.
    spec_gen = ScheduleSpec.create(
        f,
        [
            StreamSpec("s_a", 1, 10),
            StreamSpec("s_b", 1 ^ g, 10),
            StreamSpec("s_c", parse_poly("x^2 + 1"), 10),
        ],
        step_poly="x^2 + 1",
    )
    rep_gen = audit_schedule(spec_gen)
    assert rep_gen.certificate is not None
    assert verify_certificate(spec_gen, rep_gen, rep_gen.certificate) == []

    assert rep_gen.polynomial.max_cycle_period == 3
    pair_ab = rep_gen.pairs[0]
    assert pair_ab.status == "DISJOINT"
    assert pair_ab.obstruction == "LIFT_OBSTRUCTION"
    assert rep_gen.certificate.pairs[0].order_mod_g == 3
    assert rep_gen.certificate.pairs[0].order_mod_level == 3

    pair_ac = rep_gen.pairs[1]
    assert pair_ac.status == "COLLISION"
    assert pair_ac.same_steady_orbit is True
    assert pair_ac.steady_phase_offset == 1
    assert pair_ac.shared_steady_period == 3


def test_obstruction_crt_inconsistent_certified() -> None:
    """CRT_INCONSISTENT on (x^2 + x + 1)(x^4 + x + 1) where gcd(3, 15) = 3."""
    f = mul(parse_poly("x^2 + x + 1"), parse_poly("x^4 + x + 1"))
    spec = ScheduleSpec.create(
        f,
        [
            StreamSpec("s0", 1, 60),
            StreamSpec("s1", parse_poly("x + 1"), 60),  # d=2 (mod 3) vs d=4 (mod 15)
        ],
    )
    report = audit_schedule(spec)
    assert report.certificate is not None
    assert verify_certificate(spec, report, report.certificate) == []

    pair = report.pairs[0]
    assert pair.status == "DISJOINT"
    assert pair.same_steady_orbit is False
    assert pair.obstruction == "CRT_INCONSISTENT"
    assert report.certificate.pairs[0].verdict == "CRT_INCONSISTENT"


def test_singular_transient_and_shifted_steady_collisions_vs_oracle() -> None:
    """Singular f(0) = 0 schedule with collapses, transient collisions, and mu_a != mu_b shifts."""
    g = parse_poly("x^4 + x + 1")  # period 15
    x3 = parse_poly("x^3")
    f = mul(x3, g)  # degree 7, max_preperiod 3, steady period 15

    # Construct streams with distinct preperiods (mu = 3, 1, 0, and collapsing stream):
    # - s_mu3: seed = 1 (val_x = 0 -> mu = 3; steady entry at t=3 is x^3 mod f)
    # - s_transient_and_steady: seed = x^2 (val_x = 2 -> mu = 1; collides at transient (2, 0)
    #   AND steady (3, 1), etc.)
    # - s_steady_only_mu0: seed = powmod(2, 6, f) (val_x >= 3 -> mu = 0; steady entry is x^6 mod f,
    #   which is offset d0 = 3 ahead of s_mu3's steady entry x^3! Unshifted (3, 0) vs (0, 12):
    #   shifted candidates are (3 + 3, 0) = (6, 0) [max=6] vs (3, 12) [max=12];
    #   Now also test d0 = 11 where unshifted (11, 0) [max=11] loses to (0, 4) [max=4],
    #   AND test mu_a = 10 > P on higher power!)
    s_collapse = g  # divisible by unit factor g, nonzero -> collapses to 0 in 3 steps.
    s_steady_d3 = powmod(2, 6, f)

    spec = ScheduleSpec.create(
        f,
        [
            StreamSpec("mu3", 1, 25),
            StreamSpec("mu1_merge", parse_poly("x^2"), 25),
            StreamSpec("mu0_shift", s_steady_d3, 25),
            StreamSpec("collapser", s_collapse, 10),
        ],
    )
    report = audit_schedule(spec)
    assert report.certificate is not None
    assert verify_certificate(spec, report, report.certificate) == []

    # Check collapser stream
    col_aud = report.streams[3]
    assert col_aud.preperiod == 3
    assert col_aud.cycle_period == 1
    assert col_aud.collapses_to_zero is True
    assert col_aud.first_self_reuse == (3, 4)

    # Verify every stream and every pair against literal brute-force trajectory oracle
    trajs = {s.name: _simulate_trajectory(s.seed, s.max_blocks, f) for s in spec.streams}
    for s_aud in report.streams:
        assert s_aud.first_self_reuse == _oracle_first_self_reuse(trajs[s_aud.name])

    for p_aud in report.pairs:
        exp_e, exp_h, exp_l, exp_c = _oracle_pair_metrics(
            trajs[p_aud.stream_a],
            trajs[p_aud.stream_b],
        )
        assert p_aud.earliest_reuse == exp_e
        assert p_aud.earliest_reuse_horizon == exp_h
        assert p_aud.lexicographical_first == exp_l
        assert p_aud.window_collision_count == exp_c


def test_asymmetric_preperiod_horizon_flip_vs_oracle() -> None:
    """Case where mu_a >> mu_b flips which steady diagonal minimizes max(i, j)."""
    # f = x^10 * (x^3 + x + 1): nilpotent preperiod up to 10, steady period P = 7.
    # For mu_a = 10, mu_b = 0, P = 7, d0 = 3:
    # Unshifted earliest on [0, 20)^2 would be (3, 0) [max=3 < max(0, 4)=4].
    # Shifted by (10, 0): (13, 0) has horizon 13, whereas (10, 4) has horizon 10 < 13.
    f = mul(1 << 10, parse_poly("x^3 + x + 1"))
    sa = 1  # val_x = 0 -> mu_a = 10; steady state at i=10 is x^10 mod f
    sb = powmod(2, 13, f)  # val_x >= 10 -> mu_b = 0; steady state is x^13 mod f -> d0 = 3

    spec = ScheduleSpec.create(
        f,
        [
            StreamSpec("slow_transient", sa, 30),
            StreamSpec("immediate_steady", sb, 30),
        ],
    )
    report = audit_schedule(spec)
    assert report.certificate is not None
    assert verify_certificate(spec, report, report.certificate) == []

    pair = report.pairs[0]
    assert pair.steady_phase_offset == 3
    assert pair.earliest_reuse == (10, 4)
    assert pair.earliest_reuse_horizon == 10
    assert pair.lexicographical_first == (10, 4)

    traj_a = _simulate_trajectory(sa, 30, f)
    traj_b = _simulate_trajectory(sb, 30, f)
    assert (
        pair.earliest_reuse,
        pair.earliest_reuse_horizon,
        pair.lexicographical_first,
        pair.window_collision_count,
    ) == _oracle_pair_metrics(traj_a, traj_b)


def test_fibonacci_mode_matches_literal_fibonacci_step_oracle() -> None:
    """Fibonacci mode on singular composite f(x) = x^2 * (x^2 + x + 1) * (x^3 + x + 1)."""
    f = mul(parse_poly("x^2"), mul(parse_poly("x^2 + x + 1"), parse_poly("x^3 + x + 1")))
    spec = ScheduleSpec.create(
        f,
        [
            StreamSpec("fib_0", 0, 15),
            StreamSpec("fib_1", 1, 35),
            StreamSpec("fib_2", 0b0101101, 35),
            StreamSpec("fib_3", fibonacci_step(fibonacci_step(1, f), f), 35),
            StreamSpec("fib_sub", 0b0010110, 35),
        ],
        mode="fibonacci",
    )
    report = audit_schedule(spec)
    assert report.certificate is not None
    assert verify_certificate(spec, report, report.certificate) == []

    trajs = {
        s.name: _simulate_trajectory(s.seed, s.max_blocks, f, mode="fibonacci")
        for s in spec.streams
    }
    for s_aud in report.streams:
        assert s_aud.first_self_reuse == _oracle_first_self_reuse(trajs[s_aud.name])

    for p_aud in report.pairs:
        exp_e, exp_h, exp_l, exp_c = _oracle_pair_metrics(
            trajs[p_aud.stream_a],
            trajs[p_aud.stream_b],
        )
        assert p_aud.earliest_reuse == exp_e
        assert p_aud.earliest_reuse_horizon == exp_h
        assert p_aud.lexicographical_first == exp_l
        assert p_aud.window_collision_count == exp_c


def test_budget_exceeded_and_small_window_bsgs_recovery() -> None:
    """Test small-window BSGS recovery vs BUDGET_EXCEEDED under tight max_prime."""
    # XTS-AES 128-bit has prime factor 67280421310721 > default max_prime (2^38).
    xts_f = parse_poly("x^128 + x^7 + x^2 + x + 1")

    # 1. Nearby phase shift (offset 250) within window 1000 is recovered exactly by windowed BSGS.
    s_base = 0x123456789ABCDEF0123456789ABCDEF1
    s_shifted = powmod(2, 250, xts_f)
    s_shifted = mulmod(s_base, s_shifted, xts_f)
    spec_hit = ScheduleSpec.create(
        xts_f,
        [StreamSpec("tweak_a", s_base, 1000), StreamSpec("tweak_b", s_shifted, 1000)],
    )
    rep_hit = audit_schedule(spec_hit)
    assert rep_hit.certificate is not None
    assert verify_certificate(spec_hit, rep_hit, rep_hit.certificate) == []
    assert rep_hit.pairs[0].status == "COLLISION"
    assert rep_hit.pairs[0].steady_phase_offset == 250

    # 2. Far phase shift (offset 2^80) exceeds max_prime with no window hit -> BUDGET_EXCEEDED
    s_far = mulmod(s_base, powmod(2, 1 << 80, xts_f), xts_f)
    spec_budget = ScheduleSpec.create(
        xts_f,
        [StreamSpec("tweak_a", s_base, 500), StreamSpec("tweak_far", s_far, 500)],
    )
    rep_budget = audit_schedule(spec_budget)
    assert rep_budget.certificate is not None
    assert rep_budget.pairs[0].status == "BUDGET_EXCEEDED"
    assert rep_budget.certificate.pairs[0].window_verified_free is True

    errs_strict = verify_certificate(spec_budget, rep_budget, rep_budget.certificate)
    assert any("DLog prime subgroup exceeded max_prime budget" in e for e in errs_strict)
    assert (
        verify_certificate(
            spec_budget,
            rep_budget,
            rep_budget.certificate,
            allow_budget_exceeded=True,
        )
        == []
    )

    # BUDGET_EXCEEDED binding checks: invalid budget_prime or mismatched report metrics fail
    bad_bp_cert = replace(
        rep_budget.certificate,
        pairs=(replace(rep_budget.certificate.pairs[0], budget_prime=1),),
    )
    assert (
        verify_certificate(
            spec_budget,
            replace(rep_budget, certificate=bad_bp_cert),
            bad_bp_cert,
            allow_budget_exceeded=True,
        )
        != []
    )
    bad_cnt_rep = replace(
        rep_budget,
        pairs=(replace(rep_budget.pairs[0], window_collision_count=1),),
    )
    assert (
        verify_certificate(
            spec_budget,
            bad_cnt_rep,
            rep_budget.certificate,
            allow_budget_exceeded=True,
        )
        != []
    )


def test_serialization_roundtrip() -> None:
    """Verify JSON round-trip of report, spec, and AuditCertificate."""
    f = mul(parse_poly("x^2"), mul(parse_poly("x^2 + x + 1"), parse_poly("x^4 + x + 1")))
    spec = ScheduleSpec.create(
        f,
        [
            StreamSpec("a", 1, 20),
            StreamSpec("b", 4, 20),
            StreamSpec("c", parse_poly("x^2 + x"), 20),
        ],
    )
    report = audit_schedule(spec)
    assert report.certificate is not None

    spec_json = json.loads(json.dumps(spec.to_dict()))
    assert spec_json["mode"] == "galois"
    assert len(spec_json["streams"]) == 3
    assert ScheduleSpec.from_dict(spec_json) == spec

    rep_json = json.loads(json.dumps(report.to_dict()))
    cert_reloaded = AuditCertificate.from_dict(rep_json["certificate"])
    rep_reloaded = AuditReport.from_dict(rep_json)
    assert cert_reloaded == report.certificate
    assert rep_reloaded == report
    assert verify_certificate(spec, rep_reloaded, cert_reloaded) == []

    rep_no_cert = audit_schedule(spec, include_certificate=False)
    assert rep_no_cert.certificate is None
    assert rep_no_cert.to_dict()["certificate"] is None
    assert AuditReport.from_dict(rep_no_cert.to_dict()) == rep_no_cert


# 3. Certificate & Report Mutation Detection


def test_mutation_detection_polynomial_and_streams() -> None:
    """Perturbing any polynomial, factor, stream period, pre-period, or self-reuse fails."""
    g = parse_poly("x^4 + x + 1")
    f = mul(parse_poly("x^3"), g)
    spec = ScheduleSpec.create(
        f,
        [
            StreamSpec("s0", 1, 25),  # mu=3, P=15, first_self_reuse=(3, 18)
            StreamSpec("s1", g, 10),  # collapses to 0: mu=3, P=1, first_self_reuse=(3, 4)
        ],
    )
    report = audit_schedule(spec)
    assert report.certificate is not None
    cert = report.certificate
    assert verify_certificate(spec, report, cert) == []

    # Certificate-level mutations
    bad_certs = [
        replace(cert, version=99),
        replace(cert, feedback=f ^ 1),
        replace(cert, step_poly=3),
        replace(cert, known_primes=(*cert.known_primes, 15)),  # composite in known_primes.
        replace(cert, factors=((f, 1),)),  # reducible factor claimed irreducible.
        replace(cert, unit_modulus=1, nilpotent_modulus=f),
        replace(
            cert,
            streams=(replace(cert.streams[0], galois_seed=3), cert.streams[1]),
        ),
        replace(
            cert,
            streams=(replace(cert.streams[0], preperiod=4), cert.streams[1]),  # non-minimal mu
        ),
        replace(
            cert,
            streams=(replace(cert.streams[0], preperiod=2), cert.streams[1]),  # too-small mu
        ),
        replace(
            cert,
            streams=(replace(cert.streams[0], period=30), cert.streams[1]),  # non-minimal period
        ),
        replace(
            cert,
            streams=(replace(cert.streams[0], period=5), cert.streams[1]),  # wrong period
        ),
    ]
    for mutated_cert in bad_certs:
        assert verify_certificate(spec, report, mutated_cert) != []

    # Report-level stream & polynomial mutations
    s0_rep, s1_rep = report.streams
    bad_reports: list[AuditReport] = [
        replace(report, polynomial=replace(report.polynomial, max_cycle_period=30)),
        replace(report, polynomial=replace(report.polynomial, max_preperiod=2)),
        replace(report, polynomial=replace(report.polynomial, is_nonsingular=True)),
        replace(report, streams=(replace(s0_rep, cycle_period=30), s1_rep)),
        replace(report, streams=(replace(s0_rep, preperiod=2), s1_rep)),
        replace(report, streams=(replace(s0_rep, first_self_reuse=(3, 19)), s1_rep)),
        replace(report, streams=(replace(s0_rep, first_self_reuse=None), s1_rep)),
        replace(report, streams=(replace(s0_rep, has_window_reuse=False), s1_rep)),
        replace(report, streams=(s0_rep, replace(s1_rep, collapses_to_zero=False))),
    ]
    for mutated_rep in bad_reports:
        assert verify_certificate(spec, mutated_rep, cert) != []


def test_mutation_detection_pair_collisions_and_obstructions() -> None:
    """Perturbing any pair collision coordinate, count, or obstruction witness fails."""
    # 1. STEADY_ORBIT collision & transient collision perturbations
    f_sing = mul(parse_poly("x^2"), parse_poly("x^3 + x + 1"))
    spec_col = ScheduleSpec.create(
        f_sing,
        [StreamSpec("a", 1, 20), StreamSpec("b", 2, 20)],  # transient hit at (1, 0) + steady hits
    )
    rep_col = audit_schedule(spec_col)
    assert rep_col.certificate is not None
    cert_col = rep_col.certificate
    assert verify_certificate(spec_col, rep_col, cert_col) == []

    p_rep = rep_col.pairs[0]
    p_cert = cert_col.pairs[0]
    assert p_rep.earliest_reuse is not None

    for bad_pair_rep in (
        replace(p_rep, status="WINDOW_FREE"),
        replace(p_rep, steady_phase_offset=(p_rep.steady_phase_offset or 0) + 1),
        replace(p_rep, earliest_reuse=(p_rep.earliest_reuse[0] + 1, p_rep.earliest_reuse[1])),
        replace(p_rep, earliest_reuse_horizon=(p_rep.earliest_reuse_horizon or 0) + 1),
        replace(p_rep, lexicographical_first=(2, 1)),
        replace(p_rep, window_collision_count=p_rep.window_collision_count + 1),
        replace(p_rep, same_steady_orbit=False),
    ):
        assert verify_certificate(spec_col, replace(rep_col, pairs=(bad_pair_rep,)), cert_col) != []

    for bad_pair_cert in (
        replace(p_cert, transient_collisions=()),
        replace(p_cert, steady_offset=((p_cert.steady_offset or 0) + 1) % 7),
        replace(p_cert, steady_period=14),
    ):
        assert (
            verify_certificate(spec_col, rep_col, replace(cert_col, pairs=(bad_pair_cert,))) != []
        )

    # 2. VALUATION_MISMATCH witness perturbation
    g2 = parse_poly("x^2 + x + 1")
    spec_val = ScheduleSpec.create(mul(g2, g2), [StreamSpec("a", 1, 10), StreamSpec("b", g2, 10)])
    rep_val = audit_schedule(spec_val)
    assert rep_val.certificate is not None
    c_val = rep_val.certificate
    pc_val = c_val.pairs[0]
    assert (
        verify_certificate(spec_val, rep_val, replace(c_val, pairs=(replace(pc_val, val_a=1),)))
        != []
    )
    assert (
        verify_certificate(
            spec_val, rep_val, replace(c_val, pairs=(replace(pc_val, factor_poly=3),))
        )
        != []
    )

    # 3. COSET_DISJOINT witness perturbation
    spec_cos = ScheduleSpec.create(
        "x^4 + x^3 + x^2 + x + 1",
        [StreamSpec("a", 1, 10), StreamSpec("b", 3, 10)],
    )
    rep_cos = audit_schedule(spec_cos)
    assert rep_cos.certificate is not None
    c_cos = rep_cos.certificate
    pc_cos = c_cos.pairs[0]
    assert (
        verify_certificate(
            spec_cos, rep_cos, replace(c_cos, pairs=(replace(pc_cos, order_mod_g=15),))
        )
        != []
    )
    assert (
        verify_certificate(
            spec_cos, rep_cos, replace(c_cos, pairs=(replace(pc_cos, order_mod_g=1),))
        )
        != []
    )

    # 4. LIFT_OBSTRUCTION witness perturbation
    spec_lift = ScheduleSpec.create(
        mul(g2, g2),
        [StreamSpec("a", 1, 10), StreamSpec("b", 1 ^ g2, 10)],
    )
    rep_lift = audit_schedule(spec_lift)
    assert rep_lift.certificate is not None
    c_lift = rep_lift.certificate
    pc_lift = c_lift.pairs[0]
    for bad_lift in (
        replace(pc_lift, base_dlog=1),
        replace(pc_lift, lift_level=1),
        replace(pc_lift, order_mod_level=3),
    ):
        assert verify_certificate(spec_lift, rep_lift, replace(c_lift, pairs=(bad_lift,))) != []

    # Forged LIFT_OBSTRUCTION on a pair that actually lifts (1 and x^3 = 8 mod (x^2+x+1)^2)
    spec_lifts_ok = ScheduleSpec.create(
        mul(g2, g2),
        [StreamSpec("a", 1, 10), StreamSpec("b", 8, 10)],
    )
    rep_forged_lift = replace(
        rep_lift,
        streams=audit_schedule(spec_lifts_ok).streams,
    )
    c_forged_lift = replace(
        c_lift,
        streams=audit_schedule(spec_lifts_ok).certificate.streams,  # type: ignore[union-attr]
    )
    assert verify_certificate(spec_lifts_ok, rep_forged_lift, c_forged_lift) != []

    # 5. CRT_INCONSISTENT witness perturbation
    f_crt = mul(g2, parse_poly("x^4 + x + 1"))
    spec_crt = ScheduleSpec.create(f_crt, [StreamSpec("a", 1, 10), StreamSpec("b", 3, 10)])
    rep_crt = audit_schedule(spec_crt)
    assert rep_crt.certificate is not None
    c_crt = rep_crt.certificate
    pc_crt = c_crt.pairs[0]
    for bad_crt in (
        replace(pc_crt, crt_dlog_1=((pc_crt.crt_dlog_1 or 0) + 1) % 3),
        replace(pc_crt, crt_period_2=5),
        replace(pc_crt, crt_factor_2=pc_crt.crt_factor_1),
    ):
        assert verify_certificate(spec_crt, rep_crt, replace(c_crt, pairs=(bad_crt,))) != []


# 4. Lucas-Pratt Primality Forgery, Strict Deserialization, and Report Bindings


def test_pratt_certificate_forgeries_and_missing_cofactors_rejected() -> None:
    """Reject composite Pratt steps, bad p-1 products, bad roots, and missing dependencies."""
    # f = (x^2 + x + 1) * (x^4 + x + 1) -> orders 3 and 15 (primes 2, 3, 5; 17 etc. tested too)
    f = mul(parse_poly("x^2 + x + 1"), parse_poly("x^8 + x^4 + x^3 + x^2 + 1"))
    spec = ScheduleSpec.create(f, [StreamSpec("a", 1, 20), StreamSpec("b", 2, 20)])
    report = audit_schedule(spec)
    assert report.certificate is not None
    cert = report.certificate
    assert verify_certificate(spec, report, cert) == []
    assert len(cert.pratt_certificates) >= 3  # 3, 5, 17

    # 1. Composite p=561 (Carmichael number 3*11*17, 560 = 2^4 * 5 * 7)
    base_steps = cert.pratt_certificates
    with_7_11 = (
        *base_steps,
        (7, 3, ((2, 1), (3, 1))),
        (11, 2, ((2, 1), (5, 1))),
        (561, 2, ((2, 4), (5, 1), (7, 1))),
    )
    bad_comp = replace(cert, pratt_certificates=with_7_11)
    errs_comp = verify_certificate(spec, replace(report, certificate=bad_comp), bad_comp)
    assert any("pratt_certificates" in e for e in errs_comp)

    # 2. Wrong p - 1 product (17 - 1 = 16, claim 2^3 = 8 instead of 2^4 = 16)
    bad_prod_steps = (*base_steps, (17, 3, ((2, 3),)))
    bad_prod = replace(cert, pratt_certificates=bad_prod_steps)
    errs_prod = verify_certificate(spec, replace(report, certificate=bad_prod), bad_prod)
    assert any("product of q^e" in e or "does not equal" in e for e in errs_prod)

    # 3. Non-primitive-root witness a (for p = 17, a = 2 has order 8 != 16: 2^8 == 1 mod 17)
    bad_root_steps = tuple((17, 2, ((2, 4),)) if step[0] == 17 else step for step in base_steps)
    bad_root = replace(cert, pratt_certificates=bad_root_steps)
    errs_root = verify_certificate(spec, replace(report, certificate=bad_root), bad_root)
    assert any("full order" in e or "known_primes" in e for e in errs_root)

    # 4. Out-of-order topological dependencies: place (7, 3, ((2, 1), (3, 1))) BEFORE 3 is certified
    out_of_order_steps = ((7, 3, ((2, 1), (3, 1))), *base_steps)
    bad_topo = replace(cert, pratt_certificates=out_of_order_steps)
    errs_topo = verify_certificate(spec, replace(report, certificate=bad_topo), bad_topo)
    assert any("not yet certified" in e for e in errs_topo)

    # 5. Missing pratt_certificates for a prime in known_primes (and needed by integer order 255)
    without_17 = tuple(step for step in base_steps if step[0] != 17)
    bad_missing_kp = replace(cert, pratt_certificates=without_17)
    errs_missing_kp = verify_certificate(
        spec, replace(report, certificate=bad_missing_kp), bad_missing_kp
    )
    assert any("known_primes contains uncertified prime entry" in e for e in errs_missing_kp)

    # Also drop 17 from known_primes so only order factoring hits uncertified cofactor.
    bad_missing_cof = replace(
        cert,
        known_primes=tuple(p for p in cert.known_primes if p != 17),
        pratt_certificates=without_17,
    )
    errs_cof = verify_certificate(
        spec, replace(report, certificate=bad_missing_cof), bad_missing_cof
    )
    assert any("integer order has uncertified prime cofactor" in e for e in errs_cof)


def test_report_certificate_binding_canonical_factors_feedback_expr_and_max_degree() -> None:
    """Verify report.certificate == cert, feedback_expr, canonical factor order, and max_degree."""
    g2 = parse_poly("x^2 + x + 1")
    g3 = parse_poly("x^3 + x + 1")
    f = mul(g2, g3)
    spec = ScheduleSpec.create(f, [StreamSpec("a", 1, 12), StreamSpec("b", 2, 12)])
    report = audit_schedule(spec)
    assert report.certificate is not None
    cert = report.certificate

    # 1. report.certificate != cert (report carries a distinct certificate object)
    other_cert = replace(cert, known_primes=tuple(p for p in cert.known_primes if p != 2))
    errs_mismatch = verify_certificate(spec, replace(report, certificate=other_cert), cert)
    assert "report.certificate does not match supplied certificate" in errs_mismatch

    # 2. Wrong feedback_expr on report.polynomial
    bad_expr_rep = replace(
        report,
        polynomial=replace(report.polynomial, feedback_expr="x^5 + 1"),
    )
    errs_expr = verify_certificate(spec, bad_expr_rep, cert)
    assert any("feedback_expr" in e for e in errs_expr)

    # 3. Non-canonical factor ordering in cert.factors
    reversed_factors = tuple(reversed(cert.factors))
    assert reversed_factors != cert.factors
    bad_order_cert = replace(cert, factors=reversed_factors)
    errs_order = verify_certificate(
        spec, replace(report, certificate=bad_order_cert), bad_order_cert
    )
    assert any("canonical" in e for e in errs_order)

    # 4. max_degree DoS guard rejects deg(f) > max_degree and deg(step_poly) > max_degree
    errs_deg = verify_certificate(spec, report, cert, max_degree=4)
    assert any("exceeds max_degree=4" in e for e in errs_deg)

    spec_big_step = ScheduleSpec.create(f, [], step_poly="x^10 + 1")
    rep_big_step = audit_schedule(spec_big_step)
    assert rep_big_step.certificate is not None
    assert verify_certificate(spec_big_step, rep_big_step, rep_big_step.certificate) == []
    errs_step_deg = verify_certificate(
        spec_big_step, rep_big_step, rep_big_step.certificate, max_degree=8
    )
    assert any("step_poly degree 10 exceeds max_degree=8" in e for e in errs_step_deg)

    # 5. Defensive type guard: corrupted boolean where int belongs returns error list cleanly
    corrupted_cert = replace(cert, version=True)  # type: ignore[arg-type]
    errs_type = verify_certificate(spec, replace(report, certificate=None), corrupted_cert)
    assert errs_type != []


def test_strict_from_dict_rejects_coercion_and_supports_huge_hex_ints() -> None:
    """Reject bool/decimal-string/float coercion in from_dict and support >4300-digit hex ints."""
    spec = ScheduleSpec.create(
        "x^4 + x + 1",
        [StreamSpec("s0", 1, 10), StreamSpec("s1", 2, 10)],
    )
    report = audit_schedule(spec)
    assert report.certificate is not None

    # Coercive True / "123" / 1.5 rejected across dataclasses
    with pytest.raises(ValueError, match="bool"):
        StreamSpec.from_dict({"name": "s0", "seed": True, "max_blocks": 10})
    with pytest.raises(ValueError, match="hex string"):
        StreamSpec.from_dict({"name": "s0", "seed": "123", "max_blocks": 10})
    with pytest.raises(ValueError, match="int"):
        StreamSpec.from_dict({"name": "s0", "seed": 1.5, "max_blocks": 10})
    with pytest.raises(ValueError, match="string"):
        StreamSpec.from_dict({"name": 123, "seed": 1, "max_blocks": 10})
    with pytest.raises(ValueError, match="unknown key"):
        StreamSpec.from_dict({"name": "s0", "seed": 1, "max_blocks": 10, "extra": 0})

    cert_dict = report.certificate.to_dict()
    with pytest.raises(ValueError, match="bool"):
        AuditCertificate.from_dict({**cert_dict, "version": True})
    with pytest.raises(ValueError, match="hex string"):
        AuditCertificate.from_dict({**cert_dict, "version": "1"})
    with pytest.raises(ValueError, match="bool"):
        PairCertificate.from_dict({**cert_dict["pairs"][0], "window_verified_free": 1})

    poly_dict = report.polynomial.to_dict()
    with pytest.raises(ValueError, match="bool"):
        PolynomialAudit.from_dict({**poly_dict, "is_primitive": 1})
    with pytest.raises(ValueError, match="hex string"):
        WeakSubspaceInfo.from_dict(
            {"factor_modulus": "7", "dimension": 2, "orbit_period": 3, "sample_state": 1}
        )
    with pytest.raises(ValueError, match="bool"):
        StreamAudit.from_dict({**report.streams[0].to_dict(), "has_window_reuse": "false"})
    with pytest.raises(ValueError, match="hex string"):
        PairAudit.from_dict({**report.pairs[0].to_dict(), "window_collision_count": "5"})

    # >15,000-bit (>4,500 decimal digits) big integer round-trips via hex without hitting
    # Python's 4300-digit int_max_str_digits decimal guard.
    huge_int = (1 << 15000) | 0xCAFEBABE
    sc_huge = StreamCertificate(name="huge", galois_seed=huge_int, preperiod=0, period=huge_int)
    sc_json_str = json.dumps(sc_huge.to_dict())
    sc_parsed = json.loads(sc_json_str)
    assert isinstance(sc_parsed["galois_seed"], str)
    assert sc_parsed["galois_seed"].startswith("0x")
    assert StreamCertificate.from_dict(sc_parsed) == sc_huge

    # clear_caches() executes cleanly and preserves deterministic results
    clear_caches()
    assert audit_schedule(spec) == report

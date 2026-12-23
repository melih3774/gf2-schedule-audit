"""High-level polynomial and multi-stream schedule auditor over GF(2)[x].

Decomposes arbitrary feedback polynomials (including reducible, repeated-root, and singular
``f(0) = 0`` polynomials under general step multipliers ``A(x)`` and Galois/Fibonacci modes)
into nilpotent transient components and invertible cyclic components, producing exact collision
metrics and proof-carrying certificates.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from . import dlog_crt as _dlog_crt_mod
from . import factor as _factor_mod
from . import int_factor as _int_factor_mod
from .cert import (
    CERT_VERSION,
    AuditCertificate,
    PairCertificate,
    StreamCertificate,
)
from .dlog_crt import (
    ComponentObstruction,
    DLogBudgetExceeded,
    crt_system,
    multiplicative_order_irreducible,
    multiplicative_order_prime_power,
    poly_power,
    poly_valuation,
    solve_prime_power_dlog,
    window_collision_metrics,
    windowed_bsgs_min_exponent,
)
from .factor import factor_poly, is_irreducible, is_primitive
from .gf2_poly import (
    GF2Modulus,
    X,
    deg,
    divmod_poly,
    exact_div,
    fibonacci_to_galois_state,
    format_poly,
    galois_to_fibonacci_state,
    mod,
    mul,
    mulmod,
    parse_poly,
    powmod,
)
from .int_factor import generate_pratt_certificates, mersenne_order_factors, prime_divisors

ScheduleMode = Literal["galois", "fibonacci"]
PairStatus = Literal["COLLISION", "WINDOW_FREE", "DISJOINT", "BUDGET_EXCEEDED"]


@dataclass(frozen=True, slots=True)
class StreamSpec:
    """Specification of a single LFSR tweak or masking stream."""

    name: str
    seed: int
    max_blocks: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize stream specification to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "seed": _encode_json_int(self.seed),
            "max_blocks": _encode_json_int(self.max_blocks),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StreamSpec:
        """Strictly deserialize a :class:`StreamSpec` from a mapping."""
        mapping = _expect_mapping(data, "StreamSpec")
        _check_keys(mapping, _STREAM_SPEC_KEYS, frozenset(), "StreamSpec")
        name = _expect_str(mapping["name"], "StreamSpec.name")
        if not name:
            raise ValueError("StreamSpec.name must be non-empty")
        seed = _expect_int(mapping["seed"], "StreamSpec.seed")
        if seed < 0:
            raise ValueError("StreamSpec.seed must be non-negative")
        max_blocks = _expect_int(mapping["max_blocks"], "StreamSpec.max_blocks")
        if max_blocks < 0:
            raise ValueError("StreamSpec.max_blocks must be non-negative")
        return cls(name=name, seed=seed, max_blocks=max_blocks)


@dataclass(frozen=True, slots=True)
class ScheduleSpec:
    """Specification of a polynomial schedule and its active streams."""

    feedback: int | str
    streams: tuple[StreamSpec, ...] = ()
    step_poly: int | str = 2
    mode: ScheduleMode = "galois"

    @classmethod
    def create(
        cls,
        feedback: int | str,
        streams: Sequence[StreamSpec] = (),
        *,
        step_poly: int | str = 2,
        mode: ScheduleMode = "galois",
    ) -> ScheduleSpec:
        """Construct a :class:`ScheduleSpec` from any sequence of :class:`StreamSpec`."""
        return cls(
            feedback=feedback,
            streams=tuple(streams),
            step_poly=step_poly,
            mode=mode,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize schedule specification to a JSON-compatible dictionary."""
        return {
            "feedback": _encode_poly_or_int(self.feedback),
            "streams": [s.to_dict() for s in self.streams],
            "step_poly": _encode_poly_or_int(self.step_poly),
            "mode": self.mode,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ScheduleSpec:
        """Strictly deserialize a :class:`ScheduleSpec` from a mapping."""
        mapping = _expect_mapping(data, "ScheduleSpec")
        _check_keys(mapping, _SCHED_SPEC_REQ_KEYS, _SCHED_SPEC_OPT_KEYS, "ScheduleSpec")
        feedback = _expect_poly_spec(mapping["feedback"], "ScheduleSpec.feedback")
        step_poly = _expect_poly_spec(mapping.get("step_poly", 2), "ScheduleSpec.step_poly")
        mode = _expect_mode(mapping.get("mode", "galois"), "ScheduleSpec.mode")
        raw_streams = _expect_seq(mapping.get("streams", ()), "ScheduleSpec.streams")
        streams = tuple(StreamSpec.from_dict(item) for item in raw_streams)
        return cls(
            feedback=feedback,
            streams=streams,
            step_poly=step_poly,
            mode=mode,
        )


@dataclass(frozen=True, slots=True)
class WeakSubspaceInfo:
    """Proper invariant subspace with strictly shorter cycle period than ``max_cycle_period``."""

    factor_modulus: int
    dimension: int
    orbit_period: int
    sample_state: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize weak subspace metadata to a JSON-compatible dictionary."""
        return {
            "factor_modulus": _encode_json_int(self.factor_modulus),
            "dimension": _encode_json_int(self.dimension),
            "orbit_period": _encode_json_int(self.orbit_period),
            "sample_state": _encode_json_int(self.sample_state),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WeakSubspaceInfo:
        """Strictly deserialize :class:`WeakSubspaceInfo` from a mapping."""
        mapping = _expect_mapping(data, "WeakSubspaceInfo")
        _check_keys(mapping, _WEAK_SUBSPACE_KEYS, frozenset(), "WeakSubspaceInfo")
        return cls(
            factor_modulus=_expect_int(
                mapping["factor_modulus"],
                "WeakSubspaceInfo.factor_modulus",
            ),
            dimension=_expect_int(mapping["dimension"], "WeakSubspaceInfo.dimension"),
            orbit_period=_expect_int(mapping["orbit_period"], "WeakSubspaceInfo.orbit_period"),
            sample_state=_expect_int(mapping["sample_state"], "WeakSubspaceInfo.sample_state"),
        )


@dataclass(frozen=True, slots=True)
class PolynomialAudit:
    """Algebraic decomposition and cycle-structure audit of a feedback polynomial."""

    feedback: int
    feedback_expr: str
    degree: int
    step_poly: int
    mode: ScheduleMode
    is_nonsingular: bool
    nilpotent_degree: int
    max_preperiod: int
    has_zero_attractor: bool
    is_irreducible: bool
    is_primitive: bool
    factors: tuple[tuple[int, int], ...]
    max_cycle_period: int
    min_nontrivial_cycle_period: int
    weak_subspaces: tuple[WeakSubspaceInfo, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize polynomial audit to a JSON-compatible dictionary."""
        return {
            "feedback": _encode_json_int(self.feedback),
            "feedback_expr": self.feedback_expr,
            "degree": _encode_json_int(self.degree),
            "step_poly": _encode_json_int(self.step_poly),
            "mode": self.mode,
            "is_nonsingular": self.is_nonsingular,
            "nilpotent_degree": _encode_json_int(self.nilpotent_degree),
            "max_preperiod": _encode_json_int(self.max_preperiod),
            "has_zero_attractor": self.has_zero_attractor,
            "is_irreducible": self.is_irreducible,
            "is_primitive": self.is_primitive,
            "factors": [[_encode_json_int(g), _encode_json_int(e)] for g, e in self.factors],
            "max_cycle_period": _encode_json_int(self.max_cycle_period),
            "min_nontrivial_cycle_period": _encode_json_int(self.min_nontrivial_cycle_period),
            "weak_subspaces": [ws.to_dict() for ws in self.weak_subspaces],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PolynomialAudit:
        """Strictly deserialize a :class:`PolynomialAudit` from a mapping."""
        mapping = _expect_mapping(data, "PolynomialAudit")
        _check_keys(mapping, _POLY_AUDIT_KEYS, frozenset(), "PolynomialAudit")
        raw_factors = _expect_seq(mapping["factors"], "PolynomialAudit.factors")
        factors = tuple(
            _expect_int_pair(item, f"PolynomialAudit.factors[{idx}]")
            for idx, item in enumerate(raw_factors)
        )
        raw_ws = _expect_seq(mapping["weak_subspaces"], "PolynomialAudit.weak_subspaces")
        weak_subspaces = tuple(WeakSubspaceInfo.from_dict(item) for item in raw_ws)
        return cls(
            feedback=_expect_int(mapping["feedback"], "PolynomialAudit.feedback"),
            feedback_expr=_expect_str(mapping["feedback_expr"], "PolynomialAudit.feedback_expr"),
            degree=_expect_int(mapping["degree"], "PolynomialAudit.degree"),
            step_poly=_expect_int(mapping["step_poly"], "PolynomialAudit.step_poly"),
            mode=_expect_mode(mapping["mode"], "PolynomialAudit.mode"),
            is_nonsingular=_expect_bool(
                mapping["is_nonsingular"],
                "PolynomialAudit.is_nonsingular",
            ),
            nilpotent_degree=_expect_int(
                mapping["nilpotent_degree"],
                "PolynomialAudit.nilpotent_degree",
            ),
            max_preperiod=_expect_int(mapping["max_preperiod"], "PolynomialAudit.max_preperiod"),
            has_zero_attractor=_expect_bool(
                mapping["has_zero_attractor"],
                "PolynomialAudit.has_zero_attractor",
            ),
            is_irreducible=_expect_bool(
                mapping["is_irreducible"],
                "PolynomialAudit.is_irreducible",
            ),
            is_primitive=_expect_bool(mapping["is_primitive"], "PolynomialAudit.is_primitive"),
            factors=factors,
            max_cycle_period=_expect_int(
                mapping["max_cycle_period"],
                "PolynomialAudit.max_cycle_period",
            ),
            min_nontrivial_cycle_period=_expect_int(
                mapping["min_nontrivial_cycle_period"],
                "PolynomialAudit.min_nontrivial_cycle_period",
            ),
            weak_subspaces=weak_subspaces,
        )


@dataclass(frozen=True, slots=True)
class StreamAudit:
    """Exact trajectory and self-reuse audit for a single stream."""

    name: str
    seed: int
    max_blocks: int
    preperiod: int
    cycle_period: int
    collapses_to_zero: bool
    first_self_reuse: tuple[int, int] | None
    has_window_reuse: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize stream audit to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "seed": _encode_json_int(self.seed),
            "max_blocks": _encode_json_int(self.max_blocks),
            "preperiod": _encode_json_int(self.preperiod),
            "cycle_period": _encode_json_int(self.cycle_period),
            "collapses_to_zero": self.collapses_to_zero,
            "first_self_reuse": (
                [
                    _encode_json_int(self.first_self_reuse[0]),
                    _encode_json_int(self.first_self_reuse[1]),
                ]
                if self.first_self_reuse is not None
                else None
            ),
            "has_window_reuse": self.has_window_reuse,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StreamAudit:
        """Strictly deserialize a :class:`StreamAudit` from a mapping."""
        mapping = _expect_mapping(data, "StreamAudit")
        _check_keys(mapping, _STREAM_AUDIT_KEYS, frozenset(), "StreamAudit")
        return cls(
            name=_expect_str(mapping["name"], "StreamAudit.name"),
            seed=_expect_int(mapping["seed"], "StreamAudit.seed"),
            max_blocks=_expect_int(mapping["max_blocks"], "StreamAudit.max_blocks"),
            preperiod=_expect_int(mapping["preperiod"], "StreamAudit.preperiod"),
            cycle_period=_expect_int(mapping["cycle_period"], "StreamAudit.cycle_period"),
            collapses_to_zero=_expect_bool(
                mapping["collapses_to_zero"],
                "StreamAudit.collapses_to_zero",
            ),
            first_self_reuse=_expect_opt_int_pair(
                mapping["first_self_reuse"],
                "StreamAudit.first_self_reuse",
            ),
            has_window_reuse=_expect_bool(
                mapping["has_window_reuse"],
                "StreamAudit.has_window_reuse",
            ),
        )


@dataclass(frozen=True, slots=True)
class PairAudit:
    """Exact two-stream collision and orbit-separation audit."""

    stream_a: str
    stream_b: str
    status: PairStatus
    same_steady_orbit: bool
    steady_phase_offset: int | None
    shared_steady_period: int | None
    earliest_reuse: tuple[int, int] | None
    earliest_reuse_horizon: int | None
    lexicographical_first: tuple[int, int] | None
    window_collision_count: int
    obstruction: str | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize pair audit to a JSON-compatible dictionary."""
        return {
            "stream_a": self.stream_a,
            "stream_b": self.stream_b,
            "status": self.status,
            "same_steady_orbit": self.same_steady_orbit,
            "steady_phase_offset": (
                _encode_json_int(self.steady_phase_offset)
                if self.steady_phase_offset is not None
                else None
            ),
            "shared_steady_period": (
                _encode_json_int(self.shared_steady_period)
                if self.shared_steady_period is not None
                else None
            ),
            "earliest_reuse": (
                [_encode_json_int(self.earliest_reuse[0]), _encode_json_int(self.earliest_reuse[1])]
                if self.earliest_reuse is not None
                else None
            ),
            "earliest_reuse_horizon": (
                _encode_json_int(self.earliest_reuse_horizon)
                if self.earliest_reuse_horizon is not None
                else None
            ),
            "lexicographical_first": (
                [
                    _encode_json_int(self.lexicographical_first[0]),
                    _encode_json_int(self.lexicographical_first[1]),
                ]
                if self.lexicographical_first is not None
                else None
            ),
            "window_collision_count": _encode_json_int(self.window_collision_count),
            "obstruction": self.obstruction,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PairAudit:
        """Strictly deserialize a :class:`PairAudit` from a mapping."""
        mapping = _expect_mapping(data, "PairAudit")
        _check_keys(mapping, _PAIR_AUDIT_KEYS, frozenset(), "PairAudit")
        status_raw = _expect_str(mapping["status"], "PairAudit.status")
        if status_raw not in _VALID_PAIR_STATUSES:
            raise ValueError(f"invalid PairAudit.status: {status_raw!r}")
        status: PairStatus = status_raw  # type: ignore[assignment]
        return cls(
            stream_a=_expect_str(mapping["stream_a"], "PairAudit.stream_a"),
            stream_b=_expect_str(mapping["stream_b"], "PairAudit.stream_b"),
            status=status,
            same_steady_orbit=_expect_bool(
                mapping["same_steady_orbit"],
                "PairAudit.same_steady_orbit",
            ),
            steady_phase_offset=_expect_opt_int(
                mapping["steady_phase_offset"],
                "PairAudit.steady_phase_offset",
            ),
            shared_steady_period=_expect_opt_int(
                mapping["shared_steady_period"],
                "PairAudit.shared_steady_period",
            ),
            earliest_reuse=_expect_opt_int_pair(
                mapping["earliest_reuse"],
                "PairAudit.earliest_reuse",
            ),
            earliest_reuse_horizon=_expect_opt_int(
                mapping["earliest_reuse_horizon"],
                "PairAudit.earliest_reuse_horizon",
            ),
            lexicographical_first=_expect_opt_int_pair(
                mapping["lexicographical_first"],
                "PairAudit.lexicographical_first",
            ),
            window_collision_count=_expect_int(
                mapping["window_collision_count"],
                "PairAudit.window_collision_count",
            ),
            obstruction=_expect_opt_str(mapping["obstruction"], "PairAudit.obstruction"),
        )


@dataclass(frozen=True, slots=True)
class AuditReport:
    """Full schedule audit report with optional proof-carrying certificate."""

    polynomial: PolynomialAudit
    streams: tuple[StreamAudit, ...]
    pairs: tuple[PairAudit, ...]
    certificate: AuditCertificate | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize complete audit report to a JSON-compatible dictionary."""
        return {
            "polynomial": self.polynomial.to_dict(),
            "streams": [s.to_dict() for s in self.streams],
            "pairs": [p.to_dict() for p in self.pairs],
            "certificate": self.certificate.to_dict() if self.certificate is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AuditReport:
        """Strictly deserialize an :class:`AuditReport` from a mapping."""
        mapping = _expect_mapping(data, "AuditReport")
        _check_keys(mapping, _AUDIT_REPORT_REQ_KEYS, _AUDIT_REPORT_OPT_KEYS, "AuditReport")
        raw_streams = _expect_seq(mapping["streams"], "AuditReport.streams")
        raw_pairs = _expect_seq(mapping["pairs"], "AuditReport.pairs")
        cert_raw = mapping.get("certificate")
        cert = None if cert_raw is None else AuditCertificate.from_dict(cert_raw)
        return cls(
            polynomial=PolynomialAudit.from_dict(mapping["polynomial"]),
            streams=tuple(StreamAudit.from_dict(item) for item in raw_streams),
            pairs=tuple(PairAudit.from_dict(item) for item in raw_pairs),
            certificate=cert,
        )


# Internal polynomial decomposition helpers


@dataclass(frozen=True, slots=True)
class _NilpotentComponent:
    g: int
    exp: int
    step_val: int


@dataclass(frozen=True, slots=True)
class _UnitComponent:
    g: int
    exp: int
    base_order: int
    full_order: int


@dataclass(frozen=True, slots=True)
class _PolyDecomposition:
    f: int
    width: int
    step_a: int
    mode: ScheduleMode
    factors: tuple[tuple[int, int], ...]
    nilp_components: tuple[_NilpotentComponent, ...]
    unit_components: tuple[_UnitComponent, ...]
    nilpotent_modulus: int
    unit_modulus: int
    audit: PolynomialAudit


def _exact_unbounded_valuation(poly: int, g: int) -> int:
    """Count exact powers of ``g`` dividing non-zero ``poly``."""
    v = 0
    cur = poly
    while True:
        q, r = divmod_poly(cur, g)
        if r != 0:
            return v
        cur = q
        v += 1


def _decompose_polynomial(
    feedback: int | str,
    *,
    step_poly: int | str = 2,
    mode: ScheduleMode = "galois",
) -> _PolyDecomposition:
    if mode not in ("galois", "fibonacci"):
        raise ValueError(f"mode must be 'galois' or 'fibonacci', got {mode!r}")

    f = parse_poly(feedback)
    w = deg(f)
    if w < 1:
        raise ValueError("feedback polynomial must have degree >= 1")

    step_a = parse_poly(step_poly)
    if step_a <= 0:
        raise ValueError("step_poly must be a non-zero polynomial")
    if mode == "fibonacci" and step_a != X:
        raise ValueError("fibonacci mode requires step_poly == x (2)")

    irred = is_irreducible(f)
    factors: tuple[tuple[int, int], ...] = ((f, 1),) if irred else tuple(factor_poly(f))

    nilp_list: list[_NilpotentComponent] = []
    unit_list: list[_UnitComponent] = []
    f_nilp = 1
    f_unit = 1

    for g_r, e_r in factors:
        ge = poly_power(g_r, e_r)
        if mod(step_a, g_r) == 0:
            v_a = _exact_unbounded_valuation(step_a, g_r)
            nilp_list.append(_NilpotentComponent(g=g_r, exp=e_r, step_val=v_a))
            f_nilp = mul(f_nilp, ge)
        else:
            o1 = multiplicative_order_irreducible(step_a, g_r)
            o_full = o1 if e_r == 1 else multiplicative_order_prime_power(step_a, g_r, e_r)
            unit_list.append(_UnitComponent(g=g_r, exp=e_r, base_order=o1, full_order=o_full))
            f_unit = mul(f_unit, ge)

    nonsingular = len(nilp_list) == 0
    nilp_deg = 0 if f_nilp == 1 else deg(f_nilp)
    max_pre = max(((nc.exp + nc.step_val - 1) // nc.step_val for nc in nilp_list), default=0)
    max_period = math.lcm(*(uc.full_order for uc in unit_list)) if unit_list else 1
    min_period = min((uc.base_order for uc in unit_list), default=1)

    if irred:
        prim = (nonsingular and max_period == ((1 << w) - 1)) if step_a == X else is_primitive(f)
    else:
        prim = False

    weak_map: dict[int, WeakSubspaceInfo] = {}
    for uc in unit_list:
        for k_lvl in range(1, uc.exp + 1):
            if k_lvl == 1:
                p_sub = uc.base_order
            elif k_lvl == uc.exp:
                p_sub = uc.full_order
            else:
                p_sub = multiplicative_order_prime_power(step_a, uc.g, k_lvl)
            if p_sub < max_period:
                h_mod = poly_power(uc.g, k_lvl)
                if h_mod not in weak_map:
                    sample_galois = exact_div(f, h_mod)
                    sample_state = (
                        sample_galois
                        if mode == "galois"
                        else galois_to_fibonacci_state(sample_galois, f)
                    )
                    weak_map[h_mod] = WeakSubspaceInfo(
                        factor_modulus=h_mod,
                        dimension=deg(h_mod),
                        orbit_period=p_sub,
                        sample_state=sample_state,
                    )

    weak_sorted = tuple(
        sorted(weak_map.values(), key=lambda ws: (ws.orbit_period, ws.factor_modulus))
    )

    poly_audit = PolynomialAudit(
        feedback=f,
        feedback_expr=format_poly(f),
        degree=w,
        step_poly=step_a,
        mode=mode,
        is_nonsingular=nonsingular,
        nilpotent_degree=nilp_deg,
        max_preperiod=max_pre,
        has_zero_attractor=nilp_deg > 0,
        is_irreducible=irred,
        is_primitive=prim,
        factors=factors,
        max_cycle_period=max_period,
        min_nontrivial_cycle_period=min_period,
        weak_subspaces=weak_sorted,
    )

    return _PolyDecomposition(
        f=f,
        width=w,
        step_a=step_a,
        mode=mode,
        factors=factors,
        nilp_components=tuple(nilp_list),
        unit_components=tuple(unit_list),
        nilpotent_modulus=f_nilp,
        unit_modulus=f_unit,
        audit=poly_audit,
    )


def _compute_transient_collisions(
    f: int,
    step_a: int,
    sa: int,
    sb: int,
    lim_a: int,
    lim_b: int,
) -> tuple[tuple[int, int], ...]:
    """Enumerate all collisions in the transient prefix box ``[0, lim_a) x [0, lim_b)``."""
    if lim_a <= 0 or lim_b <= 0:
        return ()
    b_states: dict[int, list[int]] = {}
    cur_b = sb
    for j in range(lim_b):
        b_states.setdefault(cur_b, []).append(j)
        if j + 1 < lim_b:
            cur_b = mulmod(step_a, cur_b, f)

    hits: list[tuple[int, int]] = []
    cur_a = sa
    for i in range(lim_a):
        for j in b_states.get(cur_a, ()):
            hits.append((i, j))
        if i + 1 < lim_a:
            cur_a = mulmod(step_a, cur_a, f)
    return tuple(hits)


def _merge_window_metrics(
    transient_collisions: tuple[tuple[int, int], ...],
    mu_a: int,
    mu_b: int,
    max_a: int,
    max_b: int,
    d0: int | None,
    period: int | None,
) -> tuple[tuple[int, int] | None, int | None, tuple[int, int] | None, int]:
    """Merge transient collisions with shifted steady-state window metrics."""
    candidates: list[tuple[int, int]] = list(transient_collisions)
    steady_count = 0

    if d0 is not None and period is not None:
        w_a = max(0, max_a - mu_a)
        w_b = max(0, max_b - mu_b)
        if w_a > 0 and w_b > 0:
            steady_metrics = window_collision_metrics(d0, period, w_a, w_b)
            steady_count = steady_metrics.collision_count
            if d0 < w_a:
                candidates.append((mu_a + d0, mu_b))
            j0 = (-d0) % period
            if j0 < w_b:
                candidates.append((mu_a, mu_b + j0))

    total_count = len(transient_collisions) + steady_count
    if total_count == 0 or not candidates:
        return None, None, None, 0

    earliest = min(candidates, key=lambda pair: (max(pair[0], pair[1]), pair[0], pair[1]))
    horizon = max(earliest[0], earliest[1])
    lex_first = min(candidates)
    return earliest, horizon, lex_first, total_count


# Public cache management and audit entry points


def clear_caches() -> None:
    """Clear all internal ``@lru_cache`` tables across arithmetic, factoring, and DLog modules."""
    GF2Modulus.of.cache_clear()
    _factor_mod._factor_poly_cached.cache_clear()
    _factor_mod._is_irreducible_cached.cache_clear()
    _dlog_crt_mod._bsgs_baby_table.cache_clear()
    _dlog_crt_mod._ph_subgroup_plan.cache_clear()
    _int_factor_mod._factor_int_cached.cache_clear()
    _int_factor_mod._mersenne_factors_cached.cache_clear()
    _int_factor_mod._pratt_witness_for_prime.cache_clear()


def audit_polynomial(
    feedback: int | str,
    *,
    step_poly: int | str = 2,
    mode: ScheduleMode = "galois",
) -> PolynomialAudit:
    """Audit the algebraic structure, periods, and weak subspaces of ``feedback``."""
    return _decompose_polynomial(feedback, step_poly=step_poly, mode=mode).audit


def audit_schedule(
    spec: ScheduleSpec,
    *,
    include_certificate: bool = True,
    bsgs_limit: int = 1 << 25,
    max_prime: int = 1 << 38,
    small_window_bsgs_limit: int = 1 << 22,
) -> AuditReport:
    """Audit all streams and stream pairs in ``spec`` and optionally emit a proof certificate."""
    decomp = _decompose_polynomial(
        spec.feedback,
        step_poly=spec.step_poly,
        mode=spec.mode,
    )
    f = decomp.f
    w = decomp.width
    step_a = decomp.step_a
    f_unit = decomp.unit_modulus
    state_limit = 1 << w

    seen_names: set[str] = set()
    galois_seeds: list[int] = []
    stream_audits: list[StreamAudit] = []
    stream_certs: list[StreamCertificate] = []

    for s_spec in spec.streams:
        if not isinstance(s_spec.name, str) or not s_spec.name:
            raise ValueError("stream name must be a non-empty string")
        if s_spec.name in seen_names:
            raise ValueError(f"duplicate stream name: {s_spec.name!r}")
        seen_names.add(s_spec.name)
        if (
            isinstance(s_spec.seed, bool)
            or not isinstance(s_spec.seed, int)
            or s_spec.seed < 0
            or s_spec.seed >= state_limit
        ):
            raise ValueError(f"stream {s_spec.name!r} seed must lie in [0, 2^{w})")
        if (
            isinstance(s_spec.max_blocks, bool)
            or not isinstance(s_spec.max_blocks, int)
            or s_spec.max_blocks < 0
        ):
            raise ValueError(f"stream {s_spec.name!r} max_blocks must be >= 0")

        s_galois = (
            s_spec.seed if spec.mode == "galois" else fibonacci_to_galois_state(s_spec.seed, f)
        )
        galois_seeds.append(s_galois)

        # Exact pre-period across nilpotent components
        mu = 0
        for nc in decomp.nilp_components:
            v_s, _ = poly_valuation(s_galois, nc.g, nc.exp)
            if v_s < nc.exp:
                steps_nc = (nc.exp - v_s + nc.step_val - 1) // nc.step_val
                if steps_nc > mu:
                    mu = steps_nc

        # Exact cycle period across unit components
        comp_periods: list[int] = []
        for uc in decomp.unit_components:
            v_u, _ = poly_valuation(s_galois, uc.g, uc.exp)
            if v_u < uc.exp:
                eff_exp = uc.exp - v_u
                if eff_exp == 1:
                    comp_periods.append(uc.base_order)
                elif eff_exp == uc.exp:
                    comp_periods.append(uc.full_order)
                else:
                    comp_periods.append(multiplicative_order_prime_power(step_a, uc.g, eff_exp))
        period = math.lcm(*comp_periods) if comp_periods else 1

        collapses = (s_spec.seed != 0) and (mod(s_galois, f_unit) == 0)
        first_reuse = (mu, mu + period) if (mu + period < s_spec.max_blocks) else None

        stream_audits.append(
            StreamAudit(
                name=s_spec.name,
                seed=s_spec.seed,
                max_blocks=s_spec.max_blocks,
                preperiod=mu,
                cycle_period=period,
                collapses_to_zero=collapses,
                first_self_reuse=first_reuse,
                has_window_reuse=first_reuse is not None,
            )
        )
        if include_certificate:
            stream_certs.append(
                StreamCertificate(
                    name=s_spec.name,
                    galois_seed=s_galois,
                    preperiod=mu,
                    period=period,
                )
            )

    # Steady-state entry points S'_i = A^{mu_i} * S_i mod f_unit
    steady_states: list[int] = []
    for idx, s_galois in enumerate(galois_seeds):
        if f_unit == 1:
            steady_states.append(0)
        else:
            mu_i = stream_audits[idx].preperiod
            steady_states.append(mod(mul(powmod(step_a, mu_i, f_unit), s_galois), f_unit))

    pair_audits: list[PairAudit] = []
    pair_certs: list[PairCertificate] = []
    n_streams = len(spec.streams)

    for ia in range(n_streams):
        for ib in range(ia + 1, n_streams):
            spec_a = spec.streams[ia]
            spec_b = spec.streams[ib]
            aud_a = stream_audits[ia]
            aud_b = stream_audits[ib]
            mu_a = aud_a.preperiod
            mu_b = aud_b.preperiod
            sa = galois_seeds[ia]
            sb = galois_seeds[ib]
            sa_steady = steady_states[ia]
            sb_steady = steady_states[ib]

            transient = _compute_transient_collisions(
                f,
                step_a,
                sa,
                sb,
                min(spec_a.max_blocks, mu_a),
                min(spec_b.max_blocks, mu_b),
            )

            # Solve steady-state DLog across all unit components, continuing past any budget
            # exception so cheap obstructions on other components are still caught.
            comp_obstruction: ComponentObstruction | None = None
            budget_exc: DLogBudgetExceeded | None = None
            comp_solutions: list[tuple[int, int, int, int]] = []

            for uc in decomp.unit_components:
                try:
                    res = solve_prime_power_dlog(
                        step_a,
                        sa_steady,
                        sb_steady,
                        uc.g,
                        uc.exp,
                        bsgs_limit=bsgs_limit,
                        max_prime=max_prime,
                    )
                except DLogBudgetExceeded as exc:
                    if budget_exc is None:
                        budget_exc = exc
                    continue

                if isinstance(res, ComponentObstruction):
                    comp_obstruction = res
                    break
                d_r, n_r = res
                comp_solutions.append((uc.g, uc.exp, d_r, n_r))

            if comp_obstruction is not None:
                earliest, horizon, lex_first, count = _merge_window_metrics(
                    transient,
                    mu_a,
                    mu_b,
                    spec_a.max_blocks,
                    spec_b.max_blocks,
                    None,
                    None,
                )
                status: PairStatus = "COLLISION" if count > 0 else "DISJOINT"
                pair_audits.append(
                    PairAudit(
                        stream_a=spec_a.name,
                        stream_b=spec_b.name,
                        status=status,
                        same_steady_orbit=False,
                        steady_phase_offset=None,
                        shared_steady_period=None,
                        earliest_reuse=earliest,
                        earliest_reuse_horizon=horizon,
                        lexicographical_first=lex_first,
                        window_collision_count=count,
                        obstruction=comp_obstruction.kind,
                    )
                )
                if include_certificate:
                    pair_certs.append(
                        PairCertificate(
                            stream_a=spec_a.name,
                            stream_b=spec_b.name,
                            verdict=comp_obstruction.kind,
                            transient_collisions=transient,
                            factor_poly=comp_obstruction.factor_poly,
                            factor_exp=comp_obstruction.factor_exp,
                            val_a=comp_obstruction.val_a,
                            val_b=comp_obstruction.val_b,
                            order_mod_g=comp_obstruction.order_mod_g,
                            lift_level=comp_obstruction.lift_level,
                            base_dlog=comp_obstruction.base_dlog,
                            order_mod_level=comp_obstruction.order_mod_level,
                        )
                    )
                continue

            if budget_exc is not None:
                w_a = max(0, spec_a.max_blocks - mu_a)
                w_b = max(0, spec_b.max_blocks - mu_b)
                p_shared = aud_a.cycle_period
                recovered_d0: int | None = None
                window_checked_free = False

                if w_a == 0 or w_b == 0:
                    window_checked_free = True
                elif max(w_a, w_b) <= small_window_bsgs_limit and f_unit > 1:
                    i_hit = windowed_bsgs_min_exponent(
                        step_a,
                        sa_steady,
                        sb_steady,
                        f_unit,
                        0,
                        w_a,
                    )
                    if i_hit is not None:
                        recovered_d0 = i_hit % p_shared
                    else:
                        j_hit = windowed_bsgs_min_exponent(
                            step_a,
                            sb_steady,
                            sa_steady,
                            f_unit,
                            0,
                            w_b,
                        )
                        if j_hit is not None:
                            recovered_d0 = (-j_hit) % p_shared
                        else:
                            window_checked_free = True

                if recovered_d0 is not None:
                    earliest, horizon, lex_first, count = _merge_window_metrics(
                        transient,
                        mu_a,
                        mu_b,
                        spec_a.max_blocks,
                        spec_b.max_blocks,
                        recovered_d0,
                        p_shared,
                    )
                    status = "COLLISION" if count > 0 else "WINDOW_FREE"
                    pair_audits.append(
                        PairAudit(
                            stream_a=spec_a.name,
                            stream_b=spec_b.name,
                            status=status,
                            same_steady_orbit=True,
                            steady_phase_offset=recovered_d0,
                            shared_steady_period=p_shared,
                            earliest_reuse=earliest,
                            earliest_reuse_horizon=horizon,
                            lexicographical_first=lex_first,
                            window_collision_count=count,
                            obstruction=None,
                        )
                    )
                    if include_certificate:
                        pair_certs.append(
                            PairCertificate(
                                stream_a=spec_a.name,
                                stream_b=spec_b.name,
                                verdict="STEADY_ORBIT",
                                transient_collisions=transient,
                                steady_offset=recovered_d0,
                                steady_period=p_shared,
                            )
                        )
                else:
                    earliest, horizon, lex_first, count = _merge_window_metrics(
                        transient,
                        mu_a,
                        mu_b,
                        spec_a.max_blocks,
                        spec_b.max_blocks,
                        None,
                        None,
                    )
                    pair_audits.append(
                        PairAudit(
                            stream_a=spec_a.name,
                            stream_b=spec_b.name,
                            status="BUDGET_EXCEEDED",
                            same_steady_orbit=False,
                            steady_phase_offset=None,
                            shared_steady_period=None,
                            earliest_reuse=earliest,
                            earliest_reuse_horizon=horizon,
                            lexicographical_first=lex_first,
                            window_collision_count=count,
                            obstruction="BUDGET_EXCEEDED",
                        )
                    )
                    if include_certificate:
                        pair_certs.append(
                            PairCertificate(
                                stream_a=spec_a.name,
                                stream_b=spec_b.name,
                                verdict="BUDGET_EXCEEDED",
                                transient_collisions=transient,
                                window_verified_free=window_checked_free,
                                budget_prime=budget_exc.prime_factor,
                            )
                        )
                continue

            # All unit components solved: merge congruences via generalized CRT
            crt_res = crt_system([(d_r, n_r) for _, _, d_r, n_r in comp_solutions])
            if crt_res is None:
                conflict_pair: (
                    tuple[
                        tuple[int, int, int, int],
                        tuple[int, int, int, int],
                    ]
                    | None
                ) = None
                for idx1 in range(len(comp_solutions)):
                    g1, e1, d1, n1 = comp_solutions[idx1]
                    for idx2 in range(idx1 + 1, len(comp_solutions)):
                        g2, e2, d2, n2 = comp_solutions[idx2]
                        if (d1 - d2) % math.gcd(n1, n2) != 0:
                            conflict_pair = ((g1, e1, d1, n1), (g2, e2, d2, n2))
                            break
                    if conflict_pair is not None:
                        break
                if conflict_pair is None:
                    raise RuntimeError("CRT system failed without pairwise witness")

                (g1, e1, d1, n1), (g2, e2, d2, n2) = conflict_pair
                earliest, horizon, lex_first, count = _merge_window_metrics(
                    transient,
                    mu_a,
                    mu_b,
                    spec_a.max_blocks,
                    spec_b.max_blocks,
                    None,
                    None,
                )
                status = "COLLISION" if count > 0 else "DISJOINT"
                pair_audits.append(
                    PairAudit(
                        stream_a=spec_a.name,
                        stream_b=spec_b.name,
                        status=status,
                        same_steady_orbit=False,
                        steady_phase_offset=None,
                        shared_steady_period=None,
                        earliest_reuse=earliest,
                        earliest_reuse_horizon=horizon,
                        lexicographical_first=lex_first,
                        window_collision_count=count,
                        obstruction="CRT_INCONSISTENT",
                    )
                )
                if include_certificate:
                    pair_certs.append(
                        PairCertificate(
                            stream_a=spec_a.name,
                            stream_b=spec_b.name,
                            verdict="CRT_INCONSISTENT",
                            transient_collisions=transient,
                            crt_factor_1=(g1, e1),
                            crt_factor_2=(g2, e2),
                            crt_dlog_1=d1,
                            crt_period_1=n1,
                            crt_dlog_2=d2,
                            crt_period_2=n2,
                        )
                    )
            else:
                d0, p_steady = crt_res
                earliest, horizon, lex_first, count = _merge_window_metrics(
                    transient,
                    mu_a,
                    mu_b,
                    spec_a.max_blocks,
                    spec_b.max_blocks,
                    d0,
                    p_steady,
                )
                status = "COLLISION" if count > 0 else "WINDOW_FREE"
                pair_audits.append(
                    PairAudit(
                        stream_a=spec_a.name,
                        stream_b=spec_b.name,
                        status=status,
                        same_steady_orbit=True,
                        steady_phase_offset=d0,
                        shared_steady_period=p_steady,
                        earliest_reuse=earliest,
                        earliest_reuse_horizon=horizon,
                        lexicographical_first=lex_first,
                        window_collision_count=count,
                        obstruction=None,
                    )
                )
                if include_certificate:
                    pair_certs.append(
                        PairCertificate(
                            stream_a=spec_a.name,
                            stream_b=spec_b.name,
                            verdict="STEADY_ORBIT",
                            transient_collisions=transient,
                            steady_offset=d0,
                            steady_period=p_steady,
                        )
                    )

    certificate: AuditCertificate | None = None
    if include_certificate:
        known_primes: set[int] = set()
        for g_r, e_r in decomp.factors:
            d_g = deg(g_r)
            known_primes.update(prime_divisors(d_g))
            if e_r > 1:
                known_primes.add(2)
        for uc in decomp.unit_components:
            known_primes.update(mersenne_order_factors(deg(uc.g)).keys())
        if decomp.audit.is_irreducible and (f & 1) == 1:
            known_primes.update(mersenne_order_factors(w).keys())
        for s_aud in stream_audits:
            rem_p = s_aud.cycle_period
            if (rem_p & 1) == 0:
                known_primes.add(2)
                rem_p >>= (rem_p & -rem_p).bit_length() - 1
            for kp in tuple(known_primes):
                if kp > 2 and rem_p % kp == 0:
                    rem_p //= kp
                    while rem_p % kp == 0:
                        rem_p //= kp
            if rem_p > 1:
                known_primes.update(prime_divisors(rem_p))

        sorted_known_primes = tuple(sorted(known_primes))
        pratt_certs = generate_pratt_certificates(sorted_known_primes)

        certificate = AuditCertificate(
            version=CERT_VERSION,
            feedback=f,
            step_poly=step_a,
            mode=spec.mode,
            factors=decomp.factors,
            unit_modulus=decomp.unit_modulus,
            nilpotent_modulus=decomp.nilpotent_modulus,
            streams=tuple(stream_certs),
            pairs=tuple(pair_certs),
            known_primes=sorted_known_primes,
            pratt_certificates=pratt_certs,
        )

    return AuditReport(
        polynomial=decomp.audit,
        streams=tuple(stream_audits),
        pairs=tuple(pair_audits),
        certificate=certificate,
    )


# JSON schema validation helpers

_VALID_PAIR_STATUSES: frozenset[str] = frozenset(
    {"COLLISION", "WINDOW_FREE", "DISJOINT", "BUDGET_EXCEEDED"}
)
_HEX_INT_RE = re.compile(r"^-?0[xX][0-9a-fA-F]+$")
_JSON_INT_HEX_BIT_THRESHOLD: int = 12000


# Strict serialization and schema validation helpers


def _encode_json_int(val: int) -> int | str:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"expected int, got {type(val).__name__}")
    if val.bit_length() <= _JSON_INT_HEX_BIT_THRESHOLD:
        return val
    return f"-0x{-val:x}" if val < 0 else f"0x{val:x}"


def _encode_poly_or_int(val: int | str) -> int | str:
    if isinstance(val, str):
        return val
    return _encode_json_int(val)


def _expect_mapping(data: object, label: str) -> Mapping[str, Any]:
    if not isinstance(data, Mapping):
        raise ValueError(f"{label} must be a mapping, got {type(data).__name__}")
    return data


def _check_keys(
    data: Mapping[str, Any],
    required: frozenset[str],
    optional: frozenset[str],
    label: str,
) -> None:
    keys = set(data.keys())
    if not all(isinstance(k, str) for k in keys):
        raise ValueError(f"{label} keys must be strings")
    missing = required - keys
    if missing:
        joined = ", ".join(sorted(missing))
        raise ValueError(f"{label} missing required key(s): {joined}")
    extra = keys - (required | optional)
    if extra:
        joined_extra = ", ".join(sorted(str(k) for k in extra))
        raise ValueError(f"{label} has unknown key(s): {joined_extra}")


def _expect_int(val: object, label: str) -> int:
    if isinstance(val, bool):
        raise ValueError(f"{label} must be an integer, got bool")
    if isinstance(val, int):
        return val
    if isinstance(val, str) and _HEX_INT_RE.match(val):
        return int(val, 16)
    raise ValueError(f"{label} must be an int or '0x...' hex string, got {val!r}")


def _expect_opt_int(val: object, label: str) -> int | None:
    return None if val is None else _expect_int(val, label)


def _expect_bool(val: object, label: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{label} must be a bool, got {type(val).__name__}")
    return val


def _expect_str(val: object, label: str) -> str:
    if not isinstance(val, str):
        raise ValueError(f"{label} must be a string, got {type(val).__name__}")
    return val


def _expect_opt_str(val: object, label: str) -> str | None:
    return None if val is None else _expect_str(val, label)


def _expect_seq(val: object, label: str) -> Sequence[Any]:
    if isinstance(val, (str, bytes, bytearray)) or not isinstance(val, Sequence):
        raise ValueError(f"{label} must be a list or tuple, got {type(val).__name__}")
    return val


def _expect_int_pair(val: object, label: str) -> tuple[int, int]:
    seq = _expect_seq(val, label)
    if len(seq) != 2:
        raise ValueError(f"{label} must be a 2-element sequence, got length {len(seq)}")
    return (_expect_int(seq[0], f"{label}[0]"), _expect_int(seq[1], f"{label}[1]"))


def _expect_opt_int_pair(val: object, label: str) -> tuple[int, int] | None:
    return None if val is None else _expect_int_pair(val, label)


def _expect_mode(val: object, label: str) -> ScheduleMode:
    text = _expect_str(val, label)
    if text == "galois":
        return "galois"
    if text == "fibonacci":
        return "fibonacci"
    raise ValueError(f"{label} must be 'galois' or 'fibonacci', got {text!r}")


def _expect_poly_spec(val: object, label: str) -> int | str:
    if isinstance(val, bool):
        raise ValueError(f"{label} must be an int or polynomial string, got bool")
    if isinstance(val, int):
        if val < 0:
            raise ValueError(f"{label} must be non-negative")
        return val
    if isinstance(val, str):
        _ = parse_poly(val)
        return val
    raise ValueError(f"{label} must be an int or polynomial string, got {type(val).__name__}")


# Public specification and report data structures

_STREAM_SPEC_KEYS: frozenset[str] = frozenset({"name", "seed", "max_blocks"})
_SCHED_SPEC_REQ_KEYS: frozenset[str] = frozenset({"feedback"})
_SCHED_SPEC_OPT_KEYS: frozenset[str] = frozenset({"streams", "step_poly", "mode"})
_WEAK_SUBSPACE_KEYS: frozenset[str] = frozenset(
    {"factor_modulus", "dimension", "orbit_period", "sample_state"}
)
_POLY_AUDIT_KEYS: frozenset[str] = frozenset(
    {
        "feedback",
        "feedback_expr",
        "degree",
        "step_poly",
        "mode",
        "is_nonsingular",
        "nilpotent_degree",
        "max_preperiod",
        "has_zero_attractor",
        "is_irreducible",
        "is_primitive",
        "factors",
        "max_cycle_period",
        "min_nontrivial_cycle_period",
        "weak_subspaces",
    }
)
_STREAM_AUDIT_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "seed",
        "max_blocks",
        "preperiod",
        "cycle_period",
        "collapses_to_zero",
        "first_self_reuse",
        "has_window_reuse",
    }
)
_PAIR_AUDIT_KEYS: frozenset[str] = frozenset(
    {
        "stream_a",
        "stream_b",
        "status",
        "same_steady_orbit",
        "steady_phase_offset",
        "shared_steady_period",
        "earliest_reuse",
        "earliest_reuse_horizon",
        "lexicographical_first",
        "window_collision_count",
        "obstruction",
    }
)
_AUDIT_REPORT_REQ_KEYS: frozenset[str] = frozenset({"polynomial", "streams", "pairs"})
_AUDIT_REPORT_OPT_KEYS: frozenset[str] = frozenset({"certificate", "spec", "certificate_status"})

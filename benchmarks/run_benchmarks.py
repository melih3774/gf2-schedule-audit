"""Reproducible end-to-end performance and certificate-verification benchmark suite.

Measures cold-cache (all internal ``@lru_cache`` tables cleared per iteration) and warm-cache
audit latencies alongside independent reference certificate verification across eight
cryptographic and algebraic GF(2)[x] LFSR workloads.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import gf2_schedule_audit as _pkg_probe  # noqa: F401
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gf2_schedule_audit import (
    AuditReport,
    GF2Modulus,
    ScheduleSpec,
    StreamSpec,
    X,
    audit_polynomial,
    audit_schedule,
    clear_caches,
    deg,
    exact_div,
    galois_to_fibonacci_state,
    invmod,
    mod,
    mul,
    mulmod,
    parse_poly,
    powmod,
    verify_certificate,
)

DEFAULT_WARMUP: int = 1
DEFAULT_ITERATIONS: int = 15


@dataclass(frozen=True, slots=True)
class BenchmarkWorkload:
    """Definition and algebraic invariant checker for a single benchmark workload."""

    name: str
    spec: ScheduleSpec
    check_invariants: Callable[[AuditReport], None]


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    """Measured latency statistics (in milliseconds) for a benchmark workload."""

    name: str
    width: int
    streams: int
    pairs: int
    cold_audit_median_ms: float
    cold_audit_p95_ms: float
    warm_audit_median_ms: float
    warm_audit_p95_ms: float
    cert_verify_median_ms: float
    cert_verify_p95_ms: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize benchmark result to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "width": self.width,
            "streams": self.streams,
            "pairs": self.pairs,
            "cold_audit_median_ms": round(self.cold_audit_median_ms, 3),
            "cold_audit_p95_ms": round(self.cold_audit_p95_ms, 3),
            "warm_audit_median_ms": round(self.warm_audit_median_ms, 3),
            "warm_audit_p95_ms": round(self.warm_audit_p95_ms, 3),
            "cert_verify_median_ms": round(self.cert_verify_median_ms, 3),
            "cert_verify_p95_ms": round(self.cert_verify_p95_ms, 3),
        }


def _cpu_description() -> str:
    """Return a concise architecture/processor label without host-specific identifiers."""
    proc = platform.processor().strip()
    mach = platform.machine().strip()
    if proc and mach and mach.lower() not in proc.lower():
        return f"{mach} ({proc})"
    return proc or mach or "unknown"


def _percentile_95(samples: Sequence[float]) -> float:
    """Compute linear-interpolated 95th percentile of ``samples``."""
    if not samples:
        raise ValueError("samples must be non-empty")
    ordered = sorted(samples)
    if len(ordered) == 1:
        return ordered[0]
    pos = 0.95 * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def _crt_poly(residues: Sequence[tuple[int, int]]) -> int:
    """Reconstruct ``u mod prod(m_i)`` satisfying ``u == r_i (mod m_i)`` for coprime ``m_i``."""
    modulus_all = 1
    for _, m_i in residues:
        modulus_all = mul(modulus_all, m_i)
    acc = 0
    for r_i, m_i in residues:
        cofactor = exact_div(modulus_all, m_i)
        inv_cof = invmod(cofactor, m_i)
        weight = mod(mul(mod(r_i, m_i), inv_cof), m_i)
        acc ^= mul(weight, cofactor)
    return mod(acc, modulus_all)


def _minpoly_in_field(field_poly: int, elem: int) -> int:
    """Compute the monic minimal polynomial of ``elem`` generating ``GF(2)[x]/(field_poly)``."""
    d = deg(field_poly)
    ring = GF2Modulus.of(field_poly)
    powers: list[int] = []
    cur = 1
    for _ in range(d + 1):
        powers.append(cur)
        cur = ring.mul(cur, elem)

    basis: dict[int, tuple[int, int]] = {}
    for idx in range(d):
        vec = powers[idx]
        comb = 1 << idx
        while vec:
            pivot = vec.bit_length() - 1
            if pivot in basis:
                b_vec, b_comb = basis[pivot]
                vec ^= b_vec
                comb ^= b_comb
            else:
                basis[pivot] = (vec, comb)
                break

    vec_top = powers[d]
    minpoly = 1 << d
    while vec_top:
        pivot = vec_top.bit_length() - 1
        b_vec, b_comb = basis[pivot]
        vec_top ^= b_vec
        minpoly ^= b_comb
    return minpoly


def _check_w1_xts128(report: AuditReport) -> None:
    p = report.polynomial
    assert p.degree == 128
    assert p.is_irreducible
    assert p.is_primitive
    assert p.max_cycle_period == (1 << 128) - 1
    assert p.weak_subspaces == ()
    assert audit_polynomial(p.feedback) == p


def _check_w2_mersenne127(report: AuditReport) -> None:
    p = report.polynomial
    assert p.degree == 127
    assert p.is_irreducible
    assert p.is_primitive
    assert p.max_cycle_period == (1 << 127) - 1
    assert p.weak_subspaces == ()
    assert audit_polynomial(p.feedback) == p


def _check_w3_prim64(report: AuditReport) -> None:
    assert report.polynomial.is_primitive
    assert len(report.pairs) == 6
    assert any(pa.status == "COLLISION" for pa in report.pairs)
    assert any(pa.status == "WINDOW_FREE" for pa in report.pairs)
    assert all(pa.status in ("COLLISION", "WINDOW_FREE") for pa in report.pairs)


def _check_w4_prim96(report: AuditReport) -> None:
    assert report.polynomial.is_primitive
    assert len(report.pairs) == 6
    assert any(pa.status == "COLLISION" for pa in report.pairs)
    assert any(pa.status == "WINDOW_FREE" for pa in report.pairs)
    assert all(pa.status in ("COLLISION", "WINDOW_FREE") for pa in report.pairs)


def _check_w5_crt104(report: AuditReport) -> None:
    assert report.polynomial.degree == 104
    assert len(report.polynomial.factors) == 3
    assert len(report.polynomial.weak_subspaces) == 3
    assert len(report.pairs) == 10
    assert any(pa.status == "COLLISION" for pa in report.pairs)
    assert any(pa.status == "WINDOW_FREE" for pa in report.pairs)
    assert any(pa.obstruction == "CRT_INCONSISTENT" for pa in report.pairs)


def _check_w6_hensel124(report: AuditReport) -> None:
    assert report.polynomial.degree == 124
    assert len(report.polynomial.factors) == 2
    assert len(report.pairs) == 10
    assert sum(1 for pa in report.pairs if pa.status == "COLLISION") == 2
    assert any(pa.obstruction == "VALUATION_MISMATCH" for pa in report.pairs)
    assert any(pa.obstruction == "LIFT_OBSTRUCTION" for pa in report.pairs)


def _check_w7_fib128(report: AuditReport) -> None:
    p = report.polynomial
    assert p.degree == 128
    assert p.mode == "fibonacci"
    assert not p.is_nonsingular
    assert p.nilpotent_degree == 4
    assert p.max_preperiod == 4
    assert p.max_cycle_period == (1 << 62) - 1
    assert any(pa.earliest_reuse == (2, 2) for pa in report.pairs)
    assert any(pa.earliest_reuse == ((1 << 50) + 1341, 4) for pa in report.pairs)
    assert any(pa.obstruction == "COSET_DISJOINT" for pa in report.pairs)


def _check_w8_comp256(report: AuditReport) -> None:
    p = report.polynomial
    assert p.degree == 256
    assert len(p.factors) == 4
    assert p.max_cycle_period == (1 << 64) - 1
    assert any(pa.status == "COLLISION" for pa in report.pairs)
    assert any(pa.status == "WINDOW_FREE" for pa in report.pairs)
    assert any(pa.obstruction == "CRT_INCONSISTENT" for pa in report.pairs)


def build_workloads() -> tuple[BenchmarkWorkload, ...]:
    """Construct the 8 canonical cryptographic and algebraic benchmark workloads."""
    # 1. IEEE P1619 XTS-AES / GCM 128-bit primitive polynomial
    w1_spec = ScheduleSpec(feedback="x^128 + x^7 + x^2 + x + 1")

    # 2. 127-bit Mersenne primitive trinomial
    w2_spec = ScheduleSpec(feedback="x^127 + x + 1")

    # 3. 64-bit primitive 4-stream collision audit (2^56 windows)
    f64 = parse_poly("x^64 + x^4 + x^3 + x + 1")
    w3_spec = ScheduleSpec.create(
        feedback=f64,
        streams=(
            StreamSpec("s0", 0x1, 1 << 56),
            StreamSpec("s1", powmod(X, (1 << 52) + 987_654_321, f64), 1 << 56),
            StreamSpec("s2", powmod(X, (1 << 58) + 12_345, f64), 1 << 56),
            StreamSpec("s3", 0x0123456789ABCDEF, 1 << 56),
        ),
    )

    # 4. 96-bit primitive 4-stream collision audit (2^60 windows)
    f96 = parse_poly("x^96 + x^10 + x^9 + x^6 + 1")
    w4_spec = ScheduleSpec.create(
        feedback=f96,
        streams=(
            StreamSpec("s0", 0x1, 1 << 60),
            StreamSpec("s1", powmod(X, (1 << 57) + 271_828_183, f96), 1 << 60),
            StreamSpec("s2", powmod(X, (1 << 75) + 314_159_265, f96), 1 << 60),
            StreamSpec("s3", 0xCAFEBABE0123456789ABCDEF, 1 << 60),
        ),
    )

    # 5. 104-bit equal-degree CRT schedule (deg 32 + 32 + 40, 5 streams)
    g32_a = parse_poly("x^32 + x^7 + x^6 + x^2 + 1")
    g32_b = parse_poly("x^32 + x^8 + x^5 + x^2 + 1")
    g40 = parse_poly("x^40 + x^5 + x^4 + x^3 + 1")
    f104 = mul(mul(g32_a, g32_b), g40)
    w5_spec = ScheduleSpec.create(
        feedback=f104,
        streams=(
            StreamSpec("s0", 0x1, 1 << 54),
            StreamSpec("s1", powmod(X, (1 << 50) + 424_242, f104), 1 << 54),
            StreamSpec("s2", powmod(X, (1 << 58) + 99, f104), 1 << 54),
            StreamSpec(
                "s3",
                _crt_poly([(powmod(X, 5, g32_a), g32_a), (powmod(X, 6, g32_b), g32_b), (1, g40)]),
                1 << 54,
            ),
            StreamSpec(
                "s4",
                _crt_poly([(1, mul(g32_a, g32_b)), (powmod(X, 7, g40), g40)]),
                1 << 54,
            ),
        ),
    )

    # 6. 124-bit repeated-factor valuation schedule (g_44^2 * g_36, 5 streams)
    g44 = parse_poly("x^44 + x^6 + x^5 + x^2 + 1")
    g36 = parse_poly("x^36 + x^11 + 1")
    g44_sq = mul(g44, g44)
    f124 = mul(g44_sq, g36)
    w6_spec = ScheduleSpec.create(
        feedback=f124,
        streams=(
            StreamSpec("s0", 0x1, 1 << 60),
            StreamSpec("s1", powmod(X, (1 << 58) + 7_654_321, f124), 1 << 60),
            StreamSpec("s2", g44, 1 << 60),
            StreamSpec("s3", mulmod(powmod(X, (1 << 55) + 101, f124), g44, f124), 1 << 60),
            StreamSpec("s4", _crt_poly([(1 ^ mul(X, g44), g44_sq), (1, g36)]), 1 << 60),
        ),
    )

    # 7. 128-bit singular Fibonacci LFSR schedule (x^4 * g_62_a * g_62_b, 4 streams)
    p62_prim = parse_poly("x^62 + x^6 + x^5 + x^3 + 1")
    ring62 = GF2Modulus.of(p62_prim)
    g62_a = _minpoly_in_field(p62_prim, ring62.pow(X, 3 * ((1 << 31) - 1)))
    g62_b = _minpoly_in_field(p62_prim, ring62.pow(X, 715_827_883))
    f128_unit = mul(g62_a, g62_b)
    f128_fib = mul(parse_poly("x^4"), f128_unit)
    u0 = 0x13579BDF2468ACE11122334455667789
    u1 = u0 ^ mul(parse_poly("x^2"), f128_unit)
    u2 = mulmod(powmod(X, (1 << 50) + 1337, f128_fib), u0, f128_fib) ^ f128_unit
    u3 = 0x31415926535897932718281828459045
    w7_spec = ScheduleSpec.create(
        feedback=f128_fib,
        mode="fibonacci",
        streams=tuple(
            StreamSpec(f"fib_{idx}", galois_to_fibonacci_state(u_state, f128_fib), 1 << 56)
            for idx, u_state in enumerate((u0, u1, u2, u3))
        ),
    )

    # 8. 256-bit composite 4-stream domain-separation audit (deg 64 + 64 + 64 + 64, 2^62 windows)
    g64_1 = parse_poly("x^64 + x^4 + x^3 + x + 1")
    g64_2 = parse_poly("x^64 + x^4 + x^3 + x^2 + 1")
    g64_3 = parse_poly("x^64 + x^8 + x^7 + x^5 + 1")
    g64_4 = parse_poly("x^64 + x^9 + x^6 + x^4 + 1")
    f256 = mul(mul(g64_1, g64_2), mul(g64_3, g64_4))
    dom_conflict = _crt_poly([(1, mul(mul(g64_1, g64_2), g64_3)), (powmod(X, 9, g64_4), g64_4)])
    w8_spec = ScheduleSpec.create(
        feedback=f256,
        streams=(
            StreamSpec("dom_0", 0x1, 1 << 62),
            StreamSpec("dom_1", powmod(X, (1 << 59) + 31_415_926_535, f256), 1 << 62),
            StreamSpec("dom_2", powmod(X, (1 << 63) + 27_182_818_284, f256), 1 << 62),
            StreamSpec("dom_3", dom_conflict, 1 << 62),
        ),
    )

    clear_caches()
    return (
        BenchmarkWorkload("1. IEEE P1619 XTS-AES / GCM 128-bit poly", w1_spec, _check_w1_xts128),
        BenchmarkWorkload("2. 127-bit Mersenne primitive poly", w2_spec, _check_w2_mersenne127),
        BenchmarkWorkload("3. 64-bit primitive 4-stream collision", w3_spec, _check_w3_prim64),
        BenchmarkWorkload("4. 96-bit primitive 4-stream collision", w4_spec, _check_w4_prim96),
        BenchmarkWorkload("5. 104-bit equal-degree CRT (32+32+40)", w5_spec, _check_w5_crt104),
        BenchmarkWorkload(
            "6. 124-bit repeated-factor Hensel (44^2+36)", w6_spec, _check_w6_hensel124
        ),
        BenchmarkWorkload("7. 128-bit singular Fibonacci (x^4*62+62)", w7_spec, _check_w7_fib128),
        BenchmarkWorkload("8. 256-bit composite domain-sep (64x4)", w8_spec, _check_w8_comp256),
    )


def run_single_workload(
    workload: BenchmarkWorkload,
    *,
    warmup: int,
    iterations: int,
) -> BenchmarkResult:
    """Measure cold-cache audit, warm-cache audit, and certificate verification latencies."""
    spec = workload.spec

    # Untimed warmup + structural invariant and certificate verification
    for _ in range(max(1, warmup)):
        clear_caches()
        warm_rep = audit_schedule(spec)
        assert warm_rep.certificate is not None
        assert verify_certificate(spec, warm_rep, warm_rep.certificate) == []
        workload.check_invariants(warm_rep)

    # Timed cold-cache passes (all internal @lru_cache instances cleared every iteration)
    cold_audit_ms: list[float] = []
    cert_verify_ms: list[float] = []
    last_report: AuditReport | None = None

    for _ in range(iterations):
        clear_caches()
        t0 = time.perf_counter()
        rep = audit_schedule(spec)
        t1 = time.perf_counter()
        assert rep.certificate is not None

        t2 = time.perf_counter()
        errors = verify_certificate(spec, rep, rep.certificate)
        t3 = time.perf_counter()
        assert errors == [], f"Certificate verification failed for {workload.name}: {errors}"

        cold_audit_ms.append((t1 - t0) * 1000.0)
        cert_verify_ms.append((t3 - t2) * 1000.0)
        last_report = rep

    # Timed warm-cache passes (factorization, GF2Modulus, Mersenne factors, and BSGS tables warm)
    warm_audit_ms: list[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        rep = audit_schedule(spec)
        t1 = time.perf_counter()
        assert rep.certificate is not None
        warm_audit_ms.append((t1 - t0) * 1000.0)
        last_report = rep

    assert last_report is not None
    assert last_report.certificate is not None
    assert verify_certificate(spec, last_report, last_report.certificate) == []
    workload.check_invariants(last_report)

    return BenchmarkResult(
        name=workload.name,
        width=last_report.polynomial.degree,
        streams=len(last_report.streams),
        pairs=len(last_report.pairs),
        cold_audit_median_ms=statistics.median(cold_audit_ms),
        cold_audit_p95_ms=_percentile_95(cold_audit_ms),
        warm_audit_median_ms=statistics.median(warm_audit_ms),
        warm_audit_p95_ms=_percentile_95(warm_audit_ms),
        cert_verify_median_ms=statistics.median(cert_verify_ms),
        cert_verify_p95_ms=_percentile_95(cert_verify_ms),
    )


def format_markdown_report(
    results: Sequence[BenchmarkResult],
    *,
    warmup: int,
    iterations: int,
) -> str:
    """Render a unified Markdown table of cold audit, warm audit, and certificate verification."""
    py_ver = platform.python_version()
    cpu_desc = _cpu_description()
    lines = [
        f"### GF(2)[x] Schedule Audit Benchmarks (Python {py_ver}, {cpu_desc}; "
        f"warmup={warmup}, iterations={iterations}, median ms)",
        "",
        "| Workload | Width | Streams | Cold Audit (ms) | Warm Audit (ms) | Cert Verify (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| {r.name} | {r.width} | {r.streams} | "
            f"{r.cold_audit_median_ms:.2f} | {r.warm_audit_median_ms:.2f} | "
            f"{r.cert_verify_median_ms:.2f} |"
        )
    return "\n".join(lines)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run reproducible GF(2)[x] LFSR schedule audit and certificate-verification benchmarks."
        )
    )
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit benchmark measurements as structured JSON.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=DEFAULT_WARMUP,
        help=f"Untimed warmup runs per workload (default: {DEFAULT_WARMUP}).",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=DEFAULT_ITERATIONS,
        help=f"Timed iterations per workload (default: {DEFAULT_ITERATIONS}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the benchmark runner."""
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.warmup < 1:
        parser.error("--warmup must be >= 1")
    if args.iterations < 1:
        parser.error("--iterations must be >= 1")

    workloads = build_workloads()
    results = [
        run_single_workload(wl, warmup=args.warmup, iterations=args.iterations) for wl in workloads
    ]

    if args.as_json:
        payload = {
            "python_version": platform.python_version(),
            "cpu": _cpu_description(),
            "warmup": args.warmup,
            "iterations": args.iterations,
            "all_certificates_verified": True,
            "results": [r.to_dict() for r in results],
        }
        print(json.dumps(payload, indent=2))
    else:
        print(
            format_markdown_report(
                results,
                warmup=args.warmup,
                iterations=args.iterations,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

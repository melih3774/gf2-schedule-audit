"""Command-line interface for algebraic auditing of GF(2)[x] LFSR schedules."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NoReturn

from . import __version__
from .auditor import (
    AuditReport,
    PolynomialAudit,
    ScheduleMode,
    ScheduleSpec,
    StreamSpec,
    audit_polynomial,
    audit_schedule,
)
from .cert import AuditCertificate, verify_certificate
from .gf2_poly import deg, fibonacci_taps_to_poly, format_poly, parse_poly

EXIT_OK: int = 0
EXIT_INPUT_ERROR: int = 1
EXIT_GATE_FAILED: int = 2
EXIT_CERT_FAILED: int = 3

_DEFAULT_MAX_PRIME: int = 1 << 38
_DEFAULT_MAX_DEGREE: int = 4096
_MAX_ARTIFACT_BYTES: int = 64 * 1024 * 1024


class _CliError(Exception):
    """Recoverable command-line usage or input validation error."""


class _CliArgumentParser(argparse.ArgumentParser):
    """ArgumentParser subclass raising :class:`_CliError` instead of exiting with code 2."""

    def error(self, message: str) -> NoReturn:
        raise _CliError(message)


def _parse_int_value(raw: object, label: str) -> int:
    """Parse an integer or base-prefixed string literal (such as ``'0x10'``)."""
    if isinstance(raw, bool):
        raise _CliError(f"{label} must be an integer, got boolean")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise _CliError(f"{label} cannot be empty")
        try:
            return int(text, 0)
        except ValueError as exc:
            raise _CliError(f"invalid integer literal for {label}: {raw!r}") from exc
    raise _CliError(f"{label} must be an integer or string literal")


def _parse_seed_value(raw: object, label: str) -> int:
    """Parse a stream seed from an integer, base-prefixed literal, or polynomial in ``x``."""
    if isinstance(raw, bool):
        raise _CliError(f"{label} must be an integer or polynomial literal, got boolean")
    if isinstance(raw, int):
        if raw < 0:
            raise _CliError(f"{label} must be non-negative")
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise _CliError(f"{label} cannot be empty")
        if "x" in text.lower() or "+" in text:
            try:
                return parse_poly(text)
            except ValueError as exc:
                raise _CliError(f"invalid polynomial seed for {label}: {raw!r}") from exc
        val = _parse_int_value(text, label)
        if val < 0:
            raise _CliError(f"{label} must be non-negative")
        return val
    raise _CliError(f"{label} must be an integer or string literal")


def _parse_poly_spec(raw: object, label: str) -> int | str:
    """Validate that a polynomial specification is an ``int`` (non-bool) or ``str``."""
    if isinstance(raw, bool) or not isinstance(raw, (int, str)):
        raise _CliError(f"{label} must be an integer bitmask or polynomial string")
    return raw


def _parse_mode(raw: object) -> ScheduleMode:
    """Validate and narrow a schedule mode string."""
    if raw == "galois":
        return "galois"
    if raw == "fibonacci":
        return "fibonacci"
    raise _CliError(f"invalid mode {raw!r}; expected 'galois' or 'fibonacci'")


def _parse_fibonacci_taps(spec: str) -> int:
    """Parse ``WIDTH:MASK`` into a monic characteristic polynomial ``x^width + mask``."""
    parts = spec.split(":")
    if len(parts) != 2:
        raise _CliError(f"invalid --fibonacci-taps specification {spec!r}; expected WIDTH:MASK")
    width = _parse_int_value(parts[0], "tap register width")
    tap_mask = _parse_int_value(parts[1], "tap mask")
    return fibonacci_taps_to_poly(width, tap_mask)


def _parse_cli_stream(raw: str) -> StreamSpec:
    """Parse a ``NAME:SEED:BLOCKS`` CLI argument into a :class:`StreamSpec`."""
    parts = raw.split(":")
    if len(parts) != 3:
        raise _CliError(f"invalid --stream specification {raw!r}; expected NAME:SEED:BLOCKS")
    name = parts[0].strip()
    if not name:
        raise _CliError(f"empty stream name in --stream specification {raw!r}")
    seed = _parse_seed_value(parts[1], f"stream {name!r} seed")
    max_blocks = _parse_int_value(parts[2], f"stream {name!r} max_blocks")
    if max_blocks < 0:
        raise _CliError(f"stream {name!r} max_blocks must be non-negative")
    return StreamSpec(name=name, seed=seed, max_blocks=max_blocks)


def _load_schedule_config(config_path: str) -> ScheduleSpec:
    """Load and validate a :class:`ScheduleSpec` from a JSON file."""
    p = Path(config_path)
    if not p.is_file():
        raise _CliError(f"schedule config file not found: {config_path}")
    if p.stat().st_size > _MAX_ARTIFACT_BYTES:
        raise _CliError("schedule config exceeds 64 MiB limit")
    raw_text = p.read_text(encoding="utf-8")
    loaded: Any = json.loads(raw_text)
    if not isinstance(loaded, dict):
        raise _CliError("schedule config JSON root must be an object")

    allowed_keys = {"feedback", "fibonacci_taps", "mode", "step_poly", "streams"}
    unknown_keys = set(loaded) - allowed_keys
    if unknown_keys:
        joined = ", ".join(sorted(str(k) for k in unknown_keys))
        raise _CliError(f"unknown key(s) in schedule config: {joined}")

    has_feedback = "feedback" in loaded and loaded["feedback"] is not None
    has_taps = "fibonacci_taps" in loaded and loaded["fibonacci_taps"] is not None
    if has_feedback and has_taps:
        raise _CliError("schedule config cannot specify both 'feedback' and 'fibonacci_taps'")
    if not has_feedback and not has_taps:
        raise _CliError("schedule config must specify 'feedback'")

    feedback: int | str
    if has_taps:
        taps_val = loaded["fibonacci_taps"]
        if not isinstance(taps_val, str):
            raise _CliError("'fibonacci_taps' in schedule config must be a 'WIDTH:MASK' string")
        feedback = _parse_fibonacci_taps(taps_val)
    else:
        feedback = _parse_poly_spec(loaded["feedback"], "config 'feedback'")

    mode = _parse_mode(loaded.get("mode", "galois"))
    step_poly = _parse_poly_spec(loaded.get("step_poly", "x"), "config 'step_poly'")

    raw_streams = loaded.get("streams", [])
    if not isinstance(raw_streams, list):
        raise _CliError("config 'streams' must be a list of stream objects")

    streams: list[StreamSpec] = []
    required_stream_keys = {"name", "seed", "max_blocks"}
    for idx, item in enumerate(raw_streams):
        if not isinstance(item, dict):
            raise _CliError(f"config streams[{idx}] must be an object")
        missing = required_stream_keys - set(item)
        if missing:
            joined_missing = ", ".join(sorted(missing))
            raise _CliError(f"config streams[{idx}] missing required key(s): {joined_missing}")
        extra = set(item) - required_stream_keys
        if extra:
            joined_extra = ", ".join(sorted(str(k) for k in extra))
            raise _CliError(f"config streams[{idx}] has unknown key(s): {joined_extra}")

        name_raw = item["name"]
        if not isinstance(name_raw, str) or not name_raw.strip():
            raise _CliError(f"config streams[{idx}].name must be a non-empty string")
        name = name_raw.strip()
        seed = _parse_seed_value(item["seed"], f"config stream {name!r} seed")
        max_blocks = _parse_int_value(item["max_blocks"], f"config stream {name!r} max_blocks")
        if max_blocks < 0:
            raise _CliError(f"config stream {name!r} max_blocks must be non-negative")
        streams.append(StreamSpec(name=name, seed=seed, max_blocks=max_blocks))

    return ScheduleSpec.create(
        feedback=feedback,
        streams=streams,
        step_poly=step_poly,
        mode=mode,
    )


def _format_poly_report(audit: PolynomialAudit) -> str:
    """Render a crisp aligned ASCII summary of a :class:`PolynomialAudit`."""
    singularity = (
        "nonsingular (purely periodic)"
        if audit.is_nonsingular
        else (
            f"SINGULAR (nilpotent_degree={audit.nilpotent_degree}, "
            f"max_preperiod={audit.max_preperiod}, zero_attractor=yes)"
        )
    )
    lines = [
        "GF(2)[x] Polynomial Audit",
        "=========================",
        f"Feedback poly     : {audit.feedback_expr}",
        f"Feedback hex      : 0x{audit.feedback:x}",
        f"Degree            : {audit.degree}",
        f"Mode              : {audit.mode}",
        f"Step polynomial   : {format_poly(audit.step_poly)} (0x{audit.step_poly:x})",
        f"Singularity       : {singularity}",
        f"Max pre-period    : {audit.max_preperiod}",
        f"Irreducible       : {'yes' if audit.is_irreducible else 'no'}",
        f"Primitive         : {'yes' if audit.is_primitive else 'no'}",
        f"Max cycle period  : {audit.max_cycle_period}",
        f"Min cycle period  : {audit.min_nontrivial_cycle_period}",
        "",
        f"Canonical Factorization ({len(audit.factors)} irreducible factor(s)):",
    ]

    for g_poly, mult in audit.factors:
        g_deg = deg(g_poly)
        expr = format_poly(g_poly)
        if mult == 1:
            lines.append(f"  - [deg {g_deg:>3}] ({expr})  [0x{g_poly:x}]")
        else:
            lines.append(f"  - [deg {g_deg:>3}] ({expr})^{mult}  [0x{g_poly:x}]^{mult}")

    lines.append("")
    if not audit.weak_subspaces:
        lines.append("Weak Subspaces    : none")
    else:
        lines.append(f"Weak Subspaces ({len(audit.weak_subspaces)}):")
        for ws in audit.weak_subspaces:
            mod_expr = format_poly(ws.factor_modulus)
            lines.append(
                f"  - dim={ws.dimension}, period={ws.orbit_period}, "
                f"modulus=({mod_expr}) [0x{ws.factor_modulus:x}], "
                f"sample_state=0x{ws.sample_state:x}"
            )

    return "\n".join(lines)


def _format_schedule_report(
    report: AuditReport,
    *,
    cert_status: str,
) -> str:
    """Render a crisp aligned ASCII report for a multi-stream :class:`AuditReport`."""
    poly = report.polynomial
    lines = [
        "GF(2)[x] Schedule Audit Report",
        "==============================",
        f"Feedback poly     : {poly.feedback_expr} (0x{poly.feedback:x})",
        f"Degree / Mode     : {poly.degree} / {poly.mode}",
        f"Step polynomial   : {format_poly(poly.step_poly)} (0x{poly.step_poly:x})",
        f"Nonsingular       : {'yes' if poly.is_nonsingular else 'no'} "
        f"(max_preperiod={poly.max_preperiod})",
        f"Irreducible       : {'yes' if poly.is_irreducible else 'no'} "
        f"(primitive={'yes' if poly.is_primitive else 'no'})",
        f"Cycle periods     : min={poly.min_nontrivial_cycle_period}, max={poly.max_cycle_period}",
        f"Certificate       : {cert_status}",
        "",
        f"Streams ({len(report.streams)}):",
    ]

    if not report.streams:
        lines.append("  (none)")
    else:
        for s_aud in report.streams:
            reuse_desc = (
                f"SELF-REUSE at blocks {s_aud.first_self_reuse}"
                if s_aud.has_window_reuse
                else "window-unique"
            )
            collapse_note = ", COLLAPSES_TO_ZERO" if s_aud.collapses_to_zero else ""
            lines.append(
                f"  - {s_aud.name}: seed=0x{s_aud.seed:x}, blocks={s_aud.max_blocks}, "
                f"preperiod={s_aud.preperiod}, period={s_aud.cycle_period}, "
                f"{reuse_desc}{collapse_note}"
            )

    lines.append("")
    lines.append(f"Pairwise Analysis ({len(report.pairs)}):")
    if not report.pairs:
        lines.append("  (none)")
    else:
        for p_aud in report.pairs:
            if p_aud.status == "COLLISION":
                detail = (
                    f"earliest={p_aud.earliest_reuse}, "
                    f"horizon={p_aud.earliest_reuse_horizon}, "
                    f"count={p_aud.window_collision_count}"
                )
            elif p_aud.same_steady_orbit:
                detail = (
                    f"same_orbit (offset={p_aud.steady_phase_offset}, "
                    f"period={p_aud.shared_steady_period})"
                )
            else:
                detail = f"obstruction={p_aud.obstruction}"
            lines.append(f"  - ({p_aud.stream_a}, {p_aud.stream_b}): [{p_aud.status}] {detail}")

    return "\n".join(lines)


def _build_parser() -> _CliArgumentParser:
    """Construct the top-level ``gf2-audit`` CLI parser."""
    parser = _CliArgumentParser(
        prog="gf2-audit",
        description=(
            "Exact algebraic auditing of LFSR tweak and masking schedules over GF(2)[x], "
            "with proof-carrying certificates."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
        parser_class=_CliArgumentParser,
    )

    # 1. gf2-audit poly
    poly_parser = subparsers.add_parser(
        "poly",
        help="Audit algebraic structure, factorization, and periods of a feedback polynomial.",
    )
    poly_parser.add_argument(
        "feedback",
        nargs="?",
        default=None,
        help="Feedback polynomial (hex/int bitmask or GF(2)[x] expression in x).",
    )
    poly_parser.add_argument(
        "--mode",
        choices=("galois", "fibonacci"),
        default="galois",
        help="LFSR state realization mode (default: galois).",
    )
    poly_parser.add_argument(
        "--fibonacci-taps",
        "--taps",
        dest="fibonacci_taps",
        default=None,
        metavar="WIDTH:MASK",
        help="Specify feedback via register width and Fibonacci tap bitmask (WIDTH:MASK).",
    )
    poly_parser.add_argument(
        "--step-poly",
        default="x",
        metavar="POLY",
        help="Step multiplier polynomial A(x) (default: 'x').",
    )
    poly_parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit structured JSON audit output to stdout.",
    )
    poly_parser.add_argument(
        "--require-primitive",
        action="store_true",
        help="CI gate: exit with code 2 if the polynomial is not primitive.",
    )
    poly_parser.add_argument(
        "--require-irreducible",
        action="store_true",
        help="CI gate: exit with code 2 if the polynomial is not irreducible.",
    )

    # 2. gf2-audit schedule
    sched_parser = subparsers.add_parser(
        "schedule",
        help="Audit multi-stream LFSR schedules for self-reuse and cross-stream collisions.",
    )
    sched_parser.add_argument(
        "--config",
        default=None,
        metavar="PATH",
        help="Path to JSON schedule configuration file.",
    )
    sched_parser.add_argument(
        "-f",
        "--feedback",
        default=None,
        metavar="POLY",
        help="Feedback polynomial (hex/int bitmask or GF(2)[x] expression in x).",
    )
    sched_parser.add_argument(
        "--fibonacci-taps",
        "--taps",
        dest="fibonacci_taps",
        default=None,
        metavar="WIDTH:MASK",
        help="Specify feedback via register width and Fibonacci tap bitmask (WIDTH:MASK).",
    )
    sched_parser.add_argument(
        "--mode",
        choices=("galois", "fibonacci"),
        default=None,
        help="LFSR state realization mode (default: galois).",
    )
    sched_parser.add_argument(
        "--step-poly",
        default=None,
        metavar="POLY",
        help="Step multiplier polynomial A(x) (default: 'x').",
    )
    sched_parser.add_argument(
        "-s",
        "--stream",
        dest="streams",
        action="append",
        default=None,
        metavar="NAME:SEED:BLOCKS",
        help="Repeatable stream specification NAME:SEED:BLOCKS.",
    )
    sched_parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit full JSON audit report to stdout.",
    )
    sched_parser.add_argument(
        "--no-cert",
        action="store_true",
        help="Omit proof-carrying certificate generation and payload.",
    )
    sched_parser.add_argument(
        "--verify-cert",
        action="store_true",
        default=False,
        help="Verify proof-carrying certificate (enabled by default unless --no-cert).",
    )
    sched_parser.add_argument(
        "--strict-cert",
        action="store_true",
        default=False,
        help="Require complete certificate proof (exit code 3 on PARTIAL / BUDGET_EXCEEDED).",
    )
    sched_parser.add_argument(
        "--fail-on-reuse",
        action="store_true",
        help=(
            "CI security gate: exit with code 2 on stream self-reuse, pair collision, "
            "or DLog budget exceeded."
        ),
    )
    sched_parser.add_argument(
        "--max-prime",
        default=None,
        metavar="INT",
        help="Override maximum prime subgroup order budget for discrete logarithms.",
    )

    # 3. gf2-audit verify
    verify_parser = subparsers.add_parser(
        "verify",
        help="Independently verify a serialized JSON schedule audit report and certificate.",
    )
    verify_parser.add_argument(
        "path",
        metavar="PATH",
        help="Path to JSON audit report artifact (or '-' to read from stdin).",
    )
    verify_parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Accept structurally valid partial certificates with BUDGET_EXCEEDED pairs.",
    )
    verify_parser.add_argument(
        "--max-degree",
        default=None,
        metavar="INT",
        help=f"Maximum polynomial degree accepted by verifier (default: {_DEFAULT_MAX_DEGREE}).",
    )
    verify_parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit structured JSON verification verdict to stdout.",
    )

    return parser


def _cmd_poly(args: argparse.Namespace) -> int:
    """Execute the ``gf2-audit poly`` subcommand."""
    if args.feedback is not None and args.fibonacci_taps is not None:
        raise _CliError("specify either <feedback> or --fibonacci-taps WIDTH:MASK, not both")
    if args.feedback is None and args.fibonacci_taps is None:
        raise _CliError(
            "missing feedback polynomial: provide <feedback> or --fibonacci-taps WIDTH:MASK"
        )

    feedback: int | str = (
        _parse_fibonacci_taps(args.fibonacci_taps)
        if args.fibonacci_taps is not None
        else str(args.feedback)
    )
    mode = _parse_mode(args.mode)
    audit = audit_polynomial(feedback, step_poly=str(args.step_poly), mode=mode)

    if args.as_json:
        print(json.dumps(audit.to_dict(), indent=2))
    else:
        print(_format_poly_report(audit))

    gate_failures: list[str] = []
    if args.require_irreducible and not audit.is_irreducible:
        gate_failures.append("polynomial is not irreducible")
    if args.require_primitive and not audit.is_primitive:
        gate_failures.append("polynomial is not primitive")

    if gate_failures:
        print(f"security gate failed: {'; '.join(gate_failures)}", file=sys.stderr)
        return EXIT_GATE_FAILED

    return EXIT_OK


def _resolve_schedule_spec(args: argparse.Namespace) -> ScheduleSpec:
    """Construct a :class:`ScheduleSpec` from either ``--config`` or inline CLI flags."""
    if args.config is not None:
        inline_used = any(
            opt is not None
            for opt in (
                args.feedback,
                args.fibonacci_taps,
                args.mode,
                args.step_poly,
                args.streams,
            )
        )
        if inline_used:
            raise _CliError(
                "cannot combine --config with inline specification flags "
                "(--feedback, --fibonacci-taps, --mode, --step-poly, --stream)"
            )
        return _load_schedule_config(str(args.config))

    if args.feedback is not None and args.fibonacci_taps is not None:
        raise _CliError("specify either --feedback or --fibonacci-taps WIDTH:MASK, not both")
    if args.feedback is None and args.fibonacci_taps is None:
        raise _CliError(
            "schedule requires --config PATH or --feedback POLY (or --fibonacci-taps WIDTH:MASK)"
        )

    feedback: int | str = (
        _parse_fibonacci_taps(args.fibonacci_taps)
        if args.fibonacci_taps is not None
        else str(args.feedback)
    )
    mode = _parse_mode(args.mode if args.mode is not None else "galois")
    step_poly = str(args.step_poly) if args.step_poly is not None else "x"
    raw_streams: Sequence[str] = args.streams if args.streams is not None else ()
    streams = [_parse_cli_stream(item) for item in raw_streams]

    return ScheduleSpec.create(
        feedback=feedback,
        streams=streams,
        step_poly=step_poly,
        mode=mode,
    )


def _cmd_schedule(args: argparse.Namespace) -> int:
    """Execute the ``gf2-audit schedule`` subcommand."""
    if args.no_cert and (args.verify_cert or args.strict_cert):
        raise _CliError("cannot combine --no-cert with --verify-cert or --strict-cert")

    max_prime = _DEFAULT_MAX_PRIME
    if args.max_prime is not None:
        max_prime = _parse_int_value(args.max_prime, "--max-prime")
        if max_prime < 1:
            raise _CliError("--max-prime must be >= 1")

    spec = _resolve_schedule_spec(args)
    include_cert = not bool(args.no_cert)
    should_verify_cert = not bool(args.no_cert)

    report = audit_schedule(
        spec,
        include_certificate=include_cert,
        max_prime=max_prime,
    )

    cert_errors: list[str] = []
    if should_verify_cert:
        if report.certificate is None:
            cert_errors = ["audit report did not include a certificate"]
            human_cert_status = "FAILED (1 error(s))"
            json_cert_status = "FAILED"
        else:
            verify_max_deg = max(_DEFAULT_MAX_DEGREE, report.polynomial.degree)
            strict_errors = verify_certificate(
                spec,
                report,
                report.certificate,
                allow_budget_exceeded=False,
                max_degree=verify_max_deg,
            )
            if not strict_errors:
                human_cert_status = "VERIFIED"
                json_cert_status = "VERIFIED"
            elif any(p.status == "BUDGET_EXCEEDED" for p in report.pairs):
                partial_errors = verify_certificate(
                    spec,
                    report,
                    report.certificate,
                    allow_budget_exceeded=True,
                    max_degree=verify_max_deg,
                )
                if not partial_errors:
                    human_cert_status = "PARTIAL (unproven BUDGET_EXCEEDED pairs)"
                    json_cert_status = "PARTIAL"
                    if args.strict_cert:
                        cert_errors = strict_errors
                else:
                    human_cert_status = f"FAILED ({len(partial_errors)} error(s))"
                    json_cert_status = "FAILED"
                    cert_errors = partial_errors
            else:
                human_cert_status = f"FAILED ({len(strict_errors)} error(s))"
                json_cert_status = "FAILED"
                cert_errors = strict_errors
    else:
        human_cert_status = "OMITTED (--no-cert)"
        json_cert_status = "UNVERIFIED"

    if args.as_json:
        payload: dict[str, Any] = {
            "spec": spec.to_dict(),
            "certificate_status": json_cert_status,
            **report.to_dict(),
        }
        if args.no_cert:
            payload.pop("certificate", None)
        print(json.dumps(payload, indent=2))
    else:
        print(_format_schedule_report(report, cert_status=human_cert_status))

    if cert_errors:
        for err in cert_errors:
            print(f"certificate verification failed: {err}", file=sys.stderr)
        return EXIT_CERT_FAILED

    if args.fail_on_reuse:
        gate_failures: list[str] = []
        for s_aud in report.streams:
            if s_aud.has_window_reuse:
                gate_failures.append(
                    f"stream {s_aud.name!r} self-reuses state at blocks {s_aud.first_self_reuse}"
                )
        for p_aud in report.pairs:
            if p_aud.status == "COLLISION":
                gate_failures.append(
                    f"pair ({p_aud.stream_a!r}, {p_aud.stream_b!r}) has COLLISION "
                    f"at blocks {p_aud.earliest_reuse}"
                )
            elif p_aud.status == "BUDGET_EXCEEDED":
                gate_failures.append(
                    f"pair ({p_aud.stream_a!r}, {p_aud.stream_b!r}) unproven (BUDGET_EXCEEDED)"
                )
        if gate_failures:
            print(f"security gate failed: {'; '.join(gate_failures)}", file=sys.stderr)
            return EXIT_GATE_FAILED

    return EXIT_OK


def _read_artifact_text(path_arg: str) -> str:
    """Read a JSON audit artifact from ``path_arg`` or ``stdin`` with a 64 MiB DoS cap."""
    if path_arg == "-":
        text = sys.stdin.read(_MAX_ARTIFACT_BYTES + 1)
        if len(text) > _MAX_ARTIFACT_BYTES:
            raise _CliError("audit artifact on stdin exceeds 64 MiB size limit")
        return text
    artifact_path = Path(path_arg)
    if not artifact_path.is_file():
        raise _CliError(f"audit artifact file not found: {path_arg}")
    if artifact_path.stat().st_size > _MAX_ARTIFACT_BYTES:
        raise _CliError("audit artifact file exceeds 64 MiB size limit")
    return artifact_path.read_text(encoding="utf-8")


def _cmd_verify(args: argparse.Namespace) -> int:
    """Execute the ``gf2-audit verify`` subcommand."""
    max_degree = _DEFAULT_MAX_DEGREE
    if args.max_degree is not None:
        max_degree = _parse_int_value(args.max_degree, "--max-degree")
        if max_degree < 1:
            raise _CliError("--max-degree must be >= 1")

    raw_text = _read_artifact_text(str(args.path))
    loaded: Any = json.loads(raw_text)
    if not isinstance(loaded, dict):
        raise _CliError("audit artifact JSON root must be an object")

    required_keys = {"spec", "polynomial", "streams", "pairs"}
    allowed_keys = required_keys | {"certificate", "certificate_status"}
    missing = required_keys - set(loaded)
    if missing:
        joined = ", ".join(sorted(missing))
        raise _CliError(f"audit artifact missing required key(s): {joined}")
    extra = set(loaded) - allowed_keys
    if extra:
        joined_extra = ", ".join(sorted(str(k) for k in extra))
        raise _CliError(f"audit artifact has unknown key(s): {joined_extra}")

    spec = ScheduleSpec.from_dict(loaded["spec"])
    report = AuditReport.from_dict(loaded)

    raw_cert = loaded.get("certificate")
    if raw_cert is None:
        missing_err = "audit artifact does not contain a certificate"
        if args.as_json:
            print(
                json.dumps(
                    {
                        "verified": False,
                        "certificate_status": "UNVERIFIED",
                        "errors": [missing_err],
                    },
                    indent=2,
                )
            )
        print(f"certificate verification failed: {missing_err}", file=sys.stderr)
        return EXIT_CERT_FAILED

    cert = AuditCertificate.from_dict(raw_cert)
    strict_errors = verify_certificate(
        spec,
        report,
        cert,
        allow_budget_exceeded=False,
        max_degree=max_degree,
    )
    if not strict_errors:
        if args.as_json:
            print(
                json.dumps(
                    {
                        "verified": True,
                        "certificate_status": "VERIFIED",
                        "errors": [],
                    },
                    indent=2,
                )
            )
        else:
            print("Certificate: VERIFIED")
        return EXIT_OK

    if any(p.status == "BUDGET_EXCEEDED" for p in report.pairs):
        partial_errors = verify_certificate(
            spec,
            report,
            cert,
            allow_budget_exceeded=True,
            max_degree=max_degree,
        )
        if not partial_errors and args.allow_partial:
            if args.as_json:
                print(
                    json.dumps(
                        {
                            "verified": False,
                            "partial_valid": True,
                            "certificate_status": "PARTIAL",
                            "errors": [],
                        },
                        indent=2,
                    )
                )
            else:
                print("Certificate: PARTIAL")
            return EXIT_OK
        errors = partial_errors if partial_errors else strict_errors
    else:
        errors = strict_errors

    if args.as_json:
        print(
            json.dumps(
                {
                    "verified": False,
                    "certificate_status": "FAILED",
                    "errors": errors,
                },
                indent=2,
            )
        )
    for err in errors:
        print(f"certificate verification failed: {err}", file=sys.stderr)
    return EXIT_CERT_FAILED


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``gf2-audit`` command-line tool."""
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return EXIT_OK if exc.code in (None, 0) else EXIT_INPUT_ERROR
    except _CliError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR

    try:
        if args.command == "poly":
            return _cmd_poly(args)
        if args.command == "schedule":
            return _cmd_schedule(args)
        if args.command == "verify":
            return _cmd_verify(args)
        raise _CliError(f"unrecognized command: {args.command!r}")
    except (
        _CliError,
        ValueError,
        TypeError,
        ZeroDivisionError,
        OSError,
        json.JSONDecodeError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())

"""Proof-carrying schedule audit certificates and independent reference verifier.

This module avoids importing arithmetic, factorization, primality, or discrete-logarithm
routines from sibling modules. All certificate checks execute through self-contained
reference bit-loop operations over ``GF(2)[x]`` and unconditional Lucas-Pratt primality proofs.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, TypeGuard

if TYPE_CHECKING:
    from .auditor import AuditReport, ScheduleSpec

CERT_VERSION: int = 1
_MAX_PRATT_STEPS: int = 4096
_REF_TERM_RE = re.compile(r"^x(?:\^|\*\*)(\d+)$")


@dataclass(frozen=True, slots=True)
class StreamCertificate:
    """Proof witness for an individual stream's pre-period and exact cycle period."""

    name: str
    galois_seed: int
    preperiod: int
    period: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize stream certificate to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "galois_seed": _encode_json_int(self.galois_seed),
            "preperiod": _encode_json_int(self.preperiod),
            "period": _encode_json_int(self.period),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StreamCertificate:
        """Strictly deserialize a :class:`StreamCertificate` from a mapping."""
        mapping = _expect_mapping(data, "StreamCertificate")
        _check_keys(mapping, _STREAM_CERT_KEYS, frozenset(), "StreamCertificate")
        return cls(
            name=_expect_str(mapping["name"], "StreamCertificate.name"),
            galois_seed=_expect_int(mapping["galois_seed"], "StreamCertificate.galois_seed"),
            preperiod=_expect_int(mapping["preperiod"], "StreamCertificate.preperiod"),
            period=_expect_int(mapping["period"], "StreamCertificate.period"),
        )


@dataclass(frozen=True, slots=True)
class PairCertificate:
    """Proof witness for two-stream collision or algebraic orbit disjointness."""

    stream_a: str
    stream_b: str
    verdict: PairVerdict
    transient_collisions: tuple[tuple[int, int], ...] = ()
    steady_offset: int | None = None
    steady_period: int | None = None
    factor_poly: int | None = None
    factor_exp: int | None = None
    val_a: int | None = None
    val_b: int | None = None
    order_mod_g: int | None = None
    lift_level: int | None = None
    base_dlog: int | None = None
    order_mod_level: int | None = None
    crt_factor_1: tuple[int, int] | None = None
    crt_factor_2: tuple[int, int] | None = None
    crt_dlog_1: int | None = None
    crt_period_1: int | None = None
    crt_dlog_2: int | None = None
    crt_period_2: int | None = None
    window_verified_free: bool = False
    budget_prime: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize pair certificate to a JSON-compatible dictionary."""
        return {
            "stream_a": self.stream_a,
            "stream_b": self.stream_b,
            "verdict": self.verdict,
            "transient_collisions": [
                [_encode_json_int(i), _encode_json_int(j)] for i, j in self.transient_collisions
            ],
            "steady_offset": (
                _encode_json_int(self.steady_offset) if self.steady_offset is not None else None
            ),
            "steady_period": (
                _encode_json_int(self.steady_period) if self.steady_period is not None else None
            ),
            "factor_poly": (
                _encode_json_int(self.factor_poly) if self.factor_poly is not None else None
            ),
            "factor_exp": (
                _encode_json_int(self.factor_exp) if self.factor_exp is not None else None
            ),
            "val_a": _encode_json_int(self.val_a) if self.val_a is not None else None,
            "val_b": _encode_json_int(self.val_b) if self.val_b is not None else None,
            "order_mod_g": (
                _encode_json_int(self.order_mod_g) if self.order_mod_g is not None else None
            ),
            "lift_level": (
                _encode_json_int(self.lift_level) if self.lift_level is not None else None
            ),
            "base_dlog": _encode_json_int(self.base_dlog) if self.base_dlog is not None else None,
            "order_mod_level": (
                _encode_json_int(self.order_mod_level) if self.order_mod_level is not None else None
            ),
            "crt_factor_1": (
                [_encode_json_int(self.crt_factor_1[0]), _encode_json_int(self.crt_factor_1[1])]
                if self.crt_factor_1 is not None
                else None
            ),
            "crt_factor_2": (
                [_encode_json_int(self.crt_factor_2[0]), _encode_json_int(self.crt_factor_2[1])]
                if self.crt_factor_2 is not None
                else None
            ),
            "crt_dlog_1": (
                _encode_json_int(self.crt_dlog_1) if self.crt_dlog_1 is not None else None
            ),
            "crt_period_1": (
                _encode_json_int(self.crt_period_1) if self.crt_period_1 is not None else None
            ),
            "crt_dlog_2": (
                _encode_json_int(self.crt_dlog_2) if self.crt_dlog_2 is not None else None
            ),
            "crt_period_2": (
                _encode_json_int(self.crt_period_2) if self.crt_period_2 is not None else None
            ),
            "window_verified_free": self.window_verified_free,
            "budget_prime": (
                _encode_json_int(self.budget_prime) if self.budget_prime is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PairCertificate:
        """Strictly deserialize a :class:`PairCertificate` from a mapping."""
        mapping = _expect_mapping(data, "PairCertificate")
        _check_keys(mapping, _PAIR_CERT_REQ_KEYS, _PAIR_CERT_OPT_KEYS, "PairCertificate")

        verdict_raw = _expect_str(mapping["verdict"], "PairCertificate.verdict")
        if verdict_raw not in _VALID_VERDICTS:
            raise ValueError(f"invalid pair certificate verdict: {verdict_raw!r}")
        verdict: PairVerdict = verdict_raw  # type: ignore[assignment]

        def _opt_int(key: str) -> int | None:
            return _expect_opt_int(mapping.get(key), f"PairCertificate.{key}")

        def _opt_pair(key: str) -> tuple[int, int] | None:
            val = mapping.get(key)
            return None if val is None else _expect_int_pair(val, f"PairCertificate.{key}")

        raw_tc = _expect_seq(
            mapping.get("transient_collisions", ()),
            "PairCertificate.transient_collisions",
        )
        transient = tuple(
            _expect_int_pair(item, f"PairCertificate.transient_collisions[{idx}]")
            for idx, item in enumerate(raw_tc)
        )

        wvf_raw = mapping.get("window_verified_free", False)
        wvf = _expect_bool(wvf_raw, "PairCertificate.window_verified_free")

        return cls(
            stream_a=_expect_str(mapping["stream_a"], "PairCertificate.stream_a"),
            stream_b=_expect_str(mapping["stream_b"], "PairCertificate.stream_b"),
            verdict=verdict,
            transient_collisions=transient,
            steady_offset=_opt_int("steady_offset"),
            steady_period=_opt_int("steady_period"),
            factor_poly=_opt_int("factor_poly"),
            factor_exp=_opt_int("factor_exp"),
            val_a=_opt_int("val_a"),
            val_b=_opt_int("val_b"),
            order_mod_g=_opt_int("order_mod_g"),
            lift_level=_opt_int("lift_level"),
            base_dlog=_opt_int("base_dlog"),
            order_mod_level=_opt_int("order_mod_level"),
            crt_factor_1=_opt_pair("crt_factor_1"),
            crt_factor_2=_opt_pair("crt_factor_2"),
            crt_dlog_1=_opt_int("crt_dlog_1"),
            crt_period_1=_opt_int("crt_period_1"),
            crt_dlog_2=_opt_int("crt_dlog_2"),
            crt_period_2=_opt_int("crt_period_2"),
            window_verified_free=wvf,
            budget_prime=_opt_int("budget_prime"),
        )


@dataclass(frozen=True, slots=True)
class AuditCertificate:
    """Complete proof-carrying certificate for a GF(2)[x] schedule audit."""

    version: int
    feedback: int
    step_poly: int
    mode: Literal["galois", "fibonacci"]
    factors: tuple[tuple[int, int], ...]
    unit_modulus: int
    nilpotent_modulus: int
    streams: tuple[StreamCertificate, ...]
    pairs: tuple[PairCertificate, ...]
    known_primes: tuple[int, ...] = ()
    pratt_certificates: tuple[tuple[int, int, tuple[tuple[int, int], ...]], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize certificate to a JSON-compatible dictionary."""
        return {
            "version": _encode_json_int(self.version),
            "feedback": _encode_json_int(self.feedback),
            "step_poly": _encode_json_int(self.step_poly),
            "mode": self.mode,
            "factors": [[_encode_json_int(g), _encode_json_int(e)] for g, e in self.factors],
            "unit_modulus": _encode_json_int(self.unit_modulus),
            "nilpotent_modulus": _encode_json_int(self.nilpotent_modulus),
            "streams": [s.to_dict() for s in self.streams],
            "pairs": [p.to_dict() for p in self.pairs],
            "known_primes": [_encode_json_int(p) for p in self.known_primes],
            "pratt_certificates": [
                [
                    _encode_json_int(p),
                    _encode_json_int(a),
                    [[_encode_json_int(q), _encode_json_int(e)] for q, e in q_exps],
                ]
                for p, a, q_exps in self.pratt_certificates
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AuditCertificate:
        """Strictly deserialize an :class:`AuditCertificate` from a mapping."""
        mapping = _expect_mapping(data, "AuditCertificate")
        _check_keys(mapping, _AUDIT_CERT_REQ_KEYS, _AUDIT_CERT_OPT_KEYS, "AuditCertificate")

        mode_raw = _expect_str(mapping["mode"], "AuditCertificate.mode")
        if mode_raw not in ("galois", "fibonacci"):
            raise ValueError(f"invalid schedule mode in certificate: {mode_raw!r}")
        mode: Literal["galois", "fibonacci"] = "galois" if mode_raw == "galois" else "fibonacci"

        raw_factors = _expect_seq(mapping["factors"], "AuditCertificate.factors")
        factors = tuple(
            _expect_int_pair(item, f"AuditCertificate.factors[{idx}]")
            for idx, item in enumerate(raw_factors)
        )

        raw_streams = _expect_seq(mapping["streams"], "AuditCertificate.streams")
        streams = tuple(StreamCertificate.from_dict(item) for item in raw_streams)

        raw_pairs = _expect_seq(mapping["pairs"], "AuditCertificate.pairs")
        pairs = tuple(PairCertificate.from_dict(item) for item in raw_pairs)

        raw_kp = _expect_seq(
            mapping.get("known_primes", ()),
            "AuditCertificate.known_primes",
        )
        known_primes = tuple(
            _expect_int(p, f"AuditCertificate.known_primes[{idx}]") for idx, p in enumerate(raw_kp)
        )

        raw_pratt = _expect_seq(
            mapping.get("pratt_certificates", ()),
            "AuditCertificate.pratt_certificates",
        )
        pratt_steps: list[tuple[int, int, tuple[tuple[int, int], ...]]] = []
        for idx, step_raw in enumerate(raw_pratt):
            step_seq = _expect_seq(step_raw, f"AuditCertificate.pratt_certificates[{idx}]")
            if len(step_seq) != 3:
                raise ValueError(
                    f"AuditCertificate.pratt_certificates[{idx}] must be a 3-element step"
                )
            p_val = _expect_int(
                step_seq[0],
                f"AuditCertificate.pratt_certificates[{idx}].p",
            )
            a_val = _expect_int(
                step_seq[1],
                f"AuditCertificate.pratt_certificates[{idx}].a",
            )
            q_seq = _expect_seq(
                step_seq[2],
                f"AuditCertificate.pratt_certificates[{idx}].factors",
            )
            q_exps = tuple(
                _expect_int_pair(
                    qe,
                    f"AuditCertificate.pratt_certificates[{idx}].factors[{j}]",
                )
                for j, qe in enumerate(q_seq)
            )
            pratt_steps.append((p_val, a_val, q_exps))

        return cls(
            version=_expect_int(mapping["version"], "AuditCertificate.version"),
            feedback=_expect_int(mapping["feedback"], "AuditCertificate.feedback"),
            step_poly=_expect_int(mapping["step_poly"], "AuditCertificate.step_poly"),
            mode=mode,
            factors=factors,
            unit_modulus=_expect_int(mapping["unit_modulus"], "AuditCertificate.unit_modulus"),
            nilpotent_modulus=_expect_int(
                mapping["nilpotent_modulus"],
                "AuditCertificate.nilpotent_modulus",
            ),
            streams=streams,
            pairs=pairs,
            known_primes=known_primes,
            pratt_certificates=tuple(pratt_steps),
        )


# Self-contained reference GF(2)[x] arithmetic and Lucas-Pratt verifier


class _UncertifiedCofactorError(ValueError):
    """Raised when an integer order has an unfactored cofactor outside certified_primes."""


def _ref_parse_poly(spec: int | str) -> int:
    """Reference parser for integer bitmasks or GF(2)[x] expressions in ``x``."""
    if _is_strict_int(spec):
        if spec < 0:
            raise ValueError("polynomial bitmask must be non-negative")
        return spec
    if not isinstance(spec, str):
        raise TypeError("polynomial spec must be int or str")
    text = spec.strip().lower()
    if not text:
        raise ValueError("empty polynomial specification")
    if "+" not in text and text != "x" and not text.startswith(("x^", "x*")):
        val = int(text, 0)
        if val < 0:
            raise ValueError("polynomial bitmask must be non-negative")
        return val
    acc = 0
    for raw_term in text.split("+"):
        term = raw_term.strip()
        if not term:
            raise ValueError(f"malformed polynomial expression: {spec!r}")
        if term == "0":
            continue
        if term == "1":
            acc ^= 1
        elif term == "x":
            acc ^= 2
        else:
            match = _REF_TERM_RE.match(term)
            if match is None:
                raise ValueError(f"invalid polynomial term {term!r}")
            acc ^= 1 << int(match.group(1))
    return acc


def _ref_format_poly(a: int) -> str:
    """Reference formatter producing canonical human-readable GF(2)[x] expressions."""
    if a == 0:
        return "0"
    parts: list[str] = []
    for k in range(a.bit_length() - 1, -1, -1):
        if (a >> k) & 1:
            parts.append("1" if k == 0 else ("x" if k == 1 else f"x^{k}"))
    return " + ".join(parts)


_REF_SQR_BYTE: tuple[int, ...] = tuple(
    sum(((b >> k) & 1) << (2 * k) for k in range(8)) for b in range(256)
)


def _ref_deg(a: int) -> int:
    return a.bit_length() - 1


def _ref_sqr(a: int) -> int:
    """Reference Frobenius square ``a(x)^2`` over GF(2)[x] via 8-bit spread lookup."""
    acc = 0
    shift = 0
    cur = a
    while cur:
        acc |= _REF_SQR_BYTE[cur & 0xFF] << shift
        cur >>= 8
        shift += 16
    return acc


def _ref_mul(a: int, b: int) -> int:
    """Schoolbook shift-and-XOR product over GF(2)[x]."""
    if a < b:
        a, b = b, a
    acc = 0
    cur = a
    rhs = b
    while rhs:
        if rhs & 1:
            acc ^= cur
        cur <<= 1
        rhs >>= 1
    return acc


def _ref_divmod(a: int, b: int) -> tuple[int, int]:
    """Schoolbook polynomial long division ``(q, r)`` over GF(2)[x]."""
    if b <= 0:
        raise ZeroDivisionError("division by zero polynomial")
    db = b.bit_length()
    q = 0
    rem = a
    while (bl := rem.bit_length()) >= db:
        shift = bl - db
        q |= 1 << shift
        rem ^= b << shift
    return q, rem


def _ref_mod(a: int, b: int) -> int:
    if b <= 0:
        raise ZeroDivisionError("division by zero polynomial")
    db = b.bit_length()
    rem = a
    while (bl := rem.bit_length()) >= db:
        rem ^= b << (bl - db)
    return rem


def _ref_poly_power(g: int, exp: int) -> int:
    acc = 1
    cur = g
    e = exp
    while e > 0:
        if e & 1:
            acc = _ref_mul(acc, cur)
        e >>= 1
        if e > 0:
            cur = _ref_sqr(cur)
    return acc


def _ref_powmod(a: int, exp: int, f: int) -> int:
    if f == 1:
        return 0
    if exp == 0:
        return 1
    base = _ref_mod(a, f)
    if base <= 1 or exp == 1:
        return base
    acc = base
    for bit_idx in range(exp.bit_length() - 2, -1, -1):
        acc = _ref_mod(_ref_sqr(acc), f)
        if (exp >> bit_idx) & 1:
            acc = _ref_mod(_ref_mul(acc, base), f)
    return acc


def _ref_gcd(a: int, b: int) -> int:
    x, y = a, b
    while y:
        x, y = y, _ref_mod(x, y)
    return x


def _ref_invmod(a: int, f: int) -> int:
    r0, r1 = _ref_mod(a, f), f
    s0, s1 = 1, 0
    while r1:
        q, r2 = _ref_divmod(r0, r1)
        r0, r1 = r1, r2
        s0, s1 = s1, s0 ^ _ref_mul(q, s1)
    if r0 != 1:
        raise ValueError("element is not invertible modulo f")
    return _ref_mod(s0, f)


def _ref_valuation(poly: int, g: int, max_exp: int) -> tuple[int, int]:
    ge = _ref_poly_power(g, max_exp)
    cur = _ref_mod(poly, ge)
    if cur == 0:
        return max_exp, 0
    v = 0
    while v < max_exp:
        q, r = _ref_divmod(cur, g)
        if r != 0:
            break
        cur = q
        v += 1
    return v, cur


def _ref_hankel_fib_to_galois(seed: int, f: int) -> int:
    """Direct Hankel matrix multiplication ``u_i = sum_j [x^{i+j+1}](f) * v_j (mod 2)``."""
    w = _ref_deg(f)
    mask = (1 << w) - 1
    out = 0
    for i in range(w):
        row = (f >> (i + 1)) & mask
        if (row & seed).bit_count() & 1:
            out |= 1 << i
    return out


def _ref_galois_to_fib(galois_state: int, f: int) -> int:
    """Solve ``H * v == u`` over GF(2) by back-substitution on the anti-triangular Hankel system."""
    w = _ref_deg(f)
    v = 0
    for i in range(w - 1, -1, -1):
        target_bit = (galois_state >> i) & 1
        j_pivot = w - 1 - i
        known_parity = 0
        for j in range(j_pivot):
            f_bit = (f >> (i + j + 1)) & 1
            v_bit = (v >> j) & 1
            known_parity ^= f_bit & v_bit
        if target_bit ^ known_parity:
            v |= 1 << j_pivot
    return v


def _ref_verify_pratt_certificates(
    pratt_certificates: object,
    max_degree: int,
) -> tuple[set[int], list[str]]:
    """Unconditionally certify odd primes via Lucas's Converse of Fermat's Little Theorem."""
    certified: set[int] = {2}
    errors: list[str] = []
    if not isinstance(pratt_certificates, tuple):
        return certified, ["pratt_certificates must be a tuple"]
    if len(pratt_certificates) > _MAX_PRATT_STEPS:
        return certified, [f"pratt_certificates exceeds maximum length {_MAX_PRATT_STEPS}"]

    max_prime_bits = max(max_degree + 2, 4098)

    for idx, step in enumerate(pratt_certificates):
        if not isinstance(step, tuple) or len(step) != 3:
            errors.append(f"pratt_certificates[{idx}]: step must be a 3-tuple")
            continue
        p, a, q_exps = step
        if not _is_strict_int(p) or not _is_strict_int(a):
            errors.append(f"pratt_certificates[{idx}]: prime and witness must be integers")
            continue
        if p <= 2 or (p & 1) == 0:
            errors.append(f"pratt_certificates[{idx}]: candidate {p} must be an odd integer > 2")
            continue
        if p.bit_length() > max_prime_bits:
            errors.append(
                f"pratt_certificates[{idx}]: candidate bit length exceeds bound {max_prime_bits}"
            )
            continue
        if not (2 <= a < p):
            errors.append(f"pratt_certificates[{idx}]: witness {a} must lie in [2, {p})")
            continue
        if not isinstance(q_exps, tuple) or len(q_exps) == 0:
            errors.append(f"pratt_certificates[{idx}]: p - 1 factorization must be non-empty")
            continue

        pm1 = p - 1
        max_exp_bound = pm1.bit_length()
        rem = pm1
        prev_q = 0
        q_list: list[int] = []
        step_ok = True

        for q_pair in q_exps:
            if not isinstance(q_pair, tuple) or len(q_pair) != 2:
                errors.append(f"pratt_certificates[{idx}]: factor entry must be a 2-tuple")
                step_ok = False
                break
            q, e = q_pair
            if not _is_strict_int(q) or not _is_strict_int(e):
                errors.append(f"pratt_certificates[{idx}]: factor (q, e) must be integers")
                step_ok = False
                break
            if q <= prev_q:
                errors.append(
                    f"pratt_certificates[{idx}]: prime factors of p - 1 must be strictly ascending"
                )
                step_ok = False
                break
            if q not in certified:
                errors.append(
                    f"pratt_certificates[{idx}]: prime divisor {q} of {p} - 1 is not yet certified"
                )
                step_ok = False
                break
            if e < 1 or e > max_exp_bound:
                errors.append(f"pratt_certificates[{idx}]: invalid exponent {e} for prime {q}")
                step_ok = False
                break
            for _ in range(e):
                quo, r_div = divmod(rem, q)
                if r_div != 0:
                    step_ok = False
                    break
                rem = quo
            if not step_ok:
                errors.append(f"pratt_certificates[{idx}]: {q}^{e} does not divide {p} - 1")
                break
            prev_q = q
            q_list.append(q)

        if not step_ok:
            continue
        if rem != 1:
            errors.append(f"pratt_certificates[{idx}]: product of q^e does not equal {p} - 1")
            continue
        if pow(a, pm1, p) != 1:
            errors.append(f"pratt_certificates[{idx}]: Fermat test a^(p - 1) == 1 (mod p) failed")
            continue
        if any(pow(a, pm1 // q, p) == 1 for q in q_list):
            errors.append(
                f"pratt_certificates[{idx}]: witness {a} does not have full order {p} - 1"
            )
            continue

        certified.add(p)

    return certified, errors


def _ref_certified_prime_factors(
    n: int,
    certified_primes_sorted: tuple[int, ...],
) -> tuple[int, ...]:
    """Return sorted distinct prime divisors of ``n >= 1`` over ``certified_primes_sorted``."""
    if n <= 1:
        return ()
    found: list[int] = []
    rem = n
    for p in certified_primes_sorted:
        if p > rem:
            break
        if rem % p == 0:
            found.append(p)
            rem //= p
            while rem % p == 0:
                rem //= p
    if rem != 1:
        raise _UncertifiedCofactorError("integer order has uncertified prime cofactor")
    return tuple(found)


def _ref_rabin_irreducible(g: int, certified_primes_sorted: tuple[int, ...]) -> bool:
    """Reference Rabin irreducibility test for ``g(x)`` over GF(2)."""
    d = _ref_deg(g)
    if d < 1:
        return False
    if d == 1:
        return True
    if (g & 1) == 0:
        return False
    for q in _ref_certified_prime_factors(d, certified_primes_sorted):
        h = 2
        for _ in range(d // q):
            h = _ref_mod(_ref_sqr(h), g)
        if _ref_gcd(h ^ 2, g) != 1:
            return False
    h_full = 2
    for _ in range(d):
        h_full = _ref_mod(_ref_sqr(h_full), g)
    return h_full == 2


def _ref_exact_order(
    base: int,
    g: int,
    exp: int,
    certified_primes_sorted: tuple[int, ...],
) -> int:
    """Compute and verify the exact multiplicative order of ``base`` modulo ``g^exp``."""
    d = _ref_deg(g)
    if d < 1 or exp < 1 or _ref_gcd(base, g) != 1:
        raise ValueError("invalid arguments to _ref_exact_order")
    o1 = (1 << d) - 1
    if _ref_powmod(base, o1, g) != 1:
        raise ValueError("base^(2^d - 1) != 1 mod g")
    for q in _ref_certified_prime_factors(o1, certified_primes_sorted):
        while o1 % q == 0 and _ref_powmod(base, o1 // q, g) == 1:
            o1 //= q
    if exp == 1:
        return o1
    mod_ge = _ref_poly_power(g, exp)
    cur = _ref_powmod(base, o1, mod_ge)
    order = o1
    max_lifts = (exp - 1).bit_length()
    lifts = 0
    while cur != 1:
        if lifts >= max_lifts:
            raise ValueError("prime-power multiplicative order failed to stabilize")
        cur = _ref_mod(_ref_sqr(cur), mod_ge)
        order <<= 1
        lifts += 1
    return order


def _ref_combined_window_metrics(
    transient: tuple[tuple[int, int], ...],
    mu_a: int,
    mu_b: int,
    max_a: int,
    max_b: int,
    d0: int | None,
    period: int | None,
) -> tuple[tuple[int, int] | None, int | None, tuple[int, int] | None, int]:
    """Independently compute ``(earliest, horizon, lex_first, total_count)`` via grid tiling."""
    candidates: list[tuple[int, int]] = list(transient)
    steady_count = 0
    if d0 is not None and period is not None:
        w_a = max(0, max_a - mu_a)
        w_b = max(0, max_b - mu_b)
        if w_a > 0 and w_b > 0:
            if d0 < w_a:
                candidates.append((mu_a + d0, mu_b))
            j0 = (-d0) % period
            if j0 < w_b:
                candidates.append((mu_a, mu_b + j0))
            q_a, r_a = divmod(w_a, period)
            q_b, r_b = divmod(w_b, period)
            corner = max(0, min(r_a - d0, r_b)) + (
                0 if d0 == 0 else max(0, min(r_a, r_b - (period - d0)))
            )
            steady_count = q_a * w_b + r_a * q_b + corner

    total_count = len(transient) + steady_count
    if total_count == 0 or not candidates:
        return None, None, None, 0

    earliest = min(candidates, key=lambda pair: (max(pair[0], pair[1]), pair[0], pair[1]))
    horizon = max(earliest[0], earliest[1])
    lex_first = min(candidates)
    return earliest, horizon, lex_first, total_count


def verify_certificate(
    spec: ScheduleSpec,
    report: AuditReport,
    cert: AuditCertificate,
    *,
    allow_budget_exceeded: bool = False,
    max_degree: int = 4096,
) -> list[str]:
    """Independently verify ``cert`` and ``report`` against ``spec``.

    Under default ``allow_budget_exceeded=False``, returns ``[]`` if and only if every
    polynomial, stream, and pair claim is algebraically proven valid within ``max_degree``.
    When ``allow_budget_exceeded=True``, validates all polynomial, stream, transient, and
    non-budget pair proofs while permitting unproven ``BUDGET_EXCEEDED`` pair records.
    """
    if not isinstance(allow_budget_exceeded, bool):
        return ["allow_budget_exceeded must be a bool"]
    if not _is_strict_int(max_degree) or max_degree < 1:
        return ["max_degree must be an integer >= 1"]

    container_errors = _validate_top_level_containers(spec, report, cert)
    if container_errors:
        return container_errors

    errors: list[str] = []

    if report.certificate is not None and report.certificate != cert:
        errors.append("report.certificate does not match supplied certificate")

    if cert.version != CERT_VERSION:
        errors.append(f"unsupported certificate version: {cert.version}")

    try:
        f = _ref_parse_poly(spec.feedback)
        step_a = _ref_parse_poly(spec.step_poly)
    except (TypeError, ValueError) as exc:
        return [f"invalid schedule specification polynomial: {exc}"]

    w = _ref_deg(f)
    if w < 1:
        return ["feedback polynomial must have degree >= 1"]
    if w > max_degree:
        return [f"feedback polynomial degree {w} exceeds max_degree={max_degree}"]
    if step_a <= 0:
        return ["step_poly must be non-zero"]
    step_deg = _ref_deg(step_a)
    if step_deg > max_degree:
        return [f"step_poly degree {step_deg} exceeds max_degree={max_degree}"]
    if spec.mode not in ("galois", "fibonacci"):
        return [f"invalid schedule mode: {spec.mode!r}"]
    if spec.mode == "fibonacci" and step_a != 2:
        return ["fibonacci mode requires step_poly == x (2)"]

    if cert.feedback != f:
        errors.append("certificate feedback polynomial does not match spec")
    if cert.step_poly != step_a:
        errors.append("certificate step_poly does not match spec")
    if cert.mode != spec.mode:
        errors.append("certificate mode does not match spec")

    # 0. Unconditional Lucas-Pratt primality verification
    certified_primes, pratt_errors = _ref_verify_pratt_certificates(
        cert.pratt_certificates,
        max_degree,
    )
    errors.extend(pratt_errors)

    for p in cert.known_primes:
        if not _is_strict_int(p) or p not in certified_primes:
            errors.append(f"known_primes contains uncertified prime entry: {p!r}")

    certified_primes_sorted = tuple(sorted(certified_primes))

    # 1. Factorization & nilpotent/unit modulus partition
    if not cert.factors:
        errors.append("certificate factorization is empty")
        return errors

    seen_factors: set[int] = set()
    prod_all = 1
    expected_unit = 1
    expected_nilp = 1
    deg_sum = 0
    factor_valid = True
    raw_factor_pairs: list[tuple[int, int]] = []

    for factor_item in cert.factors:
        if not isinstance(factor_item, tuple) or len(factor_item) != 2:
            errors.append(f"invalid factor tuple {factor_item!r}")
            factor_valid = False
            continue
        g, e = factor_item
        if not _is_strict_int(g) or not _is_strict_int(e) or g <= 1 or e < 1:
            errors.append(f"invalid factor entry ({g!r}, {e!r})")
            factor_valid = False
            continue
        if g in seen_factors:
            errors.append(f"duplicate factor polynomial 0x{g:x} in certificate")
            factor_valid = False
            continue
        seen_factors.add(g)
        d_g = _ref_deg(g)
        deg_sum += d_g * e
        if d_g * e > w or deg_sum > w:
            errors.append(f"factor 0x{g:x}^{e} degree exceeds feedback polynomial degree {w}")
            factor_valid = False
            continue
        try:
            irred_ok = _ref_rabin_irreducible(g, certified_primes_sorted)
        except _UncertifiedCofactorError as exc:
            errors.append(f"factor 0x{g:x} failed Rabin irreducibility check: {exc}")
            factor_valid = False
            continue
        if not irred_ok:
            errors.append(f"factor 0x{g:x} failed Rabin irreducibility check")
            factor_valid = False
            continue
        raw_factor_pairs.append((g, e))
        ge = _ref_poly_power(g, e)
        prod_all = _ref_mul(prod_all, ge)
        if _ref_gcd(step_a, g) == 1:
            expected_unit = _ref_mul(expected_unit, ge)
        elif _ref_mod(step_a, g) == 0:
            expected_nilp = _ref_mul(expected_nilp, ge)
        else:
            errors.append(f"factor 0x{g:x} neither divides nor is coprime to step_poly")
            factor_valid = False

    if prod_all != f:
        errors.append("product of certificate factors does not equal feedback polynomial")
        factor_valid = False
    if cert.unit_modulus < 1 or cert.unit_modulus != expected_unit:
        errors.append("certificate unit_modulus does not match product of coprime factors")
        factor_valid = False
    if cert.nilpotent_modulus < 1 or cert.nilpotent_modulus != expected_nilp:
        errors.append("certificate nilpotent_modulus does not match product of nilpotent factors")
        factor_valid = False
    if (
        cert.unit_modulus >= 1
        and cert.nilpotent_modulus >= 1
        and _ref_mul(cert.unit_modulus, cert.nilpotent_modulus) != f
    ):
        errors.append("unit_modulus * nilpotent_modulus != feedback")
        factor_valid = False
    if cert.unit_modulus >= 1 and _ref_gcd(step_a, cert.unit_modulus) != 1:
        errors.append("unit_modulus is not coprime to step_poly")
        factor_valid = False

    if not factor_valid:
        return errors

    canonical_factors = tuple(
        sorted(raw_factor_pairs, key=lambda item: (_ref_deg(item[0]), item[0]))
    )
    if cert.factors != canonical_factors:
        errors.append("certificate factors are not in canonical (deg(g), g) order")

    # Verify PolynomialAudit report fields against independent factorization
    poly_rep = report.polynomial
    if (
        not _is_strict_int(poly_rep.feedback)
        or not _is_strict_int(poly_rep.degree)
        or not _is_strict_int(poly_rep.step_poly)
        or poly_rep.feedback != f
        or poly_rep.degree != w
        or poly_rep.step_poly != step_a
    ):
        errors.append("report polynomial metadata does not match spec")
    if not isinstance(poly_rep.feedback_expr, str) or poly_rep.feedback_expr != _ref_format_poly(f):
        errors.append("report polynomial feedback_expr does not match canonical expression")
    if poly_rep.mode != spec.mode:
        errors.append("report polynomial mode does not match spec")
    if poly_rep.factors != canonical_factors:
        errors.append("report polynomial factors do not match canonical factorization")
    expected_nonsingular = _ref_gcd(step_a, f) == 1
    if not isinstance(poly_rep.is_nonsingular, bool) or (
        poly_rep.is_nonsingular != expected_nonsingular
    ):
        errors.append("report is_nonsingular mismatch")
    expected_nilp_deg = 0 if expected_nilp == 1 else _ref_deg(expected_nilp)
    if not _is_strict_int(poly_rep.nilpotent_degree) or (
        poly_rep.nilpotent_degree != expected_nilp_deg
    ):
        errors.append("report nilpotent_degree mismatch")
    if not isinstance(poly_rep.has_zero_attractor, bool) or (
        poly_rep.has_zero_attractor != (expected_nilp_deg > 0)
    ):
        errors.append("report has_zero_attractor mismatch")
    order_memo: dict[tuple[int, int, int], int] = {}

    def _cached_exact_order(base_val: int, g_val: int, exp_val: int) -> int:
        key = (base_val, g_val, exp_val)
        cached = order_memo.get(key)
        if cached is not None:
            return cached
        computed = _ref_exact_order(base_val, g_val, exp_val, certified_primes_sorted)
        order_memo[key] = computed
        return computed

    expected_irred = len(canonical_factors) == 1 and canonical_factors[0][1] == 1
    if not isinstance(poly_rep.is_irreducible, bool) or poly_rep.is_irreducible != expected_irred:
        errors.append("report is_irreducible mismatch")

    try:
        expected_prim = (
            expected_irred and (f & 1) == 1 and _cached_exact_order(2, f, 1) == ((1 << w) - 1)
        )
    except _UncertifiedCofactorError as exc:
        errors.append(str(exc))
        return errors

    if not isinstance(poly_rep.is_primitive, bool) or poly_rep.is_primitive != expected_prim:
        errors.append("report is_primitive mismatch")

    nilp_factors = [(g, e) for g, e in canonical_factors if _ref_mod(step_a, g) == 0]
    unit_factors = [(g, e) for g, e in canonical_factors if _ref_gcd(step_a, g) == 1]

    expected_max_pre = 0
    for g, e in nilp_factors:
        v_a = 0
        rem_a = step_a
        while True:
            q_a, r_a = _ref_divmod(rem_a, g)
            if r_a != 0:
                break
            rem_a = q_a
            v_a += 1
        expected_max_pre = max(expected_max_pre, (e + v_a - 1) // v_a)
    if not _is_strict_int(poly_rep.max_preperiod) or poly_rep.max_preperiod != expected_max_pre:
        errors.append("report max_preperiod mismatch")

    try:
        if unit_factors:
            comp_full_orders = [_cached_exact_order(step_a, g, e) for g, e in unit_factors]
            comp_base_orders = [_cached_exact_order(step_a, g, 1) for g, _ in unit_factors]
            expected_max_period = math.lcm(*comp_full_orders)
            expected_min_period = min(comp_base_orders)
        else:
            expected_max_period = 1
            expected_min_period = 1

        if (
            not _is_strict_int(poly_rep.max_cycle_period)
            or poly_rep.max_cycle_period != expected_max_period
        ):
            errors.append("report max_cycle_period mismatch")
        if (
            not _is_strict_int(poly_rep.min_nontrivial_cycle_period)
            or poly_rep.min_nontrivial_cycle_period != expected_min_period
        ):
            errors.append("report min_nontrivial_cycle_period mismatch")

        expected_weak: list[tuple[int, int, int, int]] = []
        for g, e in unit_factors:
            for k_lvl in range(1, e + 1):
                p_sub = _cached_exact_order(step_a, g, k_lvl)
                if p_sub < expected_max_period:
                    h_mod = _ref_poly_power(g, k_lvl)
                    sample_g, rem_g = _ref_divmod(f, h_mod)
                    if rem_g != 0:
                        errors.append("internal divisor mismatch on weak subspace")
                        continue
                    sample_state = (
                        sample_g if spec.mode == "galois" else _ref_galois_to_fib(sample_g, f)
                    )
                    expected_weak.append((h_mod, _ref_deg(h_mod), p_sub, sample_state))
    except _UncertifiedCofactorError as exc:
        errors.append(str(exc))
        return errors

    expected_weak.sort(key=lambda item: (item[2], item[0]))
    if not isinstance(poly_rep.weak_subspaces, tuple):
        errors.append("report weak_subspaces must be a tuple")
    else:
        actual_weak: list[tuple[int, int, int, int]] = []
        weak_types_ok = True
        for ws in poly_rep.weak_subspaces:
            if not (
                _is_strict_int(ws.factor_modulus)
                and _is_strict_int(ws.dimension)
                and _is_strict_int(ws.orbit_period)
                and _is_strict_int(ws.sample_state)
            ):
                weak_types_ok = False
                break
            actual_weak.append((ws.factor_modulus, ws.dimension, ws.orbit_period, ws.sample_state))
        if not weak_types_ok or actual_weak != expected_weak:
            errors.append("report weak_subspaces mismatch")

    # 2. Stream verification
    if len(cert.streams) != len(spec.streams) or len(report.streams) != len(spec.streams):
        errors.append("stream count mismatch across spec, report, and certificate")
        return errors

    seen_names: set[str] = set()
    stream_galois: dict[str, int] = {}
    stream_valid: dict[str, bool] = {}

    for spec_s, rep_s, cert_s in zip(spec.streams, report.streams, cert.streams, strict=True):
        if not isinstance(spec_s.name, str) or not spec_s.name:
            errors.append("stream specification name must be a non-empty string")
            continue
        if spec_s.name in seen_names:
            errors.append(f"duplicate stream name {spec_s.name!r}")
        seen_names.add(spec_s.name)

        if rep_s.name != spec_s.name or cert_s.name != spec_s.name:
            errors.append(f"stream name mismatch for {spec_s.name!r}")
            stream_valid[spec_s.name] = False
            continue

        if not _is_strict_int(spec_s.seed) or spec_s.seed < 0 or spec_s.seed >= (1 << w):
            errors.append(f"stream {spec_s.name!r}: seed out of range [0, 2^{w})")
            stream_valid[spec_s.name] = False
            continue
        if not _is_strict_int(spec_s.max_blocks) or spec_s.max_blocks < 0:
            errors.append(f"stream {spec_s.name!r}: max_blocks must be >= 0")
            stream_valid[spec_s.name] = False
            continue

        if (
            not _is_strict_int(rep_s.seed)
            or not _is_strict_int(rep_s.max_blocks)
            or rep_s.seed != spec_s.seed
            or rep_s.max_blocks != spec_s.max_blocks
        ):
            errors.append(f"stream {spec_s.name!r}: report seed/max_blocks mismatch")

        expected_s = (
            spec_s.seed if spec.mode == "galois" else _ref_hankel_fib_to_galois(spec_s.seed, f)
        )
        stream_galois[spec_s.name] = expected_s
        ok = True

        if not _is_strict_int(cert_s.galois_seed) or cert_s.galois_seed != expected_s:
            errors.append(f"stream {spec_s.name!r}: galois_seed mismatch")
            ok = False

        mu = cert_s.preperiod
        period = cert_s.period
        if (
            not _is_strict_int(mu)
            or not _is_strict_int(period)
            or mu < 0
            or mu > max_degree
            or period < 1
            or period.bit_length() > max(64, 2 * w)
        ):
            errors.append(
                f"stream {spec_s.name!r}: out-of-bounds preperiod={mu!r} or period={period!r}"
            )
            stream_valid[spec_s.name] = False
            continue

        if not _is_strict_int(rep_s.preperiod) or rep_s.preperiod != mu:
            errors.append(f"stream {spec_s.name!r}: report preperiod != certificate preperiod")
            ok = False
        if not _is_strict_int(rep_s.cycle_period) or rep_s.cycle_period != period:
            errors.append(f"stream {spec_s.name!r}: report cycle_period != certificate period")
            ok = False

        state_mu = _ref_mod(_ref_mul(_ref_powmod(step_a, mu, f), expected_s), f)
        state_mu_p = _ref_mod(_ref_mul(_ref_powmod(step_a, mu + period, f), expected_s), f)
        if state_mu_p != state_mu:
            errors.append(f"stream {spec_s.name!r}: A^(mu + P) * S != A^mu * S (mod f)")
            ok = False
        else:
            try:
                p_primes = _ref_certified_prime_factors(period, certified_primes_sorted)
            except _UncertifiedCofactorError as exc:
                errors.append(f"stream {spec_s.name!r}: {exc}")
                ok = False
            else:
                for q in p_primes:
                    state_sub = _ref_mod(
                        _ref_mul(_ref_powmod(step_a, mu + (period // q), f), expected_s),
                        f,
                    )
                    if state_sub == state_mu:
                        errors.append(
                            f"stream {spec_s.name!r}: period {period} is not minimal "
                            f"(divisible by {q})"
                        )
                        ok = False
                        break

        if mu > 0:
            state_prev = _ref_mod(_ref_mul(_ref_powmod(step_a, mu - 1, f), expected_s), f)
            state_prev_p = _ref_mod(
                _ref_mul(_ref_powmod(step_a, mu - 1 + period, f), expected_s),
                f,
            )
            if state_prev_p == state_prev:
                errors.append(f"stream {spec_s.name!r}: preperiod {mu} is not minimal")
                ok = False

        expected_collapse = (spec_s.seed != 0) and (_ref_mod(expected_s, expected_unit) == 0)
        if (
            not isinstance(rep_s.collapses_to_zero, bool)
            or rep_s.collapses_to_zero != expected_collapse
        ):
            errors.append(f"stream {spec_s.name!r}: collapses_to_zero mismatch")
            ok = False

        expected_reuse = (mu, mu + period) if (mu + period < spec_s.max_blocks) else None
        reuse_types_ok = rep_s.first_self_reuse is None or (
            isinstance(rep_s.first_self_reuse, tuple)
            and len(rep_s.first_self_reuse) == 2
            and _is_strict_int(rep_s.first_self_reuse[0])
            and _is_strict_int(rep_s.first_self_reuse[1])
        )
        if not reuse_types_ok or rep_s.first_self_reuse != expected_reuse:
            errors.append(f"stream {spec_s.name!r}: first_self_reuse mismatch")
            ok = False
        if not isinstance(rep_s.has_window_reuse, bool) or (
            rep_s.has_window_reuse != (expected_reuse is not None)
        ):
            errors.append(f"stream {spec_s.name!r}: has_window_reuse mismatch")
            ok = False

        stream_valid[spec_s.name] = ok

    # 3. Pairwise collision & obstruction verification
    n_streams = len(spec.streams)
    expected_pair_indices = [(ia, ib) for ia in range(n_streams) for ib in range(ia + 1, n_streams)]
    if len(cert.pairs) != len(expected_pair_indices) or len(report.pairs) != len(
        expected_pair_indices
    ):
        errors.append("pair count mismatch across spec, report, and certificate")
        return errors

    unit_factor_set = frozenset(unit_factors)
    cert_stream_map = {cs.name: cs for cs in cert.streams}

    def _pair_coord_type_ok(coord: object) -> bool:
        return coord is None or (
            isinstance(coord, tuple)
            and len(coord) == 2
            and _is_strict_int(coord[0])
            and _is_strict_int(coord[1])
        )

    for (ia, ib), rep_p, cert_p in zip(
        expected_pair_indices, report.pairs, cert.pairs, strict=True
    ):
        spec_a = spec.streams[ia]
        spec_b = spec.streams[ib]
        pair_label = f"pair ({spec_a.name!r}, {spec_b.name!r})"

        if (cert_p.stream_a, cert_p.stream_b) != (spec_a.name, spec_b.name) or (
            rep_p.stream_a,
            rep_p.stream_b,
        ) != (spec_a.name, spec_b.name):
            errors.append(f"{pair_label}: stream name ordering mismatch")
            continue

        if not (stream_valid.get(spec_a.name, False) and stream_valid.get(spec_b.name, False)):
            errors.append(f"{pair_label}: cannot verify pair with invalid stream certificate")
            continue

        cs_a = cert_stream_map[spec_a.name]
        cs_b = cert_stream_map[spec_b.name]
        mu_a, p_a = cs_a.preperiod, cs_a.period
        mu_b, p_b = cs_b.preperiod, cs_b.period
        if mu_a > w or mu_b > w:
            errors.append(f"{pair_label}: preperiod exceeds polynomial degree {w}")
            continue

        sa = stream_galois[spec_a.name]
        sb = stream_galois[spec_b.name]

        # Recompute transient collisions directly on [0, min(N_a, mu_a)) x [0, min(N_b, mu_b))
        lim_a = min(spec_a.max_blocks, mu_a)
        lim_b = min(spec_b.max_blocks, mu_b)
        b_transient_map: dict[int, list[int]] = {}
        cur_b = sb
        for j_idx in range(lim_b):
            b_transient_map.setdefault(cur_b, []).append(j_idx)
            if j_idx + 1 < lim_b:
                cur_b = _ref_mod(_ref_mul(step_a, cur_b), f)

        expected_transient_list: list[tuple[int, int]] = []
        cur_a = sa
        for i_idx in range(lim_a):
            for j_idx in b_transient_map.get(cur_a, ()):
                expected_transient_list.append((i_idx, j_idx))
            if i_idx + 1 < lim_a:
                cur_a = _ref_mod(_ref_mul(step_a, cur_a), f)
        expected_transient = tuple(expected_transient_list)

        tc_types_ok = isinstance(cert_p.transient_collisions, tuple) and all(
            isinstance(item, tuple)
            and len(item) == 2
            and _is_strict_int(item[0])
            and _is_strict_int(item[1])
            for item in cert_p.transient_collisions
        )
        if not tc_types_ok or cert_p.transient_collisions != expected_transient:
            errors.append(f"{pair_label}: transient_collisions mismatch")

        sa_steady = (
            0
            if expected_unit == 1
            else _ref_mod(
                _ref_mul(_ref_powmod(step_a, mu_a, expected_unit), sa),
                expected_unit,
            )
        )
        sb_steady = (
            0
            if expected_unit == 1
            else _ref_mod(
                _ref_mul(_ref_powmod(step_a, mu_b, expected_unit), sb),
                expected_unit,
            )
        )

        rep_metrics_types_ok = (
            isinstance(rep_p.same_steady_orbit, bool)
            and (rep_p.steady_phase_offset is None or _is_strict_int(rep_p.steady_phase_offset))
            and (rep_p.shared_steady_period is None or _is_strict_int(rep_p.shared_steady_period))
            and _pair_coord_type_ok(rep_p.earliest_reuse)
            and (
                rep_p.earliest_reuse_horizon is None or _is_strict_int(rep_p.earliest_reuse_horizon)
            )
            and _pair_coord_type_ok(rep_p.lexicographical_first)
            and _is_strict_int(rep_p.window_collision_count)
        )
        if not rep_metrics_types_ok:
            errors.append(f"{pair_label}: malformed field types on PairAudit")
            continue

        verdict = cert_p.verdict
        if verdict == "STEADY_ORBIT":
            d0 = cert_p.steady_offset
            p_steady = cert_p.steady_period
            if not _is_strict_int(d0) or not _is_strict_int(p_steady):
                errors.append(f"{pair_label}: STEADY_ORBIT missing steady_offset/steady_period")
                continue
            if p_steady != p_a or p_steady != p_b:
                errors.append(f"{pair_label}: steady_period does not match stream periods")
            if not (0 <= d0 < p_steady):
                errors.append(f"{pair_label}: steady_offset out of [0, steady_period)")
            lhs = (
                0
                if expected_unit == 1
                else _ref_mod(
                    _ref_mul(_ref_powmod(step_a, max(0, d0), expected_unit), sa_steady),
                    expected_unit,
                )
            )
            if lhs != sb_steady:
                errors.append(f"{pair_label}: A^steady_offset * S'_a != S'_b (mod unit_modulus)")

            exp_earliest, exp_horizon, exp_lex, exp_count = _ref_combined_window_metrics(
                expected_transient,
                mu_a,
                mu_b,
                spec_a.max_blocks,
                spec_b.max_blocks,
                d0 if 0 <= d0 < p_steady else 0,
                p_steady if p_steady >= 1 else 1,
            )
            exp_status = "COLLISION" if exp_count > 0 else "WINDOW_FREE"

            if rep_p.same_steady_orbit is not True:
                errors.append(f"{pair_label}: report same_steady_orbit must be True")
            if rep_p.steady_phase_offset != d0:
                errors.append(f"{pair_label}: report steady_phase_offset mismatch")
            if rep_p.shared_steady_period != p_steady:
                errors.append(f"{pair_label}: report shared_steady_period mismatch")
            if rep_p.obstruction is not None:
                errors.append(f"{pair_label}: report obstruction must be None on STEADY_ORBIT")
            if rep_p.status != exp_status:
                errors.append(f"{pair_label}: report status mismatch")
            if rep_p.earliest_reuse != exp_earliest:
                errors.append(f"{pair_label}: report earliest_reuse mismatch")
            if rep_p.earliest_reuse_horizon != exp_horizon:
                errors.append(f"{pair_label}: report earliest_reuse_horizon mismatch")
            if rep_p.lexicographical_first != exp_lex:
                errors.append(f"{pair_label}: report lexicographical_first mismatch")
            if rep_p.window_collision_count != exp_count:
                errors.append(f"{pair_label}: report window_collision_count mismatch")

        elif verdict in (
            "VALUATION_MISMATCH",
            "COSET_DISJOINT",
            "LIFT_OBSTRUCTION",
            "CRT_INCONSISTENT",
        ):
            exp_earliest, exp_horizon, exp_lex, exp_count = _ref_combined_window_metrics(
                expected_transient,
                mu_a,
                mu_b,
                spec_a.max_blocks,
                spec_b.max_blocks,
                None,
                None,
            )
            exp_status = "COLLISION" if exp_count > 0 else "DISJOINT"

            if rep_p.same_steady_orbit is not False:
                errors.append(f"{pair_label}: report same_steady_orbit must be False")
            if rep_p.steady_phase_offset is not None or rep_p.shared_steady_period is not None:
                errors.append(f"{pair_label}: disjoint orbit cannot report steady offset/period")
            if rep_p.obstruction != verdict:
                errors.append(f"{pair_label}: report obstruction mismatch")
            if rep_p.status != exp_status:
                errors.append(f"{pair_label}: report status mismatch")
            if rep_p.earliest_reuse != exp_earliest:
                errors.append(f"{pair_label}: report earliest_reuse mismatch")
            if rep_p.earliest_reuse_horizon != exp_horizon:
                errors.append(f"{pair_label}: report earliest_reuse_horizon mismatch")
            if rep_p.lexicographical_first != exp_lex:
                errors.append(f"{pair_label}: report lexicographical_first mismatch")
            if rep_p.window_collision_count != exp_count:
                errors.append(f"{pair_label}: report window_collision_count mismatch")

            if verdict == "VALUATION_MISMATCH":
                g_obs = cert_p.factor_poly
                e_obs = cert_p.factor_exp
                if (
                    not _is_strict_int(g_obs)
                    or not _is_strict_int(e_obs)
                    or (g_obs, e_obs) not in unit_factor_set
                ):
                    errors.append(f"{pair_label}: invalid unit factor in VALUATION_MISMATCH")
                    continue
                if _ref_mod(expected_unit, _ref_poly_power(g_obs, e_obs)) != 0:
                    errors.append(f"{pair_label}: factor power does not divide unit_modulus")
                    continue
                va, _ = _ref_valuation(sa_steady, g_obs, e_obs)
                vb, _ = _ref_valuation(sb_steady, g_obs, e_obs)
                if (
                    not _is_strict_int(cert_p.val_a)
                    or not _is_strict_int(cert_p.val_b)
                    or cert_p.val_a != va
                    or cert_p.val_b != vb
                    or va == vb
                ):
                    errors.append(f"{pair_label}: VALUATION_MISMATCH witness invalid")

            elif verdict == "COSET_DISJOINT":
                g_obs = cert_p.factor_poly
                e_obs = cert_p.factor_exp
                o1 = cert_p.order_mod_g
                if (
                    not _is_strict_int(g_obs)
                    or not _is_strict_int(e_obs)
                    or not _is_strict_int(o1)
                    or (g_obs, e_obs) not in unit_factor_set
                ):
                    errors.append(f"{pair_label}: invalid unit factor/order in COSET_DISJOINT")
                    continue
                va, qa = _ref_valuation(sa_steady, g_obs, e_obs)
                vb, qb = _ref_valuation(sb_steady, g_obs, e_obs)
                if (
                    not _is_strict_int(cert_p.val_a)
                    or not _is_strict_int(cert_p.val_b)
                    or cert_p.val_a != va
                    or cert_p.val_b != vb
                    or va != vb
                    or va >= e_obs
                ):
                    errors.append(f"{pair_label}: COSET_DISJOINT valuation check failed")
                    continue
                try:
                    exact_o1 = _cached_exact_order(step_a, g_obs, 1)
                except _UncertifiedCofactorError as exc:
                    errors.append(f"{pair_label}: {exc}")
                    continue
                if o1 != exact_o1:
                    errors.append(f"{pair_label}: COSET_DISJOINT order_mod_g is not exact")
                    continue
                qa_inv = _ref_invmod(_ref_mod(qa, g_obs), g_obs)
                ratio = _ref_mod(_ref_mul(_ref_mod(qb, g_obs), qa_inv), g_obs)
                if _ref_powmod(ratio, o1, g_obs) == 1:
                    errors.append(f"{pair_label}: COSET_DISJOINT ratio^o1 == 1 (mod g)")

            elif verdict == "LIFT_OBSTRUCTION":
                g_obs = cert_p.factor_poly
                e_obs = cert_p.factor_exp
                o1 = cert_p.order_mod_g
                m_lvl = cert_p.lift_level
                d1 = cert_p.base_dlog
                ord_lvl = cert_p.order_mod_level
                if (
                    not _is_strict_int(g_obs)
                    or not _is_strict_int(e_obs)
                    or not _is_strict_int(o1)
                    or not _is_strict_int(m_lvl)
                    or not _is_strict_int(d1)
                    or not _is_strict_int(ord_lvl)
                    or (g_obs, e_obs) not in unit_factor_set
                ):
                    errors.append(f"{pair_label}: incomplete LIFT_OBSTRUCTION witness")
                    continue
                va, qa = _ref_valuation(sa_steady, g_obs, e_obs)
                vb, qb = _ref_valuation(sb_steady, g_obs, e_obs)
                if (
                    not _is_strict_int(cert_p.val_a)
                    or not _is_strict_int(cert_p.val_b)
                    or cert_p.val_a != va
                    or cert_p.val_b != vb
                    or va != vb
                    or va >= e_obs
                ):
                    errors.append(f"{pair_label}: LIFT_OBSTRUCTION valuation check failed")
                    continue
                if not (1 < m_lvl <= e_obs - va):
                    errors.append(f"{pair_label}: LIFT_OBSTRUCTION invalid lift_level={m_lvl}")
                    continue
                try:
                    exact_o1 = _cached_exact_order(step_a, g_obs, 1)
                    exact_t = _cached_exact_order(step_a, g_obs, m_lvl)
                except _UncertifiedCofactorError as exc:
                    errors.append(f"{pair_label}: {exc}")
                    continue
                if o1 != exact_o1 or ord_lvl != exact_t or exact_t % exact_o1 != 0:
                    errors.append(f"{pair_label}: LIFT_OBSTRUCTION exact order mismatch")
                    continue
                if not (0 <= d1 < exact_o1):
                    errors.append(f"{pair_label}: LIFT_OBSTRUCTION base_dlog out of range")
                    continue
                lhs_g = _ref_mod(_ref_mul(_ref_powmod(step_a, d1, g_obs), qa), g_obs)
                if lhs_g != _ref_mod(qb, g_obs):
                    errors.append(f"{pair_label}: LIFT_OBSTRUCTION base congruence mod g failed")
                    continue
                g_m = _ref_poly_power(g_obs, m_lvl)
                qb_m = _ref_mod(qb, g_m)
                for j_lift in range(exact_t // exact_o1):
                    cand = d1 + exact_o1 * j_lift
                    lhs_m = _ref_mod(_ref_mul(_ref_powmod(step_a, cand, g_m), qa), g_m)
                    if lhs_m == qb_m:
                        errors.append(
                            f"{pair_label}: LIFT_OBSTRUCTION refuted by lifted exponent {cand}"
                        )
                        break

            elif verdict == "CRT_INCONSISTENT":
                cf1 = cert_p.crt_factor_1
                cf2 = cert_p.crt_factor_2
                d1 = cert_p.crt_dlog_1
                n1 = cert_p.crt_period_1
                d2 = cert_p.crt_dlog_2
                n2 = cert_p.crt_period_2
                if (
                    not isinstance(cf1, tuple)
                    or len(cf1) != 2
                    or not isinstance(cf2, tuple)
                    or len(cf2) != 2
                    or not _is_strict_int(cf1[0])
                    or not _is_strict_int(cf1[1])
                    or not _is_strict_int(cf2[0])
                    or not _is_strict_int(cf2[1])
                    or not _is_strict_int(d1)
                    or not _is_strict_int(n1)
                    or not _is_strict_int(d2)
                    or not _is_strict_int(n2)
                ):
                    errors.append(f"{pair_label}: incomplete CRT_INCONSISTENT witness")
                    continue
                g1, e1 = cf1
                g2, e2 = cf2
                if g1 == g2 or (g1, e1) not in unit_factor_set or (g2, e2) not in unit_factor_set:
                    errors.append(f"{pair_label}: CRT_INCONSISTENT requires distinct unit factors")
                    continue
                va1, qa1 = _ref_valuation(sa_steady, g1, e1)
                vb1, qb1 = _ref_valuation(sb_steady, g1, e1)
                va2, qa2 = _ref_valuation(sa_steady, g2, e2)
                vb2, qb2 = _ref_valuation(sb_steady, g2, e2)
                if va1 != vb1 or va1 >= e1 or va2 != vb2 or va2 >= e2:
                    errors.append(f"{pair_label}: CRT_INCONSISTENT valuation check failed")
                    continue
                try:
                    exact_n1 = _cached_exact_order(step_a, g1, e1 - va1)
                    exact_n2 = _cached_exact_order(step_a, g2, e2 - va2)
                except _UncertifiedCofactorError as exc:
                    errors.append(f"{pair_label}: {exc}")
                    continue
                if n1 != exact_n1 or n2 != exact_n2:
                    errors.append(f"{pair_label}: CRT_INCONSISTENT component period mismatch")
                    continue
                if not (0 <= d1 < n1) or not (0 <= d2 < n2):
                    errors.append(f"{pair_label}: CRT_INCONSISTENT component dlog out of range")
                    continue
                mod1 = _ref_poly_power(g1, e1 - va1)
                mod2 = _ref_poly_power(g2, e2 - va2)
                if _ref_mod(_ref_mul(_ref_powmod(step_a, d1, mod1), qa1), mod1) != _ref_mod(
                    qb1, mod1
                ):
                    errors.append(f"{pair_label}: CRT_INCONSISTENT congruence 1 failed")
                    continue
                if _ref_mod(_ref_mul(_ref_powmod(step_a, d2, mod2), qa2), mod2) != _ref_mod(
                    qb2, mod2
                ):
                    errors.append(f"{pair_label}: CRT_INCONSISTENT congruence 2 failed")
                    continue
                if (d1 - d2) % math.gcd(n1, n2) == 0:
                    errors.append(f"{pair_label}: CRT_INCONSISTENT congruences are compatible")

        elif verdict == "BUDGET_EXCEEDED":
            if rep_p.status != "BUDGET_EXCEEDED":
                errors.append(f"{pair_label}: BUDGET_EXCEEDED report status mismatch")
            if rep_p.obstruction != "BUDGET_EXCEEDED":
                errors.append(f"{pair_label}: BUDGET_EXCEEDED report obstruction mismatch")
            if rep_p.same_steady_orbit is not False:
                errors.append(f"{pair_label}: BUDGET_EXCEEDED cannot claim same_steady_orbit")
            if rep_p.steady_phase_offset is not None or rep_p.shared_steady_period is not None:
                errors.append(f"{pair_label}: BUDGET_EXCEEDED cannot report steady offset/period")
            if not _is_strict_int(cert_p.budget_prime) or cert_p.budget_prime < 2:
                errors.append(f"{pair_label}: BUDGET_EXCEEDED requires budget_prime >= 2")
            if not isinstance(cert_p.window_verified_free, bool):
                errors.append(f"{pair_label}: BUDGET_EXCEEDED window_verified_free must be bool")
            elif (
                cert_p.window_verified_free
                and spec_a.max_blocks > mu_a
                and spec_b.max_blocks > mu_b
                and sa_steady == sb_steady
            ):
                errors.append(
                    f"{pair_label}: window_verified_free cannot be True when steady states collide"
                )

            exp_earliest, exp_horizon, exp_lex, exp_count = _ref_combined_window_metrics(
                expected_transient,
                mu_a,
                mu_b,
                spec_a.max_blocks,
                spec_b.max_blocks,
                None,
                None,
            )
            if rep_p.earliest_reuse != exp_earliest:
                errors.append(f"{pair_label}: BUDGET_EXCEEDED report earliest_reuse mismatch")
            if rep_p.earliest_reuse_horizon != exp_horizon:
                errors.append(
                    f"{pair_label}: BUDGET_EXCEEDED report earliest_reuse_horizon mismatch"
                )
            if rep_p.lexicographical_first != exp_lex:
                errors.append(
                    f"{pair_label}: BUDGET_EXCEEDED report lexicographical_first mismatch"
                )
            if rep_p.window_collision_count != exp_count:
                errors.append(
                    f"{pair_label}: BUDGET_EXCEEDED report window_collision_count mismatch"
                )

            if not allow_budget_exceeded:
                errors.append(
                    f"unproven {pair_label}: DLog prime subgroup exceeded max_prime budget"
                )

        else:
            errors.append(f"{pair_label}: unrecognized verdict {verdict!r}")

    return errors


# Schema and container validation helpers

_JSON_INT_HEX_BIT_THRESHOLD: int = 12000

PairVerdict = Literal[
    "STEADY_ORBIT",
    "VALUATION_MISMATCH",
    "COSET_DISJOINT",
    "LIFT_OBSTRUCTION",
    "CRT_INCONSISTENT",
    "BUDGET_EXCEEDED",
]

_VALID_VERDICTS: frozenset[str] = frozenset(
    {
        "STEADY_ORBIT",
        "VALUATION_MISMATCH",
        "COSET_DISJOINT",
        "LIFT_OBSTRUCTION",
        "CRT_INCONSISTENT",
        "BUDGET_EXCEEDED",
    }
)
_HEX_INT_RE = re.compile(r"^-?0[xX][0-9a-fA-F]+$")


# Strict serialization and schema validation helpers


def _is_strict_int(val: object) -> TypeGuard[int]:
    return isinstance(val, int) and not isinstance(val, bool)


def _encode_json_int(val: int) -> int | str:
    if not _is_strict_int(val):
        raise TypeError(f"expected int, got {type(val).__name__}")
    if val.bit_length() <= _JSON_INT_HEX_BIT_THRESHOLD:
        return val
    return f"-0x{-val:x}" if val < 0 else f"0x{val:x}"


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


def _expect_seq(val: object, label: str) -> Sequence[Any]:
    if isinstance(val, (str, bytes, bytearray)) or not isinstance(val, Sequence):
        raise ValueError(f"{label} must be a list or tuple, got {type(val).__name__}")
    return val


def _expect_int_pair(val: object, label: str) -> tuple[int, int]:
    seq = _expect_seq(val, label)
    if len(seq) != 2:
        raise ValueError(f"{label} must be a 2-element sequence, got length {len(seq)}")
    return (_expect_int(seq[0], f"{label}[0]"), _expect_int(seq[1], f"{label}[1]"))


# Certificate data structures

_STREAM_CERT_KEYS: frozenset[str] = frozenset({"name", "galois_seed", "preperiod", "period"})
_PAIR_CERT_REQ_KEYS: frozenset[str] = frozenset({"stream_a", "stream_b", "verdict"})
_PAIR_CERT_OPT_KEYS: frozenset[str] = frozenset(
    {
        "transient_collisions",
        "steady_offset",
        "steady_period",
        "factor_poly",
        "factor_exp",
        "val_a",
        "val_b",
        "order_mod_g",
        "lift_level",
        "base_dlog",
        "order_mod_level",
        "crt_factor_1",
        "crt_factor_2",
        "crt_dlog_1",
        "crt_period_1",
        "crt_dlog_2",
        "crt_period_2",
        "window_verified_free",
        "budget_prime",
    }
)
_AUDIT_CERT_REQ_KEYS: frozenset[str] = frozenset(
    {
        "version",
        "feedback",
        "step_poly",
        "mode",
        "factors",
        "unit_modulus",
        "nilpotent_modulus",
        "streams",
        "pairs",
    }
)
_AUDIT_CERT_OPT_KEYS: frozenset[str] = frozenset({"known_primes", "pratt_certificates"})


def _validate_top_level_containers(
    spec: object,
    report: object,
    cert: object,
) -> list[str]:
    """Defensively validate top-level container attributes and types before verification."""
    if not isinstance(cert, AuditCertificate):
        return ["cert must be an AuditCertificate instance"]
    for attr in ("feedback", "streams", "step_poly", "mode"):
        if not hasattr(spec, attr):
            return [f"spec missing required attribute {attr!r}"]
    for attr in ("polynomial", "streams", "pairs", "certificate"):
        if not hasattr(report, attr):
            return [f"report missing required attribute {attr!r}"]

    errs: list[str] = []
    if not _is_strict_int(cert.version):
        errs.append("certificate version must be an integer")
    if not _is_strict_int(cert.feedback):
        errs.append("certificate feedback must be an integer")
    if not _is_strict_int(cert.step_poly):
        errs.append("certificate step_poly must be an integer")
    if cert.mode not in ("galois", "fibonacci"):
        errs.append(f"invalid certificate mode: {cert.mode!r}")
    if not isinstance(cert.factors, tuple):
        errs.append("certificate factors must be a tuple")
    if not _is_strict_int(cert.unit_modulus) or not _is_strict_int(cert.nilpotent_modulus):
        errs.append("certificate unit_modulus and nilpotent_modulus must be integers")
    if not isinstance(cert.streams, tuple) or not all(
        isinstance(cs, StreamCertificate) for cs in cert.streams
    ):
        errs.append("certificate streams must be a tuple of StreamCertificate")
    if not isinstance(cert.pairs, tuple) or not all(
        isinstance(cp, PairCertificate) for cp in cert.pairs
    ):
        errs.append("certificate pairs must be a tuple of PairCertificate")
    if not isinstance(cert.known_primes, tuple):
        errs.append("certificate known_primes must be a tuple")
    if not isinstance(getattr(spec, "streams", None), tuple):
        errs.append("spec.streams must be a tuple")
    if not isinstance(getattr(report, "streams", None), tuple):
        errs.append("report.streams must be a tuple")
    if not isinstance(getattr(report, "pairs", None), tuple):
        errs.append("report.pairs must be a tuple")
    return errs

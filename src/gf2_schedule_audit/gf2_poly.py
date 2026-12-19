"""Bit-packed polynomial arithmetic over GF(2)[x] and Galois/Fibonacci LFSR transforms.

A polynomial a(x) = sum_{k>=0} a_k x^k in GF(2)[x] is represented as a non-negative
Python ``int`` whose k-th bit equals a_k. The zero polynomial is ``0`` with degree ``-1``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from functools import lru_cache

X: int = 2

_TRANS_PACK8: bytes = bytes.maketrans(b"01", b"\x00\x01")
_TRANS_UNPACK8: bytes = bytes(48 + (i & 1) for i in range(256))
_TRANS_UNPACK4: dict[int, int] = str.maketrans("0123456789abcdef", "0101010101010101")
_TERM_RE = re.compile(r"^x(?:\^|\*\*)(\d+)$")


def deg(a: int) -> int:
    """Return the degree of ``a``, or ``-1`` for the zero polynomial."""
    if a < 0:
        raise ValueError("GF(2)[x] polynomial representative must be non-negative")
    return a.bit_length() - 1


def mul(a: int, b: int) -> int:
    """Carry-less product ``a(x) * b(x)`` in GF(2)[x]."""
    if a < 0 or b < 0:
        raise ValueError("GF(2)[x] polynomial representative must be non-negative")
    if not a or not b:
        return 0
    la = a.bit_length()
    lb = b.bit_length()
    lo = la if la < lb else lb
    if lo == 1:
        return b if a == 1 else a
    if lo <= 15:
        prod4 = int(format(a, "b"), 16) * int(format(b, "b"), 16)
        return int(format(prod4, "x").translate(_TRANS_UNPACK4), 2)
    if lo <= 255:
        ka = int.from_bytes(format(a, "b").encode("ascii").translate(_TRANS_PACK8), "big")
        kb = int.from_bytes(format(b, "b").encode("ascii").translate(_TRANS_PACK8), "big")
        nbytes = la + lb - 1
        return int((ka * kb).to_bytes(nbytes, "big").translate(_TRANS_UNPACK8), 2)
    half = (la if la > lb else lb) >> 1
    mask = (1 << half) - 1
    a0, a1 = a & mask, a >> half
    b0, b1 = b & mask, b >> half
    z0 = mul(a0, b0)
    z2 = mul(a1, b1)
    z1 = mul(a0 ^ a1, b0 ^ b1) ^ z0 ^ z2
    return z0 ^ (z1 << half) ^ (z2 << (2 * half))


def sqr(a: int) -> int:
    """Frobenius square ``a(x)^2`` in GF(2)[x] via base-4 bit spreading."""
    if a < 0:
        raise ValueError("GF(2)[x] polynomial representative must be non-negative")
    if a <= 1:
        return a
    return int(format(a, "b"), 4)


def divmod_poly(a: int, b: int) -> tuple[int, int]:
    """Return ``(q, r)`` with ``a = q * b + r`` in GF(2)[x] and ``deg(r) < deg(b)``."""
    if a < 0 or b < 0:
        raise ValueError("GF(2)[x] polynomial representative must be non-negative")
    if b == 0:
        raise ZeroDivisionError("polynomial division by zero in GF(2)[x]")
    db = b.bit_length()
    q = 0
    while a.bit_length() >= db:
        shift = a.bit_length() - db
        q |= 1 << shift
        a ^= b << shift
    return q, a


def mod(a: int, b: int) -> int:
    """Return ``a(x) mod b(x)`` in GF(2)[x]."""
    if a < 0 or b < 0:
        raise ValueError("GF(2)[x] polynomial representative must be non-negative")
    if b == 0:
        raise ZeroDivisionError("polynomial modulo by zero in GF(2)[x]")
    db = b.bit_length()
    while a.bit_length() >= db:
        a ^= b << (a.bit_length() - db)
    return a


def exact_div(a: int, b: int) -> int:
    """Return ``a / b`` in GF(2)[x], raising ``ValueError`` if ``b`` does not divide ``a``."""
    q, r = divmod_poly(a, b)
    if r != 0:
        raise ValueError("polynomial division is not exact")
    return q


def gcd(a: int, b: int) -> int:
    """Monic greatest common divisor of ``a`` and ``b`` in GF(2)[x]."""
    if a < 0 or b < 0:
        raise ValueError("GF(2)[x] polynomial representative must be non-negative")
    while b:
        a, b = b, mod(a, b)
    return a


def xgcd(a: int, b: int) -> tuple[int, int, int]:
    """Extended Euclidean algorithm returning ``(g, s, t)`` with ``s*a + t*b = g``."""
    if a < 0 or b < 0:
        raise ValueError("GF(2)[x] polynomial representative must be non-negative")
    r0, r1 = a, b
    s0, s1 = 1, 0
    t0, t1 = 0, 1
    while r1:
        q, r2 = divmod_poly(r0, r1)
        r0, r1 = r1, r2
        s0, s1 = s1, s0 ^ mul(q, s1)
        t0, t1 = t1, t0 ^ mul(q, t1)
    return r0, s0, t0


def deriv(a: int) -> int:
    """Formal derivative ``a'(x)`` over GF(2) (even-degree terms vanish)."""
    if a < 0:
        raise ValueError("GF(2)[x] polynomial representative must be non-negative")
    if a <= 1:
        return 0
    odd_part = a >> 1
    bits = format(odd_part, "b")
    # Keep bit positions 0, 2, 4, ... of odd_part, mapped to x^0, x^2, x^4, ...
    # In big-endian binary string, bit 0 is the rightmost character.
    kept_rev = bits[::-2]
    res_bits = "0".join(kept_rev)[::-1]
    return int(res_bits, 2)


def is_square(a: int) -> bool:
    """Return True iff ``a(x)`` is a perfect square in GF(2)[x] (i.e. ``a'(x) == 0``)."""
    return deriv(a) == 0


def sqrt_poly(a: int) -> int:
    """Exact Frobenius square root of a square polynomial ``a(x)`` in GF(2)[x]."""
    if a < 0:
        raise ValueError("GF(2)[x] polynomial representative must be non-negative")
    if a <= 1:
        return a
    bits = format(a, "b")
    if (len(bits) & 1) == 0:
        raise ValueError("polynomial has odd degree and is not a square in GF(2)[x]")
    root = int(bits[::2], 2)
    if sqr(root) != a:
        raise ValueError("polynomial has odd-exponent terms and is not a square in GF(2)[x]")
    return root


def bit_reverse(value: int, width: int) -> int:
    """Reverse the lowest ``width`` bits of ``value``."""
    if width < 0:
        raise ValueError("width must be non-negative")
    if value < 0 or value >= (1 << width):
        raise ValueError(f"value must lie in [0, 2^{width})")
    if width == 0:
        return 0
    return int(format(value, f"0{width}b")[::-1], 2)


def reciprocal(a: int, degree_bound: int | None = None) -> int:
    """Reciprocal polynomial ``x^n * a(1/x)`` where ``n`` defaults to ``deg(a)``."""
    if a < 0:
        raise ValueError("GF(2)[x] polynomial representative must be non-negative")
    if a == 0:
        if degree_bound is not None and degree_bound < 0:
            raise ValueError("degree_bound must be non-negative")
        return 0
    d = deg(a)
    n = d if degree_bound is None else degree_bound
    if n < d:
        raise ValueError("degree_bound cannot be smaller than deg(a)")
    return bit_reverse(a, n + 1)


def mulmod(a: int, b: int, f: int) -> int:
    """Return ``(a * b) mod f`` in GF(2)[x]."""
    if f <= 0:
        raise ZeroDivisionError("modulus polynomial must be non-zero")
    if f == 1:
        return 0
    return GF2Modulus.of(f).mul(mod(a, f), mod(b, f))


def powmod(a: int, exp: int, f: int) -> int:
    """Return ``a^exp mod f`` in GF(2)[x] for ``exp >= 0``."""
    if exp < 0:
        raise ValueError("exponent must be non-negative")
    if f <= 0:
        raise ZeroDivisionError("modulus polynomial must be non-zero")
    if f == 1:
        return 0
    return GF2Modulus.of(f).pow(a, exp)


def invmod(a: int, f: int) -> int:
    """Multiplicative inverse of ``a`` modulo ``f`` in GF(2)[x]."""
    if f <= 1:
        raise ValueError("modulus must have degree >= 1")
    g, s, _ = xgcd(mod(a, f), f)
    if g != 1:
        raise ValueError("polynomial is not invertible modulo f")
    return mod(s, f)


class GF2Modulus:
    """Immutable precomputed byte-table reduction and windowed exponentiation in GF(2)[x]/(f)."""

    __slots__ = ("_mask", "_rem", "_rtable", "_sparse_gap", "_tap_shifts", "degree", "f")

    f: int
    degree: int
    _mask: int
    _rem: int
    _sparse_gap: bool
    _tap_shifts: tuple[int, ...] | None
    _rtable: tuple[int, ...]

    def __init__(self, f: int) -> None:
        if isinstance(f, bool) or not isinstance(f, int) or f <= 1:
            raise ValueError("GF2Modulus requires an integer polynomial with deg(f) >= 1")
        df = f.bit_length() - 1
        rem = f ^ (1 << df)
        mask = (1 << df) - 1

        # Byte reduction table: t[c] = (c * x^df) mod f for 0 <= c < 256.
        base: list[int] = []
        v = rem
        for _ in range(8):
            base.append(v)
            v <<= 1
            if (v >> df) & 1:
                v ^= f
        table = [0] * 256
        for bit in range(8):
            b_val = base[bit]
            half = 1 << bit
            for prev in range(half):
                table[half | prev] = table[prev] ^ b_val

        sparse_gap = (df - rem.bit_length()) >= 8
        tap_shifts: tuple[int, ...] | None = None
        if sparse_gap and rem.bit_count() <= 8:
            shifts: list[int] = []
            tmp = rem
            while tmp:
                low = tmp & -tmp
                shifts.append(low.bit_length() - 1)
                tmp ^= low
            tap_shifts = tuple(shifts)

        object.__setattr__(self, "f", f)
        object.__setattr__(self, "degree", df)
        object.__setattr__(self, "_mask", mask)
        object.__setattr__(self, "_rem", rem)
        object.__setattr__(self, "_sparse_gap", (df - rem.bit_length()) >= 16)
        object.__setattr__(self, "_tap_shifts", tap_shifts)
        object.__setattr__(self, "_rtable", tuple(table))

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("GF2Modulus instances are immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("GF2Modulus instances are immutable")

    @staticmethod
    @lru_cache(maxsize=256)
    def of(f: int) -> GF2Modulus:
        """Return a cached ``GF2Modulus`` instance (bounded LRU cache)."""
        return GF2Modulus(f)

    def reduce(self, a: int) -> int:
        """Reduce ``a`` modulo ``self.f``."""
        if a < 0:
            raise ValueError("polynomial representative must be non-negative")
        df = self.degree
        if not (a >> df):
            return a
        mask = self._mask
        tap_shifts = self._tap_shifts
        if tap_shifts is not None:
            while hi := (a >> df):
                a &= mask
                for s in tap_shifts:
                    a ^= hi << s
            return a
        rtable = self._rtable
        df8 = df + 8
        if self._sparse_gap:
            rem = self._rem
            while a.bit_length() > df8:
                a = (a & mask) ^ mul(a >> df, rem)
        else:
            while (bl := a.bit_length()) > df8:
                shift = bl - df8
                top_byte = a >> (df + shift)
                a ^= (top_byte << (df + shift)) ^ (rtable[top_byte] << shift)
        top = a >> df
        if top:
            return (a & mask) ^ rtable[top]
        return a

    def mul(self, a: int, b: int) -> int:
        """Return ``(a * b) mod f``."""
        return self.reduce(mul(a, b))

    def sqr(self, a: int) -> int:
        """Return ``a^2 mod f``."""
        return self.reduce(sqr(a))

    def pow(self, a: int, exp: int) -> int:
        """Return ``a^exp mod f`` using adaptive binary / 4-bit windowed Frobenius squaring."""
        if exp < 0:
            raise ValueError("exponent must be non-negative")
        base = self.reduce(a)
        if exp == 0:
            return 1
        if base <= 1 or exp == 1:
            return base
        if exp.bit_count() <= 16:
            acc = base
            for bit_idx in range(exp.bit_length() - 2, -1, -1):
                acc = self.sqr(acc)
                if (exp >> bit_idx) & 1:
                    acc = self.mul(acc, base)
            return acc
        win = [1, base]
        for _ in range(14):
            win.append(self.mul(win[-1], base))
        acc = 1
        nibbles = (exp.bit_length() + 3) // 4
        for idx in range(nibbles - 1, -1, -1):
            if acc != 1:
                acc = self.sqr(self.sqr(self.sqr(self.sqr(acc))))
            dgt = (exp >> (4 * idx)) & 0xF
            if dgt:
                acc = win[dgt] if acc == 1 else self.mul(acc, win[dgt])
        return acc

    def inv(self, a: int) -> int:
        """Return ``a^-1 mod f``, raising ``ValueError`` if ``gcd(a, f) != 1``."""
        return invmod(a, self.f)

    def fixed_multiplier(self, constant: int) -> Callable[[int], int]:
        """Compile a byte-table linear operator ``x -> (constant * x) mod f``."""
        df = self.degree
        f = self.f
        v = self.reduce(constant)
        nbytes = (df + 7) // 8
        basis: list[int] = []
        for _ in range(8 * nbytes):
            basis.append(v)
            v <<= 1
            if (v >> df) & 1:
                v ^= f
        byte_tabs: list[tuple[int, ...]] = []
        for offset in range(0, len(basis), 8):
            tab = [0] * 256
            for bit in range(8):
                b_val = basis[offset + bit]
                half = 1 << bit
                for prev in range(half):
                    tab[half | prev] = tab[prev] ^ b_val
            byte_tabs.append(tuple(tab))
        tabs_tuple = tuple(byte_tabs)
        reduce_fn = self.reduce
        limit = 1 << df

        def _apply(val: int) -> int:
            if not (0 <= val < limit):
                if val < 0:
                    raise ValueError("polynomial representative must be non-negative")
                val = reduce_fn(val)
            acc = 0
            for tab in tabs_tuple:
                if not val:
                    break
                acc ^= tab[val & 0xFF]
                val >>= 8
            return acc

        return _apply

    def __eq__(self, other: object) -> bool:
        return isinstance(other, GF2Modulus) and self.f == other.f

    def __hash__(self) -> int:
        return hash(self.f)

    def __repr__(self) -> str:
        return f"GF2Modulus(0x{self.f:x})"


# Galois <-> Fibonacci LFSR state isomorphism and reference stepping


def galois_step(state: int, feedback: int) -> int:
    """Advance a width-w Galois LFSR state by one step: ``(x * state) mod feedback``."""
    w = deg(feedback)
    if w < 1:
        raise ValueError("feedback polynomial must have degree >= 1")
    if state < 0 or state >= (1 << w):
        raise ValueError(f"state must lie in [0, 2^{w})")
    nxt = state << 1
    if (nxt >> w) & 1:
        nxt ^= feedback
    return nxt


def fibonacci_step(state: int, feedback: int) -> int:
    """Advance a width-w right-shift Fibonacci LFSR with characteristic polynomial ``feedback``.

    For ``feedback = x^w + sum_{k=0}^{w-1} c_k x^k``, bit ``k`` of ``state`` shifts to ``k - 1``
    and the new MSB ``b'_{w-1} =bigoplus_{k=0}^{w-1} c_k b_k``.
    """
    w = deg(feedback)
    if w < 1:
        raise ValueError("feedback polynomial must have degree >= 1")
    if state < 0 or state >= (1 << w):
        raise ValueError(f"state must lie in [0, 2^{w})")
    taps = feedback & ((1 << w) - 1)
    parity = (state & taps).bit_count() & 1
    return (state >> 1) | (parity << (w - 1))


def fibonacci_taps_to_poly(width: int, tap_mask: int) -> int:
    """Build characteristic polynomial ``x^width + tap_mask`` from a width-bit Fibonacci tap mask.

    ``tap_mask`` uses bit ``k`` (``0 <= k < width``) for the feedback tap on stage ``k`` (where
    stage ``0`` is the outgoing LSB and stage ``width - 1`` is the incoming MSB).
    """
    if width < 1:
        raise ValueError("register width must be >= 1")
    if tap_mask < 0 or tap_mask >= (1 << width):
        raise ValueError(f"tap_mask must lie in [0, 2^{width})")
    return (1 << width) | tap_mask


def fibonacci_to_galois_state(state: int, feedback: int) -> int:
    """Map Fibonacci LFSR state ``v`` to Galois state ``u = H * v`` with ``H * C_f^T = C_f * H``.

    The Hankel similarity matrix ``H_{i,j} = [x^{i+j+1}] f(x)`` is invertible over GF(2) for every
    monic degree-w polynomial ``f`` (including reducible and singular ``f(0) == 0`` polynomials),
    so ``galois_step(H(v), f) == H(fibonacci_step(v, f))`` holds identically for all states ``v``.
    """
    w = deg(feedback)
    if w < 1:
        raise ValueError("feedback polynomial must have degree >= 1")
    if state < 0 or state >= (1 << w):
        raise ValueError(f"state must lie in [0, 2^{w})")
    rev_state = bit_reverse(state, w)
    return mul(feedback, rev_state) >> w


def galois_to_fibonacci_state(state: int, feedback: int) -> int:
    """Inverse Hankel map ``v = H^-1 * u`` from Galois LFSR state to Fibonacci LFSR state."""
    w = deg(feedback)
    if w < 1:
        raise ValueError("feedback polynomial must have degree >= 1")
    if state < 0 or state >= (1 << w):
        raise ValueError(f"state must lie in [0, 2^{w})")
    f_recip = reciprocal(feedback, w)
    xw = 1 << w
    f_recip_inv = invmod(f_recip, xw)
    rev_u = bit_reverse(state, w)
    return mul(f_recip_inv, rev_u) & (xw - 1)


# Formatting & parsing helpers


def from_exponents(exponents: Iterable[int]) -> int:
    """Construct a GF(2)[x] polynomial by XOR-summing ``x^k`` over ``exponents``."""
    acc = 0
    for k in exponents:
        if k < 0:
            raise ValueError("exponent cannot be negative")
        acc ^= 1 << k
    return acc


def to_exponents(a: int) -> tuple[int, ...]:
    """Return nonzero term exponents of ``a`` in strictly descending order."""
    if a < 0:
        raise ValueError("polynomial representative must be non-negative")
    if a == 0:
        return ()
    bits = format(a, "b")
    top = len(bits) - 1
    return tuple(top - idx for idx, ch in enumerate(bits) if ch == "1")


def format_poly(a: int) -> str:
    """Format ``a`` as a human-readable polynomial such as ``'x^128 + x^7 + x^2 + x + 1'``."""
    exps = to_exponents(a)
    if not exps:
        return "0"
    parts: list[str] = []
    for k in exps:
        if k == 0:
            parts.append("1")
        elif k == 1:
            parts.append("x")
        else:
            parts.append(f"x^{k}")
    return " + ".join(parts)


def parse_poly(spec: str | int) -> int:
    """Parse an integer bitmask, hex/bin literal, or algebraic expression in ``x``."""
    if isinstance(spec, int) and not isinstance(spec, bool):
        if spec < 0:
            raise ValueError("polynomial bitmask must be non-negative")
        return spec
    if not isinstance(spec, str):
        raise TypeError("polynomial spec must be int or str")
    text = spec.strip()
    if not text:
        raise ValueError("empty polynomial specification")
    lowered = text.lower()
    if "+" not in lowered and lowered != "x" and not lowered.startswith(("x^", "x*")):
        try:
            val = int(lowered, 0)
        except ValueError as exc:
            raise ValueError(f"invalid integer polynomial literal: {spec!r}") from exc
        if val < 0:
            raise ValueError("polynomial bitmask must be non-negative")
        return val

    acc = 0
    for raw_term in lowered.split("+"):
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
            m = _TERM_RE.match(term)
            if not m:
                raise ValueError(f"invalid polynomial term {raw_term.strip()!r} in {spec!r}")
            acc ^= 1 << int(m.group(1))
    return acc

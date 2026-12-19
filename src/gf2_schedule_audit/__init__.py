"""Algebraic auditing of LFSR tweak and masking schedules over GF(2)[x]."""

from .gf2_poly import (
    GF2Modulus,
    X,
    bit_reverse,
    deg,
    deriv,
    divmod_poly,
    exact_div,
    fibonacci_step,
    fibonacci_taps_to_poly,
    fibonacci_to_galois_state,
    format_poly,
    from_exponents,
    galois_step,
    galois_to_fibonacci_state,
    gcd,
    invmod,
    is_square,
    mod,
    mul,
    mulmod,
    parse_poly,
    powmod,
    reciprocal,
    sqr,
    sqrt_poly,
    to_exponents,
    xgcd,
)

__version__ = "0.1.0"

# gf2-schedule-audit

Algebraic auditing of Galois and Fibonacci LFSR tweak, counter, and masking schedules over
$\mathbb{F}_2[x]$, paired with an independent reference certificate verifier.

Requires Python 3.11+ standard library only (zero runtime dependencies).

## Scope

Linear recurrences over $\mathbb{F}_2$ drive XEX / IEEE P1619 XTS-AES sector-tweak generators
($T_{i+1} = x \cdot T_i \bmod (x^{128} + x^7 + x^2 + x + 1)$), polynomial universal-hash and
stream-whitening masks ($S_{i+1} = A(x) \cdot S_i \bmod f(x)$), and multi-stream hardware tap
registers initialized from distinct domain seeds. Given a monic degree-$w$ feedback polynomial
$f(x)$, non-zero step multiplier $A(x)$, realization mode (`galois` or right-shift `fibonacci`),
and stream windows $(S^{(r)}, N_r)$, `gf2-schedule-audit` determines:

1. **Polynomial structure**: canonical characteristic-2 factorization, singularity
   ($f(0) = 0$ or $\gcd(A, f) \ne 1$), maximum nilpotent pre-period, exact minimum and maximum
   cycle periods, and proper invariant weak subspaces.
2. **Per-stream trajectory bounds**: minimal pre-period $\mu_r$, minimal cycle period $P_r$,
   zero-attractor collapse, and earliest in-window self-reuse $(\mu_r, \mu_r + P_r)$.
3. **Pairwise collision & orbit separation**: exact collision count, earliest-horizon reuse
   $\arg\min_{(i,j)} (\max(i, j), i, j)$, and lexicographically first reuse on
   $[0, N_a) \times [0, N_b)$, or an algebraic witness certifying steady-orbit disjointness.

## Algebraic Model

- **Galois $\leftrightarrow$ Fibonacci Hankel Conjugacy (`gf2_poly`)**: A width-$w$ right-shift
  Fibonacci register with companion matrix $C_f^{\mathsf{T}}$ satisfies
  $H \cdot C_f^{\mathsf{T}} = C_f \cdot H$ under the anti-upper-triangular Hankel matrix
  $H_{i,j} = [x^{i+j+1}] f(x)$. Because $f$ is monic, $H$ has ones along its anti-diagonal
  ($\det_{\mathbb{F}_2}(H) = 1$) for every monic $f$, including reducible, repeated-root, and
  singular $f(0) = 0$ polynomials.
- **Nilpotent-Unit Split & Transient/Steady Separation (`auditor`)**: Factoring
  $f(x) = f_{\text{nilp}}(x) \cdot f_{\text{unit}}(x)$ into prime powers dividing $A(x)$ versus
  coprime to $A(x)$ isolates transient steps from purely periodic components. Under a
  deterministic transition map, every successor of a periodic state remains periodic; a
  transient state at step $t < \mu$ therefore cannot equal any periodic state without making
  step $t$ periodic and contradicting the minimal pre-period $\mu$. Cross-stream collisions
  partition strictly into the finite transient prefix
  $[0, \min(N_a, \mu_a)) \times [0, \min(N_b, \mu_b))$ and the steady periodic suffix
  $[\mu_a, N_a) \times [\mu_b, N_b)$.
- **Subgroup Discrete Logarithms & Characteristic-2 Hensel Lifting (`dlog_crt`)**: On each
  coprime primary factor $g(x)^e$, steady states are reduced by their $g$-adic valuation $v_g$;
  discrete logarithms in $\langle A \bmod g \rangle \subseteq (\mathbb{F}_2[x]/(g))^\times$ of
  order $o_1 = \operatorname{ord}_g(A)$ are solved via Pohlig-Hellman, table-cached BSGS
  ($q \le 2^{25}$), and $O(1)$-memory 16-branch Teske Pollard-Rho (bounded by `max_prime`,
  default $2^{38}$). Solutions lift from $g^m$ to $g^{m'}$ ($m' = \min(2m, k)$) via Hensel
  doubling. In characteristic $2$, when $g(x) \mid A'(x)$ the multiplicative order can
  stabilize across an initial lift rather than doubling at every step—for example,
  $\operatorname{ord}_{g^2}(A) = \operatorname{ord}_g(A) = 3$ for $A(x) = x^2 + 1$ modulo
  $(x^2 + x + 1)^2$—so each step tests $A^{N_m} \equiv 1 \pmod{g^{m'}}$ explicitly before
  testing lifted candidates $\{d_m\}$ or $\{d_m, d_m + N_m\}$.
- **Generalized Non-Coprime CRT & Window Counting (`dlog_crt`)**: Component congruences
  $d \equiv d_r \pmod{n_r}$ are merged via non-coprime CRT; because
  $\gcd(2^{d_1} - 1, 2^{d_2} - 1) = 2^{\gcd(d_1, d_2)} - 1$, distinct irreducible factors share
  nontrivial period divisors whenever $\gcd(d_1, d_2) > 1$. Steady collisions
  $(i - j) \equiv d_0 \pmod P$ on $[0, W_a) \times [0, W_b)$ are counted in $O(1)$ arithmetic.

## Trust Model & Independent Reference Verifier (`cert.py`)

`audit_schedule(spec)` emits a serializable `AuditCertificate` (`to_dict` / `from_dict`, with
hex encoding for arbitrary-width integers). The independent reference verifier (`cert.py`)
imports no arithmetic, factorization, primality, or discrete-logarithm routines from sibling
modules. Its trusted computing base is the Python runtime and `cert.py` itself:

- **Resource bounds**: Rejects $\deg(f) > \text{max\_degree}$ or
  $\deg(A) > \text{max\_degree}$ (default `max_degree=4096`) and caps `pratt_certificates` at
  $4096$ steps before running schoolbook polynomial arithmetic.
- **Unconditional Lucas-Pratt primality proofs**: Certifies every odd prime in
  `pratt_certificates` from base prime $2$ via Lucas's Converse of Fermat's Little Theorem
  ($\prod q_i^{e_i} = p - 1$, $a^{p-1} \equiv 1 \pmod p$, and $a^{(p-1)/q_i} \not\equiv 1 \pmod p$
  for each previously certified prime $q_i$). Integer orders ($\deg g$, $2^{\deg g} - 1$, and
  stream periods $P$) are factored exclusively over certified primes; any unfactored cofactor
  $> 1$ fails verification, removing probabilistic primality and unbounded factoring from `cert.py`.
- **Verdict & report binding**: Checks Rabin irreducibility, canonical $(\deg g, g)$ factor
  ordering, minimal stream $(\mu, P)$ witnesses, transient collisions, and pairwise verdicts:
  `STEADY_ORBIT` (checked via Euclidean period-grid tiling), `VALUATION_MISMATCH`,
  `COSET_DISJOINT`, `LIFT_OBSTRUCTION`, `CRT_INCONSISTENT`, and `BUDGET_EXCEEDED`.

## Installation

```bash
git clone https://github.com/melih3774/gf2-schedule-audit.git
cd gf2-schedule-audit
pip install .
pip install -e ".[dev]"  # pytest, ruff, mypy
```

## Python API

```python
from gf2_schedule_audit import (
    ScheduleSpec,
    StreamSpec,
    X,
    audit_polynomial,
    audit_schedule,
    mul,
    parse_poly,
    powmod,
    verify_certificate,
)

xts = audit_polynomial("x^128 + x^7 + x^2 + x + 1")
assert xts.is_irreducible and xts.is_primitive and xts.max_cycle_period == (1 << 128) - 1

g44 = parse_poly("x^44 + x^6 + x^5 + x^2 + 1")
g16 = parse_poly("x^16 + x^5 + x^3 + x^2 + 1")
f = mul(mul(g44, g44), g16)

spec = ScheduleSpec.create(
    feedback=f,
    streams=[
        StreamSpec("tweak_a", 0x1, 1 << 56),
        StreamSpec("tweak_b", powmod(X, (1 << 50) + 1337, f), 1 << 56),
        StreamSpec("mask_subspace", g44, 1 << 56),
    ],
)
report = audit_schedule(spec)
assert report.certificate is not None
assert verify_certificate(spec, report, report.certificate) == []
```

## Command-Line Interface (`gf2-audit`)

```bash
# 1. Polynomial audit with CI primitivity gate (supports --fibonacci-taps WIDTH:MASK)
gf2-audit poly "x^128 + x^7 + x^2 + x + 1" --require-primitive

# 2. Multi-stream audit emitting spec, report, and Lucas-Pratt proof certificate
gf2-audit schedule \
  -f "x^64 + x^4 + x^3 + x + 1" \
  -s "enc:0x1:1048576" \
  -s "mac:0x0123456789abcdef:1048576" \
  --fail-on-reuse \
  --json > report.json

# 3. Standalone verification of a JSON audit artifact (file path or '-' for stdin)
gf2-audit verify report.json
```

```text
Certificate: VERIFIED
```

If a prime subgroup divisor exceeds `--max-prime` without an in-window hit, `gf2-audit schedule`
reports `Certificate: PARTIAL (unproven BUDGET_EXCEEDED pairs)` (`"certificate_status": "PARTIAL"`
in JSON). `gf2-audit verify` exits with code `3` on `PARTIAL` artifacts unless `--allow-partial`
is passed.

| Exit Code | Constant | Condition |
| ---: | :--- | :--- |
| `0` | `EXIT_OK` | Audit or verification succeeded and all enabled gates passed. |
| `1` | `EXIT_INPUT_ERROR` | Malformed CLI arguments, invalid polynomial/seed, or JSON schema error. |
| `2` | `EXIT_GATE_FAILED` | Policy gate failed (`--require-primitive`, `--require-irreducible`, `--fail-on-reuse`). |
| `3` | `EXIT_CERT_FAILED` | Missing certificate, `PARTIAL` rejected under strict policy, or `verify_certificate` error. |

## Benchmarks

Reproduce via `python benchmarks/run_benchmarks.py` (Python 3.14.6,
`AMD64 (Intel64 Family 6 Model 186 Stepping 2, GenuineIntel)`, `warmup=1`, `iterations=7`,
median ms). Cold Audit calls `clear_caches()` before every iteration; Warm Audit leaves caches
populated; Cert Verify measures `verify_certificate` in `cert.py`.

| Workload | Width | Streams | Cold Audit (ms) | Warm Audit (ms) | Cert Verify (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1. IEEE P1619 XTS-AES / GCM 128-bit poly | 128 | 0 | 5.72 | 3.52 | 11.15 |
| 2. 127-bit Mersenne primitive poly | 127 | 0 | 6.73 | 0.36 | 1.14 |
| 3. 64-bit primitive 4-stream collision | 64 | 4 | 42.30 | 34.40 | 11.16 |
| 4. 96-bit primitive 4-stream collision | 96 | 4 | 106.51 | 83.95 | 41.32 |
| 5. 104-bit equal-degree CRT (32+32+40) | 104 | 5 | 146.18 | 117.66 | 97.82 |
| 6. 124-bit repeated-factor Hensel (44^2+36) | 124 | 5 | 92.49 | 59.51 | 171.29 |
| 7. 128-bit singular Fibonacci (x^4*62+62) | 128 | 4 | 1896.14 | 1682.85 | 66.79 |
| 8. 256-bit composite domain-sep (64x4) | 256 | 4 | 463.10 | 348.29 | 171.43 |

Workload 7 is dominated by $O(1)$-memory Pollard-Rho discrete logarithms in the prime-order
subgroup $q = 715\,827\,883$ ($\approx 2^{29.4}$, above the $2^{25}$ BSGS baby-step table cutoff)
of $2^{62} - 1$ across pairwise stream reductions, whereas the remaining workloads factor into
prime subgroups $\le 2^{25}$ served from cached baby-step tables.

## License

MIT License ([LICENSE](LICENSE)).

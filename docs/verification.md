# What a schedule certificate proves

Can the checker reject a wrong answer when the report and its witness agree?
Start with a register small enough to trace on paper. The examples form one
Python session. Run them from the repository root after installation.

```sh
python -m doctest docs/verification.md
```

## Two valid reports

Use $f=x^4+x+1$ (`0x13`) and step $A=x$. Each tick shifts the register left.
A carry out of bit 3 reduces to `0x3`. Here is the entire nonzero cycle in hex,
including the first return to `1`.

```pycon
>>> from dataclasses import replace
>>> from gf2_schedule_audit import ScheduleSpec, StreamSpec, audit_schedule
>>> from gf2_schedule_audit import galois_step, verify_certificate
>>> trace = [1]
>>> for _ in range(15):
...     trace.append(galois_step(trace[-1], 0x13))
>>> print(" ".join(f"{state:x}" for state in trace))
1 2 4 8 3 6 c b 5 a 7 e f d 9 1

```

Give `left` five blocks. Start `right` at either `3` or `6` and give it four.
One tick separates these two choices.

```pycon
>>> def lanes(seed, a=5, b=4):
...     return ScheduleSpec.create(0x13, [StreamSpec("left", 1, a), StreamSpec("right", seed, b)])
>>> def checked(spec):
...     report = audit_schedule(spec)
...     assert report.certificate is not None
...     assert verify_certificate(spec, report, report.certificate) == []
...     return report
>>> hit = checked(lanes(3))
>>> miss = checked(lanes(6))
>>> for report in (hit, miss):
...     pair = report.pairs[0]
...     print(report.certificate.pairs[0].verdict, pair.steady_phase_offset,
...           pair.status, pair.earliest_reuse)
STEADY_ORBIT 4 COLLISION (4, 0)
STEADY_ORBIT 5 WINDOW_FREE None

```

Both witnesses say `STEADY_ORBIT`. The offset tells us how far to advance the
first lane to reach the second. The window `[0, 5)` includes offset 4 and
excludes offset 5. That single endpoint changes the report's status.

## One invalid combination

Keep the original specification, polynomial and stream records. Replace **both**
the pair claim and its witness with the ones from the second run. The replacement
has the right names, periods and window sizes. Even its count agrees with the
substituted offset.

```pycon
>>> cert = replace(hit.certificate, pairs=miss.certificate.pairs)
>>> mixed = replace(hit, pairs=miss.pairs, certificate=cert)
>>> for error in verify_certificate(lanes(3), mixed, cert):
...     print(error)
pair ('left', 'right'): A^steady_offset * S'_a != S'_b (mod unit_modulus)

```

The equation fails because five ticks from `1` reach `6`. The required state is
`3`. The checker can evaluate a proposed offset by exponentiation without doing
the solver's discrete logarithm search.

There is a second boundary here. Give `gf2-audit verify` the complete, unmodified
second artifact and it will accept it for seed `6`. The CLI reads the spec inside
the artifact. For a build that requires seed `3`, pass the build's own spec as
the first argument to `verify_certificate`. A certificate establishes a relation
between inputs and outputs. It carries no signature or record of who chose the inputs.

## Counting pairs and choosing the first

Widen the windows to six and twelve blocks. Compare the literal traces, then
ask for the same quantities from the checked report.

```pycon
>>> left, right = trace[:6], trace[4:16]
>>> [(i, j) for i, a in enumerate(left) for j, b in enumerate(right) if a == b]
[(0, 11), (4, 0), (5, 1)]
>>> pair = checked(lanes(3, 6, 12)).pairs[0]
>>> pair.window_collision_count, pair.earliest_reuse, pair.lexicographical_first
(3, (4, 0), (0, 11))

```

- `earliest_reuse` minimizes $(\max(i,j),i,j)$. By horizon 4 both lanes have
  emitted the state `3`. The match at `(0, 11)` needs horizon 11.
- `lexicographical_first` minimizes $(i,j)$. The first block of `left` is
  already involved in a match, even though its partner comes much later.

For a cycle of exact period $P$ and offset $d$, the matches satisfy
$i-j \equiv d \pmod P$ in coordinates relative to cycle entry. Here $P=15$
and $d=4$. The two diagonals in the rectangle are $i-j=4$ and $i-j=-11$.
Their lengths are two and one.

[`_ref_combined_window_metrics`](../src/gf2_schedule_audit/cert.py) divides each
steady window length $W$ into $qP+r$. Each complete strip of $P$ rows contributes
one match per column. In the remaining rows each complete strip of $P$ columns
contributes one match per row. Only the $r_a \times r_b$ corner needs the two
diagonal lengths. This counts **index pairs**, including multiple visits to the
same state, with a constant number of integer operations once $P$ and $d$ are known.

For example, give each lane $2^{60}$ complete turns. Each of the 15 states
appears $2^{60}$ times on each side.

```pycon
>>> turns = 1 << 60
>>> pair = checked(lanes(3, 15 * turns, 15 * turns)).pairs[0]
>>> pair.window_collision_count == 15 * turns**2
True

```

## From solver to checker

The artifact carries conclusions and witnesses. The checker can discard the
search history. In particular, the solver and checker count the same rectangle
two different ways.

| Claim | Solver | Reference checker |
| --- | --- | --- |
| Factorization | [`factor.py`](../src/gf2_schedule_audit/factor.py) splits the polynomial. | Tests irreducibility and reconstructs the product. |
| Period | [`auditor.py`](../src/gf2_schedule_audit/auditor.py) combines the orders of active components by lcm. | Tests return, minimality and the preceding state directly. |
| Relative phase | [`dlog_crt.py`](../src/gf2_schedule_audit/dlog_crt.py) solves component logarithms, lifts through repeated factors and combines compatible congruences. | Checks the proposed shift or a specific obstruction. |
| Pair count | `window_collision_metrics` sums diagonal lengths. | `_ref_combined_window_metrics` counts complete strips and a remainder. |

The dependency order matters. The four-bit register returns to its seed after
30 ticks. Using 30 as the period would nevertheless halve the count in the
complete-turn example.

### 1. The polynomial and the transition

In Galois coordinates the state at block $t$ is $A^t S \bmod f$.
The checker reconstructs the polynomial from the spec, checks each factor for
irreducibility with Rabin's test, and multiplies the prime powers back together.
It checks the canonical order by degree and then by integer encoding.

The checker derives its own set of certified primes, starting with 2. Each
Lucas–Pratt step supplies a candidate $p$, a witness $a$ and the full
factorization of $p-1$ over earlier primes. It checks $a^{p-1}=1 \pmod p$
and $a^{(p-1)/q}\ne 1 \pmod p$ for every distinct prime divisor $q$.
An integer order with an uncertified cofactor fails verification.
Every entry in `known_primes` must already belong to the certified set.

The transition is invertible exactly when $\gcd(A,f)=1$. For each factor
power $g^e$ of $f$, the checker assigns the **entire power** to the nilpotent
part if $g$ divides $A$, and to the unit part otherwise. A factor of $x$ in
$f$ makes the default step singular. Other steps need their own gcd check.

The maximum period need not describe every seed. For each unit factor power
$h=g^k$ with a shorter order, `weak_subspaces` includes a sample state. In
Galois coordinates the sample is $f/h$. Its return condition modulo $f$
reduces to $A^t=1$ modulo $h$. For example, the maximum period below is 21,
but seeds `0xb` and `0x7` have periods 3 and 7.

```pycon
>>> poly = checked(ScheduleSpec("x^5 + x^4 + 1")).polynomial
>>> poly.max_cycle_period, [(hex(s.sample_state), s.orbit_period) for s in poly.weak_subspaces]
(21, [('0xb', 3), ('0x7', 7)])

```

For a right-shift Fibonacci register the new high bit is the parity of the
tapped bits. The checker maps the seed to Galois coordinates independently
using $H_{ij}=[x^{i+j+1}]f$. The anti-diagonal is all ones and the entries
beyond it vanish, so $H$ is invertible even for singular feedback. The identity
$H C_f^{\mathsf{T}}=C_f H$ transfers the step and preserves state equality,
where $C_f$ is the Galois matrix for multiplication by $x$.
See the [literal stepping tests](../tests/test_blackbox_oracle.py) for both conventions.

### 2. Cycle entry and minimal period

Repeated factors make it important to check the actual multiplier.
For $g=x^2+x+1$ and $A=x^2+1$, the orders modulo $g,g^2,g^3,g^4$ are
$3,3,6,6$. The [order regression test](../tests/test_dlog_crt.py) checks
each value by direct enumeration. Doubling the exponent of the modulus
can leave the order unchanged.

Write $T(t)=A^t S \bmod f$. For a claimed preperiod $\mu$ and period $P$
the checker tests three conditions.

1. $T(\mu+P)=T(\mu)$ establishes a return.
2. $T(\mu+P/q)\ne T(\mu)$ for every prime $q$ dividing $P$ excludes all
   proper divisors. Any smaller true period would divide some $P/q$.
3. If $\mu>0$, $T(\mu-1+P)\ne T(\mu-1)$ excludes an earlier cycle entry.
   A periodic predecessor would lie on the same cycle.

For $f=x^5+x^2$, the trace from `1` starts `1, 2, 4, 8, 16, 4` in decimal.
The first two states are transient. The first repeat involves blocks 2 and 5.

```pycon
>>> stream = checked(ScheduleSpec.create(0x24, [StreamSpec("lane", 1, 6)])).streams[0]
>>> stream.preperiod, stream.cycle_period, stream.first_self_reuse
(2, 3, (2, 5))

```

A transient state cannot equal any periodic state under the same deterministic
map. Otherwise it would already be periodic. The checker steps through the two
transient prefixes up to their window bounds and checks the resulting list of
matches. It then counts the periodic suffixes separately, translating each
lane's indices by its own $\mu$ before comparing horizons.

### 3. The relation between the steady states

Let $S'_a$ and $S'_b$ be the cycle entry states modulo the unit part of $f$.
For `STEADY_ORBIT` the checker verifies $0\le d<P$, both exact periods equal
$P$, and $A^d S'_a=S'_b$ modulo that unit part. Four other verdicts can prove
separation. Each identifies a reason a global offset cannot exist.

| Certificate verdict | Obligation checked in [`cert.py`](../src/gf2_schedule_audit/cert.py) |
| --- | --- |
| `VALUATION_MISMATCH` | The two states contain different powers of a factor $g$, capped at its multiplicity. A unit step preserves that valuation. |
| `COSET_DISJOINT` | After removing a common power of $g$, the ratio of the states lies outside the subgroup generated by $A$ modulo $g$. |
| `LIFT_OBSTRUCTION` | A valid phase modulo $g$ has no compatible representative at the claimed higher power. The checker tests the candidates using exact orders at both levels. |
| `CRT_INCONSISTENT` | Two valid component offsets disagree modulo the gcd of their exact periods. No integer satisfies both congruences. |

For a small example, advance the original register three ticks per block.
The feedback remains primitive. The new step partitions the fifteen nonzero
states into three cycles of length five.

```pycon
>>> stride = checked(replace(lanes(3), step_poly="x^3"))
>>> stride.polynomial.is_primitive, stride.streams[0].cycle_period
(True, 5)
>>> stride.pairs[0].status, stride.pairs[0].obstruction
('DISJOINT', 'COSET_DISJOINT')

```

### 4. An unresolved pair

`BUDGET_EXCEEDED` supplies no proof about the steady relation. If a required
prime subgroup order exceeds `max_prime` (default $2^{38}$), the solver can still
find an obstruction on another component or recover a witness within small windows. A bounded
search that finds nothing can set `window_verified_free`. The checker does
not replay that search. Under partial verification the count for such a pair
covers transient matches only.

The strict API returns a nonempty error list in this case. With
`allow_budget_exceeded=True` an empty list means the remaining obligations
passed. The [CLI](../src/gf2_schedule_audit/cli.py) exposes that distinction as
`partial_valid: true` alongside `verified: false` when `verify --allow-partial --json`
accepts a partial artifact.

## Scope of the independent check

[`cert.py`](../src/gf2_schedule_audit/cert.py) has its own parsers for polynomials,
bit-loop arithmetic, primality checks, order checks and window accounting.
Its imports from `auditor.py` are for type checking only. The CLI still relies
on the Python runtime, the package, JSON decoding and the spec/report loaders.
The checker is executable Python with [mutation tests](../tests/test_auditor_cert.py)
and an independent [stepping oracle](../tests/test_blackbox_oracle.py).
There is no machine-checked proof of the checker itself.

The standalone verifier defaults to degree 4096 for both $f$ and $A$ and caps
the Lucas–Pratt list at 4096 steps. The CLI limits artifact files to 64 MiB.
These checks leave costs such as the quadratic number of stream pairs.
`--max-prime` controls solver search only.

[Back to the 128-bit example](../README.md#the-129th-block)

# gf2-schedule-audit

**Can two blocks use the same register state?** `gf2-audit` checks Galois and
Fibonacci LFSR schedules over GF(2). It reports exact periods and the first reuse
within each stream. For each pair of streams it counts matches and locates the
earliest one, or flags the pair as unresolved. A separate checker verifies the evidence.

## The 129th block

Suppose a hardware scheduler assigns the first 128 states of a cycle to `left` and the next
eight to `right`. An inclusive upper bound (`i <= 128`) gives `left` one extra block.
Both lanes have period $2^{128}-1$. Neither repeats a state within its own window.

![The two windows overlap in exactly one column. At state 0x87, left block 128 meets right block 0.](docs/reduction.svg)

Columns align equal states. The numbers inside each lane are local block indices.
A comparison at equal clock indices would miss **`left[128] == right[0]`**.
If the register supplies a block mask, those two blocks get the same mask.

Run the [two-lane fixture](examples/reduction.json) from a checkout with Python 3.11+
in a virtual environment. The package has no runtime dependencies beyond Python.

```sh
python -m pip install .
gf2-audit schedule --config examples/reduction.json --strict-cert --fail-on-reuse
```

The command exits with **code 2**. These are the relevant lines from stdout and stderr.

```text
Certificate       : VERIFIED
  - (left, right): [COLLISION] earliest=(128, 0), horizon=128, count=1
security gate failed: pair ('left', 'right') has COLLISION at blocks (128, 0)
```

**The certificate passes. The schedule fails.** `VERIFIED` means the checker
accepted the proof of a collision. The `--fail-on-reuse` gate acts on that result.
To save the evidence and check it in a separate invocation, run the audit without
the gate.

```sh
gf2-audit schedule --config examples/reduction.json --json > audit.json
gf2-audit verify audit.json
```

```text
Certificate: VERIFIED
```

### Why 0x87?

The left register starts at `1` and advances by multiplication by $x$. On the first
carry, $x^{128}$ reduces to $x^7 + x^2 + x + 1$, exactly the seed of `right`.
The polynomial passes the same primitivity check used in [CI](.github/workflows/ci.yml).

```sh
gf2-audit poly "x^128 + x^7 + x^2 + x + 1" --require-primitive
```

This is also the field polynomial in [NIST SP 800-38D, section 6.3](https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-38d.pdf#page=19).
Here integer bit $k$ is the coefficient of $x^k$. The standard writes the constant
coefficient on the left, so its reduction string starts with `0xe1`.
The lanes and bounds are synthetic. The audit covers full register states under
the specified recurrence. It makes no claim about GHASH, key derivation, or the RTL
that supplies those states.

### What happens at 128 blocks?

```sh
gf2-audit schedule -f "x^128 + x^7 + x^2 + x + 1" -s left:1:128 -s right:0x87:8 --strict-cert
```

The overlap disappears. Every state on the left has one set bit, while each of
the eight states on the right has four.

Why **`PARTIAL` and exit 3**? At the default budget the solver falls back to
a bounded search for this pair. It finds no hit and produces no proof of the
relative phase. The extra block in the first run gave it a witness the checker
could validate directly.

## What the checker trusts

[`auditor.py`](src/gf2_schedule_audit/auditor.py) finds witnesses.
[`cert.py`](src/gf2_schedule_audit/cert.py) checks them with its own polynomial
arithmetic. For the two lanes it checks the exact periods, advances `left` by the
claimed offset of 128, compares the result with `right`, then counts the matches
inside the windows. It never needs to solve for the offset.

`gf2-audit verify` reads the specification **from the artifact**. When a build
has its own approved inputs, supply them to `verify_certificate`. The following
example uses the fixture as the specification and the saved JSON as evidence.

```python
import json
from pathlib import Path

from gf2_schedule_audit import AuditReport, ScheduleSpec, verify_certificate

config = Path("examples/reduction.json").read_text(encoding="utf-8")
expected = ScheduleSpec.from_dict(json.loads(config))
report = AuditReport.from_dict(json.loads(Path("audit.json").read_text(encoding="utf-8")))
if report.certificate is None:
    raise ValueError("Missing certificate")
errors = verify_certificate(expected, report, report.certificate)
if errors:
    raise ValueError(errors)
print(report.pairs[0].earliest_reuse)  # (128, 0)
```

[**Walk through the verifier**](docs/verification.md) on a four-bit register.
Swap in a matching report and witness from another run, see exactly which
equation rejects them, and check the collision count by hand.

## Reading an audit

`-s NAME:SEED:BLOCKS` covers indices `[0, BLOCKS)`, with the seed at index zero.
The auditor checks self-reuse for each stream and compares every unordered
pair over the Cartesian product of its windows.

| Pair status | What follows |
| --- | --- |
| `COLLISION` | At least one index pair shares a state. The report gives the count and first match. |
| `WINDOW_FREE` | The streams share a cycle. The requested windows do not intersect on it. |
| `DISJOINT` | A witness separates the steady orbits. There is no in-window match. |
| `BUDGET_EXCEEDED` | The steady relation remains unproved. A zero count here cannot establish separation. |

The default Galois step is `x`. Use `--step-poly` for another nonzero multiplier.
Primitivity describes the feedback polynomial. A different multiplier can
[shorten the period](docs/verification.md#3-the-relation-between-the-steady-states).
For a right-shift Fibonacci register, pass both `--mode fibonacci` and
`--fibonacci-taps WIDTH:MASK`. The tap option encodes the polynomial and the
mode selects the register convention. Fibonacci requires step `x`.

| CLI policy | Exit behavior |
| --- | --- |
| `poly --require-primitive` or `--require-irreducible` | `2` if the feedback polynomial fails the requested property. |
| `schedule` | Checks its certificate by default. A collision or valid partial result alone returns `0`. `--no-cert` skips proof generation and checking. |
| `schedule --strict-cert --fail-on-reuse` | `3` for an incomplete or failed proof, otherwise `2` for self-reuse or a pair collision. |
| `schedule --fail-on-reuse` | Also rejects unresolved pairs with `2` when `--strict-cert` is absent. |
| `verify FILE` or `verify -` | `3` for a missing, failed or partial proof. `--allow-partial` accepts valid partial results with `0` and JSON `verified: false`. |

Successful checks return `0`. Input and schema errors return `1`. Keep JSON artifacts
in UTF-8 and use a parser that preserves large integers.

## Reproduce the checks

```sh
python -m pip install -e ".[dev]"
ruff check src tests benchmarks
mypy src benchmarks
pytest -m "not slow"
```

The [differential tests](tests/test_blackbox_oracle.py) compare the algebraic
results with literal register stepping on 3,050 randomized schedules in CI.
Run `pytest` to include the longer stress test.
The [benchmark results](benchmarks/README.md) separate cold and warm solver
runs from certificate verification across eight workloads.

[MIT license](LICENSE)

"""Keep the published register example and verifier walkthrough reproducible."""

from __future__ import annotations

import doctest
import json
from pathlib import Path

import pytest

from gf2_schedule_audit import (
    AuditReport,
    ScheduleSpec,
    bit_reverse,
    galois_step,
    parse_poly,
    verify_certificate,
)
from gf2_schedule_audit.cli import EXIT_CERT_FAILED, EXIT_GATE_FAILED, EXIT_OK, main

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "examples" / "reduction.json"


@pytest.fixture
def reduction_spec() -> ScheduleSpec:
    return ScheduleSpec.from_dict(json.loads(FIXTURE.read_text(encoding="utf-8")))


def test_reduction_trace(reduction_spec: ScheduleSpec) -> None:
    """Check the diagram and the shorter window by clocking the two lanes directly."""
    left, right = reduction_spec.streams
    feedback = parse_poly(reduction_spec.feedback)
    assert reduction_spec.mode == "galois"
    assert reduction_spec.step_poly == "x"
    assert feedback == (1 << 128) | 0x87
    assert bit_reverse(right.seed, 128) == 0xE1 << 120

    def trace(seed: int, blocks: int) -> list[int]:
        states = []
        for _ in range(blocks):
            states.append(seed)
            seed = galois_step(seed, feedback)
        return states

    a = trace(left.seed, left.max_blocks)
    b = trace(right.seed, right.max_blocks)
    assert a[:-1] == [1 << i for i in range(128)]
    assert a[-1] == b[0] == 0x87
    assert b == [0x87 << i for i in range(8)]


def test_verifier_walkthrough() -> None:
    result = doctest.testfile(
        str(ROOT / "docs" / "verification.md"), module_relative=False, encoding="utf-8"
    )
    assert result.attempted > 0
    assert result.failed == 0


def test_verified_overlap_fails_reuse_gate(
    reduction_spec: ScheduleSpec, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    schedule = ["schedule", "--config", str(FIXTURE)]
    assert main([*schedule, "--strict-cert", "--fail-on-reuse"]) == EXIT_GATE_FAILED
    out, err = capsys.readouterr()
    assert "Certificate       : VERIFIED" in out
    assert "(left, right): [COLLISION] earliest=(128, 0), horizon=128, count=1" in out
    assert "pair ('left', 'right') has COLLISION at blocks (128, 0)" in err

    assert main([*schedule, "--json"]) == EXIT_OK
    artifact = tmp_path / "audit.json"
    artifact.write_text(capsys.readouterr().out, encoding="utf-8")
    assert main(["verify", str(artifact)]) == EXIT_OK
    assert capsys.readouterr().out == "Certificate: VERIFIED\n"

    report = AuditReport.from_dict(json.loads(artifact.read_text(encoding="utf-8")))
    assert report.certificate is not None
    assert verify_certificate(reduction_spec, report, report.certificate) == []
    assert all(s.cycle_period == (1 << 128) - 1 and not s.has_window_reuse for s in report.streams)
    assert report.pairs[0].earliest_reuse == (128, 0)


def test_shorter_window_has_no_phase_proof(
    reduction_spec: ScheduleSpec, capsys: pytest.CaptureFixture[str]
) -> None:
    feedback = str(reduction_spec.feedback)
    args = ["schedule", "-f", feedback, "-s", "left:1:128", "-s", "right:0x87:8"]
    assert main([*args, "--strict-cert", "--json"]) == EXIT_CERT_FAILED
    data = json.loads(capsys.readouterr().out)
    assert data["certificate_status"] == "PARTIAL"
    assert data["pairs"][0]["status"] == "BUDGET_EXCEEDED"
    assert data["certificate"]["pairs"][0]["window_verified_free"] is True

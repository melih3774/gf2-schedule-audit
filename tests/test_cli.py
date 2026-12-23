"""End-to-end tests for the ``gf2-audit`` command-line interface."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import pytest

from gf2_schedule_audit import auditor
from gf2_schedule_audit.cli import (
    EXIT_CERT_FAILED,
    EXIT_GATE_FAILED,
    EXIT_INPUT_ERROR,
    EXIT_OK,
    main,
)

XTS_AES_POLY = "x^128 + x^7 + x^2 + x + 1"
PRIM_64_POLY = "x^64 + x^4 + x^3 + x + 1"


class TestPolySubcommand:
    """Tests for ``gf2-audit poly``."""

    def test_xts_aes_human_output(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = main(["poly", XTS_AES_POLY])
        captured = capsys.readouterr()
        assert rc == EXIT_OK
        assert captured.err == ""
        assert "GF(2)[x] Polynomial Audit" in captured.out
        assert XTS_AES_POLY in captured.out
        assert "Degree            : 128" in captured.out
        assert "Irreducible       : yes" in captured.out
        assert "Primitive         : yes" in captured.out
        assert str((1 << 128) - 1) in captured.out
        assert "Weak Subspaces    : none" in captured.out

    def test_xts_aes_json_and_require_primitive(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        rc = main(["poly", XTS_AES_POLY, "--json", "--require-primitive"])
        captured = capsys.readouterr()
        assert rc == EXIT_OK
        assert captured.err == ""
        data = json.loads(captured.out)
        assert data["degree"] == 128
        assert data["feedback_expr"] == XTS_AES_POLY
        assert data["is_nonsingular"] is True
        assert data["is_irreducible"] is True
        assert data["is_primitive"] is True
        assert data["max_cycle_period"] == (1 << 128) - 1
        assert data["min_nontrivial_cycle_period"] == (1 << 128) - 1
        assert data["weak_subspaces"] == []

    def test_require_primitive_fails_on_reducible_and_nonprimitive(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        # Reducible: x^8 + 1 = (x + 1)^8
        rc_red = main(["poly", "x^8 + 1", "--require-primitive"])
        cap_red = capsys.readouterr()
        assert rc_red == EXIT_GATE_FAILED
        assert "not primitive" in cap_red.err

        # Irreducible of degree 4, but period is 5 != 15 (not primitive)
        rc_irred_ok = main(["poly", "x^4 + x^3 + x^2 + x + 1", "--require-irreducible"])
        _ = capsys.readouterr()
        assert rc_irred_ok == EXIT_OK

        rc_prim_fail = main(["poly", "x^4 + x^3 + x^2 + x + 1", "--require-primitive", "--json"])
        cap_prim = capsys.readouterr()
        assert rc_prim_fail == EXIT_GATE_FAILED
        parsed = json.loads(cap_prim.out)
        assert parsed["is_irreducible"] is True
        assert parsed["is_primitive"] is False
        assert "not primitive" in cap_prim.err

    def test_require_irreducible_fails_on_composite(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        # (x^2 + x + 1) * (x^3 + x + 1) = x^5 + x^4 + 1
        rc = main(["poly", "x^5 + x^4 + 1", "--require-irreducible"])
        captured = capsys.readouterr()
        assert rc == EXIT_GATE_FAILED
        assert "Weak Subspaces" in captured.out
        assert "not irreducible" in captured.err

    def test_fibonacci_taps_and_singular_poly(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        # x^16 + x^5 + x^3 + x^2 + 1 -> tap mask 0x002d is primitive of degree 16
        rc_taps = main(
            ["poly", "--fibonacci-taps", "16:0x002d", "--mode", "fibonacci", "--require-primitive"]
        )
        cap_taps = capsys.readouterr()
        assert rc_taps == EXIT_OK
        assert "Mode              : fibonacci" in cap_taps.out
        assert "65535" in cap_taps.out

        # Singular polynomial x^5 + x^2 = x^2 * (x + 1) * (x^2 + x + 1)
        rc_sing = main(["poly", "x^5 + x^2"])
        cap_sing = capsys.readouterr()
        assert rc_sing == EXIT_OK
        assert "SINGULAR" in cap_sing.out
        assert "Max pre-period    : 2" in cap_sing.out


class TestScheduleSubcommand:
    """Tests for ``gf2-audit schedule``."""

    def test_cli_flags_window_free_json_and_cert(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        # On primitive degree-64 polynomial, seed 0x1 and seed x^40 are 40 steps apart,
        # so windows of length 30 are provably collision-free.
        rc = main(
            [
                "schedule",
                "-f",
                PRIM_64_POLY,
                "-s",
                "lane0:0x1:30",
                "-s",
                "lane1:x^40:30",
                "--verify-cert",
                "--fail-on-reuse",
                "--json",
            ]
        )
        captured = capsys.readouterr()
        assert rc == EXIT_OK
        assert captured.err == ""
        report = json.loads(captured.out)
        assert report["polynomial"]["degree"] == 64
        assert len(report["streams"]) == 2
        assert len(report["pairs"]) == 1
        assert report["pairs"][0]["status"] == "WINDOW_FREE"
        assert report["pairs"][0]["steady_phase_offset"] == 40
        assert report["certificate"] is not None
        assert report["certificate"]["version"] == 1

    def test_cli_flags_no_cert_omits_certificate(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        rc = main(
            [
                "schedule",
                "-f",
                PRIM_64_POLY,
                "-s",
                "lane0:0x1:20",
                "-s",
                "lane1:x^50:20",
                "--no-cert",
                "--json",
            ]
        )
        captured = capsys.readouterr()
        assert rc == EXIT_OK
        report = json.loads(captured.out)
        assert "certificate" not in report

    def test_cli_flags_collision_and_self_reuse_gates(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        # Cross-stream collision: 0x10 == x^4 is 4 steps ahead of 0x1, colliding inside 100 blocks
        rc_info = main(
            [
                "schedule",
                "-f",
                XTS_AES_POLY,
                "-s",
                "lane0:0x1:100",
                "-s",
                "lane1:0x10:100",
            ]
        )
        cap_info = capsys.readouterr()
        assert rc_info == EXIT_OK
        assert "[COLLISION]" in cap_info.out
        assert "Certificate       : VERIFIED" in cap_info.out

        rc_gate = main(
            [
                "schedule",
                "-f",
                XTS_AES_POLY,
                "-s",
                "lane0:0x1:100",
                "-s",
                "lane1:0x10:100",
                "--fail-on-reuse",
            ]
        )
        cap_gate = capsys.readouterr()
        assert rc_gate == EXIT_GATE_FAILED
        assert "COLLISION" in cap_gate.err

        # Single-stream self-reuse: degree-4 primitive polynomial has period 15 < 20 blocks
        rc_self = main(
            [
                "schedule",
                "-f",
                "x^4 + x + 1",
                "-s",
                "short_lfsr:0x1:20",
                "--fail-on-reuse",
            ]
        )
        cap_self = capsys.readouterr()
        assert rc_self == EXIT_GATE_FAILED
        assert "self-reuses" in cap_self.err

    def test_max_prime_budget_exceeded_gate(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        # XTS-AES with non-colliding seeds inside 100 blocks and tiny max-prime hits BUDGET_EXCEEDED
        rc_allow = main(
            [
                "schedule",
                "-f",
                XTS_AES_POLY,
                "-s",
                "lane0:0x1:100",
                "-s",
                "lane1:0x2c:100",
                "--max-prime",
                "17",
                "--json",
            ]
        )
        cap_allow = capsys.readouterr()
        assert rc_allow == EXIT_OK
        data = json.loads(cap_allow.out)
        assert data["pairs"][0]["status"] == "BUDGET_EXCEEDED"
        assert data["certificate_status"] == "PARTIAL"

        # Human output on BUDGET_EXCEEDED must report PARTIAL and never claim VERIFIED
        rc_human = main(
            [
                "schedule",
                "-f",
                XTS_AES_POLY,
                "-s",
                "lane0:0x1:100",
                "-s",
                "lane1:0x2c:100",
                "--max-prime",
                "17",
            ]
        )
        cap_human = capsys.readouterr()
        assert rc_human == EXIT_OK
        assert "Certificate       : PARTIAL (unproven BUDGET_EXCEEDED pairs)" in cap_human.out
        assert "Certificate       : VERIFIED" not in cap_human.out

        # --strict-cert rejects PARTIAL certificates with exit code 3
        rc_strict = main(
            [
                "schedule",
                "-f",
                XTS_AES_POLY,
                "-s",
                "lane0:0x1:100",
                "-s",
                "lane1:0x2c:100",
                "--max-prime",
                "17",
                "--strict-cert",
            ]
        )
        cap_strict = capsys.readouterr()
        assert rc_strict == EXIT_CERT_FAILED
        assert "DLog prime subgroup exceeded max_prime budget" in cap_strict.err

        rc_deny = main(
            [
                "schedule",
                "-f",
                XTS_AES_POLY,
                "-s",
                "lane0:0x1:100",
                "-s",
                "lane1:0x2c:100",
                "--max-prime",
                "17",
                "--fail-on-reuse",
            ]
        )
        cap_deny = capsys.readouterr()
        assert rc_deny == EXIT_GATE_FAILED
        assert "BUDGET_EXCEEDED" in cap_deny.err

    def test_config_file_disjoint_and_collision(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        # Composite polynomial f = (x^3 + x + 1) * (x^2 + x + 1) = x^5 + x^4 + 1.
        # Seeds in distinct invariant factor subspaces have VALUATION_MISMATCH -> DISJOINT.
        cfg_disjoint = {
            "feedback": "x^5 + x^4 + 1",
            "mode": "galois",
            "step_poly": "x",
            "streams": [
                {"name": "sub_a", "seed": "0x7", "max_blocks": "6"},
                {"name": "sub_b", "seed": 11, "max_blocks": 3},
            ],
        }
        cfg_path = tmp_path / "schedule_disjoint.json"
        cfg_path.write_text(json.dumps(cfg_disjoint), encoding="utf-8")

        rc = main(
            [
                "schedule",
                "--config",
                str(cfg_path),
                "--verify-cert",
                "--fail-on-reuse",
                "--json",
            ]
        )
        captured = capsys.readouterr()
        assert rc == EXIT_OK
        parsed = json.loads(captured.out)
        assert parsed["pairs"][0]["status"] == "DISJOINT"
        assert parsed["pairs"][0]["obstruction"] == "VALUATION_MISMATCH"

        # Now increase max_blocks on sub_b (period 7) to 10 so stream self-reuse triggers exit 2
        cfg_reuse = {
            "feedback": "x^5 + x^4 + 1",
            "mode": "galois",
            "step_poly": "x",
            "streams": [
                {"name": "sub_a", "seed": "0x7", "max_blocks": "6"},
                {"name": "sub_b", "seed": "0xb", "max_blocks": "0xa"},
            ],
        }
        cfg_reuse_path = tmp_path / "schedule_reuse.json"
        cfg_reuse_path.write_text(json.dumps(cfg_reuse), encoding="utf-8")

        rc_reuse = main(
            [
                "schedule",
                "--config",
                str(cfg_reuse_path),
                "--fail-on-reuse",
            ]
        )
        cap_reuse = capsys.readouterr()
        assert rc_reuse == EXIT_GATE_FAILED
        assert "self-reuses" in cap_reuse.err

    def test_fibonacci_mode_schedule(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        # Right-shift Fibonacci LFSR on f = x^8 + x^4 + x^3 + x^2 + 1 (primitive, period 255).
        # Step 0x01 once: taps = 0x1d, parity(0x01 & 0x1d) = 1 -> next state = 0x80.
        rc_collide = main(
            [
                "schedule",
                "--feedback",
                "x^8 + x^4 + x^3 + x^2 + 1",
                "--mode",
                "fibonacci",
                "-s",
                "fib0:0x01:10",
                "-s",
                "fib1:0x80:10",
                "--verify-cert",
                "--fail-on-reuse",
            ]
        )
        cap_collide = capsys.readouterr()
        assert rc_collide == EXIT_GATE_FAILED
        assert "COLLISION" in cap_collide.err

        # Config-driven Fibonacci schedule with non-overlapping 20-block windows
        # Start fib0 at 0x01 and fib1 far away on the 255-cycle (verified via JSON report).
        cfg_fib = {
            "feedback": "x^16 + x^5 + x^3 + x^2 + 1",
            "mode": "fibonacci",
            "streams": [
                {"name": "fib_a", "seed": "0x0001", "max_blocks": 50},
                {"name": "fib_b", "seed": "0x0003", "max_blocks": 50},
            ],
        }
        fib_path = tmp_path / "fib_schedule.json"
        fib_path.write_text(json.dumps(cfg_fib), encoding="utf-8")

        rc_fib_ok = main(
            [
                "schedule",
                "--config",
                str(fib_path),
                "--verify-cert",
                "--fail-on-reuse",
                "--json",
            ]
        )
        cap_fib_ok = capsys.readouterr()
        assert rc_fib_ok == EXIT_OK
        fib_report = json.loads(cap_fib_ok.out)
        assert fib_report["polynomial"]["mode"] == "fibonacci"
        assert fib_report["pairs"][0]["status"] == "WINDOW_FREE"

    def test_certificate_verification_failure_returns_exit_3(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        real_audit = auditor.audit_schedule

        def tampered_audit(
            spec: auditor.ScheduleSpec,
            *,
            include_certificate: bool = True,
            bsgs_limit: int = 1 << 22,
            max_prime: int = 1 << 38,
            small_window_bsgs_limit: int = 1 << 22,
        ) -> auditor.AuditReport:
            rep = real_audit(
                spec,
                include_certificate=include_certificate,
                bsgs_limit=bsgs_limit,
                max_prime=max_prime,
                small_window_bsgs_limit=small_window_bsgs_limit,
            )
            assert rep.certificate is not None
            bad_cert = dataclasses.replace(
                rep.certificate,
                unit_modulus=rep.certificate.unit_modulus ^ 2,
            )
            return dataclasses.replace(rep, certificate=bad_cert)

        monkeypatch.setattr("gf2_schedule_audit.cli.audit_schedule", tampered_audit)

        rc = main(
            [
                "schedule",
                "-f",
                "x^8 + x^4 + x^3 + x^2 + 1",
                "-s",
                "a:0x1:10",
                "-s",
                "b:0x2:10",
                "--verify-cert",
            ]
        )
        captured = capsys.readouterr()
        assert rc == EXIT_CERT_FAILED
        assert "certificate verification failed:" in captured.err


class TestCliInputValidation:
    """Tests ensuring malformed CLI arguments and config files return clean exit code 1."""

    @pytest.mark.parametrize(
        "bad_argv",
        [
            [],
            ["unknown-cmd"],
            ["poly"],
            ["poly", "x^4 + x + 1", "--fibonacci-taps", "4:0x3"],
            ["poly", "x^4 + bogus_term"],
            ["poly", "--fibonacci-taps", "16"],
            ["poly", "x^8 + x^4 + x^3 + x^2 + 1", "--mode", "fibonacci", "--step-poly", "x^2"],
            ["schedule"],
            ["schedule", "-f", "x^8 + x^4 + x^3 + x^2 + 1", "-s", "missing_blocks:0x1"],
            ["schedule", "-f", "x^8 + x^4 + x^3 + x^2 + 1", "-s", ":0x1:10"],
            ["schedule", "-f", "x^8 + x^4 + x^3 + x^2 + 1", "-s", "neg:0x1:-5"],
            ["schedule", "-f", "x^4 + x + 1", "-s", "overflow:0x100:5"],
            ["schedule", "-f", "x^4 + x + 1", "--no-cert", "--verify-cert"],
            ["schedule", "-f", "x^4 + x + 1", "--max-prime", "0"],
            ["schedule", "--config", "does_not_exist_12345.json"],
            ["schedule", "--config", "some.json", "-f", "x^4 + x + 1"],
        ],
    )
    def test_malformed_cli_invocations_return_exit_1(
        self,
        bad_argv: list[str],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        rc = main(bad_argv)
        captured = capsys.readouterr()
        assert rc == EXIT_INPUT_ERROR
        assert "error:" in captured.err
        assert "Traceback" not in captured.err
        assert "Traceback" not in captured.out

    def test_malformed_config_files_return_exit_1(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        bad_json = tmp_path / "bad.json"
        bad_json.write_text("{not valid json", encoding="utf-8")
        assert main(["schedule", "--config", str(bad_json)]) == EXIT_INPUT_ERROR
        assert "Traceback" not in capsys.readouterr().err

        bad_schema = tmp_path / "bad_schema.json"
        bad_schema.write_text(json.dumps({"unexpected_key": 123}), encoding="utf-8")
        assert main(["schedule", "--config", str(bad_schema)]) == EXIT_INPUT_ERROR
        assert "unknown key" in capsys.readouterr().err

    def test_help_and_version_return_exit_0(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        assert main(["--help"]) == EXIT_OK
        assert "gf2-audit" in capsys.readouterr().out
        assert main(["--version"]) == EXIT_OK
        assert "0.1.0" in capsys.readouterr().out

    def test_module_entrypoint_exit_codes(self) -> None:
        ok_proc = subprocess.run(
            [sys.executable, "-m", "gf2_schedule_audit.cli", "poly", "x^4 + x + 1", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert ok_proc.returncode == EXIT_OK
        assert json.loads(ok_proc.stdout)["is_primitive"] is True

        fail_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "gf2_schedule_audit.cli",
                "poly",
                "x^4 + 1",
                "--require-primitive",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert fail_proc.returncode == EXIT_GATE_FAILED


class TestVerifySubcommand:
    """End-to-end tests for ``gf2-audit verify``."""

    def test_verify_valid_artifact_file_and_stdin(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        import io

        rc_sched = main(
            [
                "schedule",
                "-f",
                PRIM_64_POLY,
                "-s",
                "lane0:0x1:30",
                "-s",
                "lane1:x^40:30",
                "--json",
            ]
        )
        sched_json = capsys.readouterr().out
        assert rc_sched == EXIT_OK
        parsed = json.loads(sched_json)
        assert parsed["certificate_status"] == "VERIFIED"
        assert "spec" in parsed

        artifact_path = tmp_path / "audit.json"
        artifact_path.write_text(sched_json, encoding="utf-8")

        # File verification (human + --json)
        rc_ver = main(["verify", str(artifact_path)])
        cap_ver = capsys.readouterr()
        assert rc_ver == EXIT_OK
        assert cap_ver.err == ""
        assert "Certificate: VERIFIED" in cap_ver.out

        rc_ver_json = main(["verify", str(artifact_path), "--json"])
        cap_ver_json = capsys.readouterr()
        assert rc_ver_json == EXIT_OK
        v_data = json.loads(cap_ver_json.out)
        assert v_data == {"verified": True, "certificate_status": "VERIFIED", "errors": []}

        # Stdin '-' verification
        monkeypatch.setattr("sys.stdin", io.StringIO(sched_json))
        rc_stdin = main(["verify", "-"])
        cap_stdin = capsys.readouterr()
        assert rc_stdin == EXIT_OK
        assert "Certificate: VERIFIED" in cap_stdin.out

    def test_verify_tampered_and_missing_certificate_return_exit_3(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _ = main(
            [
                "schedule",
                "-f",
                PRIM_64_POLY,
                "-s",
                "lane0:0x1:30",
                "-s",
                "lane1:x^40:30",
                "--json",
            ]
        )
        base_payload = json.loads(capsys.readouterr().out)

        # 1. Tamper steady_offset in certificate
        tampered = json.loads(json.dumps(base_payload))
        tampered["certificate"]["pairs"][0]["steady_offset"] = 41
        tampered_path = tmp_path / "tampered.json"
        tampered_path.write_text(json.dumps(tampered), encoding="utf-8")

        rc_tamp = main(["verify", str(tampered_path)])
        cap_tamp = capsys.readouterr()
        assert rc_tamp == EXIT_CERT_FAILED
        assert "certificate verification failed:" in cap_tamp.err

        # 2. Missing certificate (--no-cert artifact)
        _ = main(
            [
                "schedule",
                "-f",
                PRIM_64_POLY,
                "-s",
                "lane0:0x1:30",
                "-s",
                "lane1:x^40:30",
                "--no-cert",
                "--json",
            ]
        )
        no_cert_path = tmp_path / "no_cert.json"
        no_cert_path.write_text(capsys.readouterr().out, encoding="utf-8")
        rc_missing = main(["verify", str(no_cert_path)])
        cap_missing = capsys.readouterr()
        assert rc_missing == EXIT_CERT_FAILED
        assert "does not contain a certificate" in cap_missing.err

    def test_verify_budget_exceeded_partial_policy(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        rc_sched = main(
            [
                "schedule",
                "-f",
                XTS_AES_POLY,
                "-s",
                "lane0:0x1:100",
                "-s",
                "lane1:0x2c:100",
                "--max-prime",
                "17",
                "--json",
            ]
        )
        partial_json = capsys.readouterr().out
        assert rc_sched == EXIT_OK
        assert json.loads(partial_json)["certificate_status"] == "PARTIAL"

        partial_path = tmp_path / "partial.json"
        partial_path.write_text(partial_json, encoding="utf-8")

        # Default verify rejects PARTIAL with exit code 3
        rc_strict = main(["verify", str(partial_path)])
        cap_strict = capsys.readouterr()
        assert rc_strict == EXIT_CERT_FAILED
        assert "DLog prime subgroup exceeded max_prime budget" in cap_strict.err

        # --allow-partial accepts valid PARTIAL certificate with exit code 0 (verified=False)
        rc_allow = main(["verify", str(partial_path), "--allow-partial"])
        cap_allow = capsys.readouterr()
        assert rc_allow == EXIT_OK
        assert "Certificate: PARTIAL" in cap_allow.out

        rc_allow_json = main(["verify", str(partial_path), "--allow-partial", "--json"])
        cap_allow_json = capsys.readouterr()
        assert rc_allow_json == EXIT_OK
        allow_payload = json.loads(cap_allow_json.out)
        assert allow_payload["verified"] is False
        assert allow_payload["partial_valid"] is True
        assert allow_payload["certificate_status"] == "PARTIAL"

    def test_verify_malformed_schema_returns_exit_1(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        bad_syntax = tmp_path / "syntax.json"
        bad_syntax.write_text("{broken", encoding="utf-8")
        assert main(["verify", str(bad_syntax)]) == EXIT_INPUT_ERROR
        _ = capsys.readouterr()

        _ = main(["schedule", "-f", "x^4 + x + 1", "-s", "a:0x1:5", "--json"])
        valid_payload = json.loads(capsys.readouterr().out)

        # Coercive boolean where int belongs -> schema error (exit 1)
        bad_type = json.loads(json.dumps(valid_payload))
        bad_type["certificate"]["version"] = True
        bad_type_path = tmp_path / "bad_type.json"
        bad_type_path.write_text(json.dumps(bad_type), encoding="utf-8")
        assert main(["verify", str(bad_type_path)]) == EXIT_INPUT_ERROR
        assert "error:" in capsys.readouterr().err

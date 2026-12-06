"""Public CLI smoke tests."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from paircraft.cli import main


def test_version_reports_installed_version(capsys: pytest.CaptureFixture[str]) -> None:
    """The version command succeeds and emits one non-empty line."""
    assert main(["--version"]) == 0
    output = capsys.readouterr().out
    assert output.strip()
    assert output.count("\n") == 1


def test_default_command_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    """The default command exposes its available public behavior."""
    assert main([]) == 0
    assert "usage: paircraft" in capsys.readouterr().out


def test_single_cell_reproduction_command_exposes_required_inputs(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The scientific handoff command documents every authenticated input boundary."""

    with pytest.raises(SystemExit) as exit_info:
        main(["reproduce-oxford-fig1c", "--help"])
    assert exit_info.value.code == 0
    output = capsys.readouterr().out
    assert "--processed-npz" in output
    assert "--metadata" in output
    assert "--notebook" in output
    assert "--output-dir" in output


def test_single_cell_reproduction_command_dispatches_authenticated_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The CLI delegates exact paths and reports every generated artifact."""

    from paircraft.experiments import oxford_fig1c_report

    output = tmp_path / "result.json"

    def fake_reproduction(
        processed: Path, metadata: Path, notebook: Path, output_directory: Path
    ) -> tuple[Path, Path, Path]:
        assert (processed.name, metadata.name, notebook.name) == ("p.npz", "m.json", "n.ipynb")
        assert output_directory == tmp_path
        return output, tmp_path / "result.csv", tmp_path / "result.md"

    monkeypatch.setattr(oxford_fig1c_report, "reproduce_oxford_fig1c", fake_reproduction)
    assert (
        main(
            [
                "reproduce-oxford-fig1c",
                "--processed-npz",
                "p.npz",
                "--metadata",
                "m.json",
                "--notebook",
                "n.ipynb",
                "--output-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.splitlines() == [
        str(output),
        str(tmp_path / "result.csv"),
        str(tmp_path / "result.md"),
    ]


def test_corpus_command_exposes_audited_boundaries(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["build-oxford-calibration-corpus", "--help"])
    assert exit_info.value.code == 0
    output = capsys.readouterr().out
    assert all(
        option in output
        for option in ("--input-root", "--metadata", "--output-root", "--result-name")
    )


def test_corpus_command_dispatches_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from paircraft.experiments import oxford_corpus

    destination = tmp_path / "outputs/results/corpus"

    def fake_build(input_root: Path, metadata: Path, output_root: Path, result_name: str) -> Path:
        assert input_root == Path("inputs")
        assert metadata == Path("metadata.json")
        assert output_root == tmp_path / "outputs"
        assert result_name == "corpus"
        return destination

    monkeypatch.setattr(oxford_corpus, "build_oxford_calibration_corpus", fake_build)
    assert (
        main(
            [
                "build-oxford-calibration-corpus",
                "--input-root",
                "inputs",
                "--metadata",
                "metadata.json",
                "--output-root",
                str(tmp_path / "outputs"),
                "--result-name",
                "corpus",
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.strip() == str(destination)


def test_benchmark_demo_command_exposes_ignored_output_boundary(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["run-benchmark-demo", "--help"])
    assert exit_info.value.code == 0
    output = capsys.readouterr().out
    assert "--output-root" in output
    assert "simulator-only" in output


def test_benchmark_demo_command_dispatches_and_reports_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from paircraft.benchmark import demo
    from paircraft.benchmark.demo import BenchmarkDemoArtifacts

    bundle = tmp_path / "agent-bundle"
    summary = tmp_path / "summary.json"

    def fake_demo(output_root: Path) -> BenchmarkDemoArtifacts:
        assert output_root == tmp_path
        return BenchmarkDemoArtifacts(bundle, summary, "a" * 64)

    monkeypatch.setattr(demo, "run_benchmark_demo", fake_demo)
    assert main(["run-benchmark-demo", "--output-root", str(tmp_path)]) == 0
    assert capsys.readouterr().out.splitlines() == [str(bundle), str(summary)]


def test_maeda_recovery_command_prints_result_and_summary(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    import paircraft.design.maeda_recovery as recovery_module

    study = {
        "result_sha256": "a" * 64,
        "plain_english_summary": "Synthetic lower bound.",
    }
    output = tmp_path / "result.json"
    monkeypatch.setattr(recovery_module, "run_maeda_recovery_study", lambda *_: study)
    monkeypatch.setattr(recovery_module, "publish_maeda_recovery_study", lambda *_: output)
    result = main(
        [
            "run-maeda-recovery-study",
            "--sensitivity-bundle",
            str(tmp_path / "bundle.json"),
            "--sensitivity-qa",
            str(tmp_path / "qa.json"),
            "--output-root",
            str(tmp_path),
        ]
    )
    assert result == 0
    assert capsys.readouterr().out.splitlines() == [str(output), "Synthetic lower bound."]


def test_cross_system_command_dispatches_and_prints_guidance(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    import paircraft.design.cross_system as cross_system

    audit = {"result_sha256": "a" * 64, "qbi_discovery_guidance": "Ask for raw data."}
    destination = tmp_path / "audit.json"
    monkeypatch.setattr(cross_system, "build_cross_system_evidence_audit", lambda *_: audit)
    monkeypatch.setattr(cross_system, "publish_cross_system_evidence_audit", lambda *_: destination)
    assert (
        main(
            [
                "audit-cross-system-evidence",
                "--xu-figure-2-workbook",
                str(tmp_path / "source.xlsx"),
                "--output-root",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.splitlines() == [str(destination), "Ask for raw data."]


def test_xu_conformance_command_dispatches_and_reports_verdict(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    import paircraft.design.xu2021_conformance as conformance

    report = {"result_sha256": "a" * 64, "overall_conformance": False}
    destination = tmp_path / "conformance.json"
    monkeypatch.setattr(conformance, "run_xu2021_figure4_conformance", lambda *_: report)
    monkeypatch.setattr(conformance, "publish_xu2021_figure4_conformance", lambda *_: destination)
    assert (
        main(
            [
                "validate-xu2021-figure4",
                "--source-workbook",
                str(tmp_path / "figure4.xlsx"),
                "--output-root",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.splitlines() == [
        str(destination),
        "overall_conformance=False",
    ]


def test_xu_field_ridge_command_dispatches_and_reports_verdict(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    import paircraft.design.xu2021_field_ridge as ridge
    import paircraft.experiments.xu2021 as xu

    report = {"result_sha256": "a" * 64, "verdict": "geometry_only"}
    destination = tmp_path / "ridge.json"
    monkeypatch.setattr(
        xu,
        "load_xu2021_figure_2",
        lambda *_: (SimpleNamespace(series_id="xu2021-fig2ab-de"),),
    )
    monkeypatch.setattr(ridge, "run_xu2021_field_ridge_audit", lambda *_: report)
    monkeypatch.setattr(ridge, "publish_xu2021_field_ridge_audit", lambda *_: destination)
    assert (
        main(
            [
                "audit-xu2021-field-ridge",
                "--source-workbook",
                str(tmp_path / "figure2.xlsx"),
                "--conformance-report",
                str(tmp_path / "conformance.json"),
                "--output-root",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.splitlines() == [
        str(destination),
        "verdict=geometry_only",
    ]


def test_xu_surrogate_command_dispatches_and_reports_verdict(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    import paircraft.design.xu2021_surrogate as surrogate
    import paircraft.experiments.xu2021 as xu

    report = {"result_sha256": "b" * 64, "verdict": "refused"}
    monkeypatch.setattr(
        xu,
        "load_xu2021_figure_2",
        lambda *_: (SimpleNamespace(series_id="xu2021-fig2ab-de"),),
    )
    monkeypatch.setattr(surrogate, "build_xu2021_field_surrogate", lambda *_: report)
    assert (
        main(
            [
                "build-xu2021-field-surrogate",
                "--source-workbook",
                str(tmp_path / "figure2.xlsx"),
                "--conformance-report",
                str(tmp_path / "conformance.json"),
                "--output-root",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.splitlines() == [
        str(tmp_path / f"xu2021-surrogate-{'b' * 64}.json"),
        "verdict=refused",
    ]


def test_new_measurement_design_commands_expose_their_boundaries(
    capsys: pytest.CaptureFixture[str],
) -> None:
    for command, options in (
        ("prepare-xu2021-local-recovery", ("--ridge-report", "--output-root")),
        (
            "run-xu2021-local-recovery",
            ("--contract", "--output-root", "--compatible-checkpoint-dir"),
        ),
        (
            "prepare-xu2021-narrow-local-recovery",
            ("--parent-result", "--parent-bundle", "--output-root"),
        ),
        (
            "run-xu2021-narrow-local-recovery",
            ("--contract", "--output-root", "--compatible-checkpoint-dir"),
        ),
        ("prepare-maglov2-readout-design", ("--output-root",)),
        ("run-maglov2-readout-sweep", ("--contract", "--output-root")),
        ("audit-maglov2-candidate-readiness", ("--output-root",)),
        ("audit-maglov2-odmr-axis", ("--metadata", "--notebook", "--output-root")),
        (
            "analyze-maglov2-odmr-spectra",
            (
                "--input-root",
                "--provider-record",
                "--metadata",
                "--panel-d-notebook",
                "--panel-e-notebook",
                "--panel-d-cache",
                "--output-root",
            ),
        ),
        (
            "build-qbi-measurement-guidance",
            ("--cry4-contract", "--maglov2-contract", "--output-root"),
        ),
        (
            "build-qbi-numeric-guidance",
            (
                "--broad-cry4-result",
                "--broad-cry4-bundle",
                "--cry4-result",
                "--cry4-bundle",
                "--maglov2-result",
                "--output-root",
            ),
        ),
    ):
        with pytest.raises(SystemExit) as exit_info:
            main([command, "--help"])
        assert exit_info.value.code == 0
        output = capsys.readouterr().out
        assert all(option in output for option in options)


def test_maglov2_design_command_reports_field_refusal(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    import paircraft.design.maglov_readout as maglov

    contract = {
        "result_sha256": "c" * 64,
        "tesla_optimization_status": "refused_missing_forward_map",
    }
    destination = tmp_path / "maglov.json"
    monkeypatch.setattr(maglov, "maglov2_readout_design_contract", lambda: contract)
    monkeypatch.setattr(maglov, "publish_maglov2_readout_design_contract", lambda *_: destination)

    assert main(["prepare-maglov2-readout-design", "--output-root", str(tmp_path)]) == 0
    assert capsys.readouterr().out.splitlines() == [
        str(destination),
        "tesla_optimization_status=refused_missing_forward_map",
    ]


def test_xu_local_runner_command_reports_bounded_result(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    import paircraft.design.xu2021_local_recovery_runner as local_runner

    bundle = tmp_path / "bundle.json"
    result = tmp_path / "result.json"
    document = {"plain_english_summary": "Synthetic conditional lower bounds only."}
    monkeypatch.setattr(
        local_runner,
        "run_xu2021_local_recovery",
        lambda *_, **__: (bundle, result, document),
    )

    assert (
        main(
            [
                "run-xu2021-local-recovery",
                "--contract",
                str(tmp_path / "contract.json"),
                "--output-root",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.splitlines() == [
        str(bundle),
        str(result),
        "Synthetic conditional lower bounds only.",
    ]


def test_maglov2_sweep_command_reports_bounded_result(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    import paircraft.design.maglov_readout_sweep as sweep

    destination = tmp_path / "sweep.json"
    document = {"plain_english_summary": "Readout kinetics only."}
    monkeypatch.setattr(sweep, "run_maglov2_readout_sweep", lambda *_: (destination, document))

    assert (
        main(
            [
                "run-maglov2-readout-sweep",
                "--contract",
                str(tmp_path / "contract.json"),
                "--output-root",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.splitlines() == [str(destination), "Readout kinetics only."]


def test_maglov2_candidate_command_reports_scientific_refusal(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    import paircraft.design.maglov2_candidate as candidate

    destination = tmp_path / "readiness.json"
    report = {
        "readiness": {"execution_status": "refused"},
        "plain_english_summary": "Candidate mechanism; incomplete forward map.",
    }
    monkeypatch.setattr(candidate, "build_maglov2_candidate_readiness", lambda: report)
    monkeypatch.setattr(candidate, "publish_maglov2_candidate_readiness", lambda *_: destination)

    assert main(["audit-maglov2-candidate-readiness", "--output-root", str(tmp_path)]) == 0
    assert capsys.readouterr().out.splitlines() == [
        str(destination),
        "execution_status=refused",
        "Candidate mechanism; incomplete forward map.",
    ]


def test_maglov2_odmr_axis_command_reports_conformance_failure(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    import paircraft.design.maglov2_odmr_conformance as conformance

    destination = tmp_path / "odmr-axis.json"
    report = {
        "conformance": {"status": "failed_axis_preservation"},
        "plain_english_summary": "Corrected-axis reprocessing is required.",
    }
    monkeypatch.setattr(conformance, "build_maglov2_odmr_axis_conformance", lambda *_: report)
    monkeypatch.setattr(
        conformance, "publish_maglov2_odmr_axis_conformance", lambda *_: destination
    )

    assert (
        main(
            [
                "audit-maglov2-odmr-axis",
                "--metadata",
                str(tmp_path / "metadata.json"),
                "--notebook",
                str(tmp_path / "panel-e.ipynb"),
                "--output-root",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.splitlines() == [
        str(destination),
        "conformance_status=failed_axis_preservation",
        "Corrected-axis reprocessing is required.",
    ]


def test_maglov2_odmr_feature_command_preserves_forward_model_refusal(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    import paircraft.design.maglov2_odmr_features as features

    destination = tmp_path / "features.json"
    report = {
        "forward_model_readiness": "still_refused",
        "plain_english_summary": "Retrospective spectroscopy diagnostics only.",
    }
    monkeypatch.setattr(
        features, "run_maglov2_odmr_feature_audit", lambda **_: (destination, report)
    )

    assert (
        main(
            [
                "analyze-maglov2-odmr-spectra",
                "--input-root",
                str(tmp_path),
                "--provider-record",
                str(tmp_path / "provider.json"),
                "--metadata",
                str(tmp_path / "metadata.json"),
                "--panel-d-notebook",
                str(tmp_path / "d.ipynb"),
                "--panel-e-notebook",
                str(tmp_path / "e.ipynb"),
                "--panel-d-cache",
                str(tmp_path / "cache.npz"),
                "--output-root",
                str(tmp_path / "outputs"),
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.splitlines() == [
        str(destination),
        "forward_model_readiness=still_refused",
        "Retrospective spectroscopy diagnostics only.",
    ]


def test_xu_narrow_runner_command_reports_adaptive_boundary(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    import paircraft.design.xu2021_narrow_recovery as narrow

    bundle = tmp_path / "narrow-bundle.json"
    result = tmp_path / "narrow-result.json"
    document = {"plain_english_summary": "Adaptive post-selection synthetic result only."}
    monkeypatch.setattr(narrow, "run_narrow_recovery", lambda *_, **__: (bundle, result, document))

    assert (
        main(
            [
                "run-xu2021-narrow-local-recovery",
                "--contract",
                str(tmp_path / "contract.json"),
                "--output-root",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.splitlines() == [
        str(bundle),
        str(result),
        "Adaptive post-selection synthetic result only.",
    ]


def test_refine_xu2021_field_surrogate_command_reports_refused_certificate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import paircraft.design.xu2021_surrogate as surrogate

    base_report = tmp_path / "base.json"
    output_root = tmp_path / "outputs"
    result_hash = "a" * 64

    def refine(source: Path, destination: Path) -> dict[str, object]:
        assert source == base_report
        assert destination == output_root
        return {"result_sha256": result_hash, "verdict": "refused"}

    monkeypatch.setattr(surrogate, "build_xu2021_adaptive_surrogate", refine)

    assert (
        main(
            [
                "refine-xu2021-field-surrogate",
                "--base-report",
                str(base_report),
                "--output-root",
                str(output_root),
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.splitlines() == [
        str(output_root / f"xu2021-adaptive-surrogate-{result_hash}.json"),
        "verdict=refused",
    ]


def test_qbi_guidance_command_prints_bounded_summary(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    import paircraft.design.qbi_guidance as qbi

    guidance = {"result_sha256": "d" * 64, "discovery_call_summary": "Bounded ask."}
    destination = tmp_path / "qbi.json"
    monkeypatch.setattr(qbi, "build_qbi_measurement_guidance_from_paths", lambda *_: guidance)
    monkeypatch.setattr(qbi, "publish_qbi_measurement_guidance", lambda *_: destination)

    assert (
        main(
            [
                "build-qbi-measurement-guidance",
                "--cry4-contract",
                str(tmp_path / "cry4.json"),
                "--maglov2-contract",
                str(tmp_path / "maglov2.json"),
                "--output-root",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.splitlines() == [str(destination), "Bounded ask."]


def test_qbi_numeric_guidance_command_prints_result_backed_summary(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    import paircraft.design.qbi_numeric_guidance as qbi

    destination = tmp_path / "qbi-v2.json"
    document = {"discovery_call_summary": "Strict result-backed ask."}
    monkeypatch.setattr(
        qbi,
        "publish_qbi_numeric_guidance_from_paths",
        lambda *_: (destination, document),
    )

    assert (
        main(
            [
                "build-qbi-numeric-guidance",
                "--broad-cry4-result",
                str(tmp_path / "broad-cry4.json"),
                "--broad-cry4-bundle",
                str(tmp_path / "broad-cry4-bundle.json"),
                "--cry4-result",
                str(tmp_path / "cry4.json"),
                "--cry4-bundle",
                str(tmp_path / "cry4-bundle.json"),
                "--maglov2-result",
                str(tmp_path / "maglov2.json"),
                "--output-root",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.splitlines() == [str(destination), "Strict result-backed ask."]

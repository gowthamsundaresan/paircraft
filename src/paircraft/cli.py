"""Command-line interface for Paircraft."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from paircraft import __version__


def build_parser() -> argparse.ArgumentParser:
    """Build the public command-line parser."""
    parser = argparse.ArgumentParser(
        prog="paircraft",
        description=(
            "Auditable radical-pair simulation, evidence, audit, and agent-benchmark "
            "infrastructure being built toward magnetosensitive protein design."
        ),
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Print the installed Paircraft version and exit.",
    )
    subparsers = parser.add_subparsers(dest="command")
    reproduce = subparsers.add_parser(
        "reproduce-oxford-fig1c",
        help="Reproduce the authenticated final Oxford Figure 1c processed-trace analysis.",
    )
    reproduce.add_argument("--processed-npz", required=True, type=Path)
    reproduce.add_argument("--metadata", required=True, type=Path)
    reproduce.add_argument("--notebook", required=True, type=Path)
    reproduce.add_argument("--output-dir", required=True, type=Path)
    corpus = subparsers.add_parser(
        "build-oxford-calibration-corpus",
        help="Build the audited Tier-D Oxford v3 descriptive corpus.",
    )
    corpus.add_argument("--input-root", required=True, type=Path)
    corpus.add_argument("--metadata", required=True, type=Path)
    corpus.add_argument("--output-root", required=True, type=Path)
    corpus.add_argument("--result-name", required=True)
    benchmark = subparsers.add_parser(
        "run-benchmark-demo",
        help="Run the simulator-only adaptive-prediction benchmark demonstration.",
        description="Run the simulator-only adaptive-prediction benchmark demonstration.",
    )
    benchmark.add_argument(
        "--output-root",
        required=True,
        type=Path,
        help=(
            "Caller-selected generated-output directory; use gitignored outputs/ for local runs."
        ),
    )
    recovery = subparsers.add_parser(
        "run-maeda-recovery-study",
        help="Run the synthetic Maeda calibration measurement-design study.",
        description="Run the synthetic Maeda calibration measurement-design study.",
    )
    recovery.add_argument("--sensitivity-bundle", required=True, type=Path)
    recovery.add_argument("--sensitivity-qa", required=True, type=Path)
    recovery.add_argument(
        "--output-root",
        required=True,
        type=Path,
        help="Caller-selected generated-output directory; use gitignored outputs/ locally.",
    )
    cross_system = subparsers.add_parser(
        "audit-cross-system-evidence",
        help="Audit public Cry4 observations and cross-system model readiness.",
        description="Audit public Cry4 observations and cross-system model readiness.",
    )
    cross_system.add_argument("--xu-figure-2-workbook", required=True, type=Path)
    cross_system.add_argument(
        "--output-root",
        required=True,
        type=Path,
        help="Caller-selected generated-output directory; use gitignored outputs/ locally.",
    )
    xu_conformance = subparsers.add_parser(
        "validate-xu2021-figure4",
        help="Compare the Xu 2021 Figure 4 reconstruction with deposited surfaces.",
        description="Compare the Xu 2021 Figure 4 reconstruction with deposited surfaces.",
    )
    xu_conformance.add_argument("--source-workbook", required=True, type=Path)
    xu_conformance.add_argument(
        "--output-root",
        required=True,
        type=Path,
        help="Caller-selected generated-output directory; use gitignored outputs/ locally.",
    )
    xu_ridge = subparsers.add_parser(
        "audit-xu2021-field-ridge",
        help="Audit effective-rate and optical-scale geometry for ErCry4 WT pH 8.",
        description="Audit effective-rate and optical-scale geometry for ErCry4 WT pH 8.",
    )
    xu_ridge.add_argument("--source-workbook", required=True, type=Path)
    xu_ridge.add_argument("--conformance-report", required=True, type=Path)
    xu_ridge.add_argument(
        "--output-root",
        required=True,
        type=Path,
        help="Caller-selected generated-output directory; use gitignored outputs/ locally.",
    )
    xu_surrogate = subparsers.add_parser(
        "build-xu2021-field-surrogate",
        help="Build and certify the crash-resumable Xu effective-rate interpolation grid.",
        description="Build and certify the crash-resumable Xu effective-rate interpolation grid.",
    )
    xu_surrogate.add_argument("--source-workbook", required=True, type=Path)
    xu_surrogate.add_argument("--conformance-report", required=True, type=Path)
    xu_surrogate.add_argument("--output-root", required=True, type=Path)
    xu_adaptive = subparsers.add_parser(
        "refine-xu2021-field-surrogate",
        help="Adaptively refine and independently certify a Xu field surrogate.",
        description="Adaptively refine and independently certify a Xu field surrogate.",
    )
    xu_adaptive.add_argument("--base-report", required=True, type=Path)
    xu_adaptive.add_argument("--output-root", required=True, type=Path)
    xu_local = subparsers.add_parser(
        "prepare-xu2021-local-recovery",
        help="Freeze the certified-local Cry4 recovery-study contract.",
    )
    xu_local.add_argument("--ridge-report", required=True, type=Path)
    xu_local.add_argument("--output-root", required=True, type=Path)
    xu_local_run = subparsers.add_parser(
        "run-xu2021-local-recovery",
        help="Execute and replay-authenticate the synthetic Cry4 local-recovery study.",
    )
    xu_local_run.add_argument("--contract", required=True, type=Path)
    xu_local_run.add_argument("--output-root", required=True, type=Path)
    xu_local_run.add_argument("--compatible-checkpoint-dir", type=Path)
    xu_narrow = subparsers.add_parser(
        "prepare-xu2021-narrow-local-recovery",
        help="Freeze the adaptive untouched-grid Cry4 follow-up contract.",
    )
    xu_narrow.add_argument("--parent-result", required=True, type=Path)
    xu_narrow.add_argument("--parent-bundle", required=True, type=Path)
    xu_narrow.add_argument("--output-root", required=True, type=Path)
    xu_narrow_run = subparsers.add_parser(
        "run-xu2021-narrow-local-recovery",
        help="Execute and replay-authenticate the adaptive Cry4 follow-up.",
    )
    xu_narrow_run.add_argument("--contract", required=True, type=Path)
    xu_narrow_run.add_argument("--output-root", required=True, type=Path)
    xu_narrow_run.add_argument("--compatible-checkpoint-dir", type=Path)
    maglov2 = subparsers.add_parser(
        "prepare-maglov2-readout-design",
        help="Freeze the MagLOV2 readout-only synthetic-design contract.",
    )
    maglov2.add_argument("--output-root", required=True, type=Path)
    maglov2_run = subparsers.add_parser(
        "run-maglov2-readout-sweep",
        help="Run the deterministic synthetic MagLOV2 readout recovery sweep.",
    )
    maglov2_run.add_argument("--contract", required=True, type=Path)
    maglov2_run.add_argument("--output-root", required=True, type=Path)
    maglov2_candidate = subparsers.add_parser(
        "audit-maglov2-candidate-readiness",
        help="Audit public MagLOV2 candidate-model readiness and build the bounded QBI ask.",
    )
    maglov2_candidate.add_argument("--output-root", required=True, type=Path)
    maglov2_odmr = subparsers.add_parser(
        "audit-maglov2-odmr-axis",
        help="Audit the deposited Oxford MagLOV2 Figure 1e frequency-axis transformation.",
    )
    maglov2_odmr.add_argument("--metadata", required=True, type=Path)
    maglov2_odmr.add_argument("--notebook", required=True, type=Path)
    maglov2_odmr.add_argument("--output-root", required=True, type=Path)
    maglov2_odmr_features = subparsers.add_parser(
        "analyze-maglov2-odmr-spectra",
        help="Reprocess authenticated Oxford MagLOV2 ODMR spectra on the acquisition axis.",
    )
    maglov2_odmr_features.add_argument("--input-root", required=True, type=Path)
    maglov2_odmr_features.add_argument("--provider-record", required=True, type=Path)
    maglov2_odmr_features.add_argument("--metadata", required=True, type=Path)
    maglov2_odmr_features.add_argument("--panel-d-notebook", required=True, type=Path)
    maglov2_odmr_features.add_argument("--panel-e-notebook", required=True, type=Path)
    maglov2_odmr_features.add_argument("--panel-d-cache", required=True, type=Path)
    maglov2_odmr_features.add_argument("--output-root", required=True, type=Path)
    qbi = subparsers.add_parser(
        "build-qbi-measurement-guidance",
        help="Federate Cry4 and MagLOV2 contracts into a bounded QBI measurement ask.",
    )
    qbi.add_argument("--cry4-contract", required=True, type=Path)
    qbi.add_argument("--maglov2-contract", required=True, type=Path)
    qbi.add_argument("--output-root", required=True, type=Path)
    qbi_numeric = subparsers.add_parser(
        "build-qbi-numeric-guidance",
        help="Build strict result-backed Cry4 and MagLOV2 discovery-call guidance.",
    )
    qbi_numeric.add_argument("--broad-cry4-result", required=True, type=Path)
    qbi_numeric.add_argument("--broad-cry4-bundle", required=True, type=Path)
    qbi_numeric.add_argument("--cry4-result", required=True, type=Path)
    qbi_numeric.add_argument("--cry4-bundle", required=True, type=Path)
    qbi_numeric.add_argument("--maglov2-result", required=True, type=Path)
    qbi_numeric.add_argument("--output-root", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the Paircraft command-line interface."""
    args = build_parser().parse_args(argv)
    if args.version:
        print(__version__)
        return 0
    if args.command == "reproduce-oxford-fig1c":
        from paircraft.experiments.oxford_fig1c_report import reproduce_oxford_fig1c

        paths = reproduce_oxford_fig1c(
            cast(Path, args.processed_npz),
            cast(Path, args.metadata),
            cast(Path, args.notebook),
            cast(Path, args.output_dir),
        )
        for path in paths:
            print(path)
        return 0
    if args.command == "build-oxford-calibration-corpus":
        from paircraft.experiments.oxford_corpus import build_oxford_calibration_corpus

        destination = build_oxford_calibration_corpus(
            cast(Path, args.input_root),
            cast(Path, args.metadata),
            cast(Path, args.output_root),
            cast(str, args.result_name),
        )
        print(destination)
        return 0
    if args.command == "run-benchmark-demo":
        from paircraft.benchmark.demo import run_benchmark_demo

        artifacts = run_benchmark_demo(cast(Path, args.output_root))
        print(artifacts.agent_bundle_directory)
        print(artifacts.summary_path)
        return 0
    if args.command == "run-maeda-recovery-study":
        from paircraft.design.maeda_recovery import (
            publish_maeda_recovery_study,
            run_maeda_recovery_study,
        )

        study = run_maeda_recovery_study(
            cast(Path, args.sensitivity_bundle),
            cast(Path, args.sensitivity_qa),
        )
        destination = publish_maeda_recovery_study(study, cast(Path, args.output_root))
        print(destination)
        print(study["plain_english_summary"])
        return 0
    if args.command == "audit-cross-system-evidence":
        from paircraft.design.cross_system import (
            build_cross_system_evidence_audit,
            publish_cross_system_evidence_audit,
        )

        audit = build_cross_system_evidence_audit(cast(Path, args.xu_figure_2_workbook))
        destination = publish_cross_system_evidence_audit(audit, cast(Path, args.output_root))
        print(destination)
        print(audit["qbi_discovery_guidance"])
        return 0
    if args.command == "validate-xu2021-figure4":
        from paircraft.design.xu2021_conformance import (
            publish_xu2021_figure4_conformance,
            run_xu2021_figure4_conformance,
        )

        report = run_xu2021_figure4_conformance(cast(Path, args.source_workbook))
        destination = publish_xu2021_figure4_conformance(report, cast(Path, args.output_root))
        print(destination)
        print(f"overall_conformance={report['overall_conformance']}")
        return 0
    if args.command == "audit-xu2021-field-ridge":
        from paircraft.design.xu2021_field_ridge import (
            publish_xu2021_field_ridge_audit,
            run_xu2021_field_ridge_audit,
        )
        from paircraft.experiments.xu2021 import load_xu2021_figure_2

        series = next(
            item
            for item in load_xu2021_figure_2(cast(Path, args.source_workbook))
            if item.series_id == "xu2021-fig2ab-de"
        )
        report = run_xu2021_field_ridge_audit(
            series,
            cast(Path, args.conformance_report),
        )
        destination = publish_xu2021_field_ridge_audit(report, cast(Path, args.output_root))
        print(destination)
        print(f"verdict={report['verdict']}")
        return 0
    if args.command == "build-xu2021-field-surrogate":
        from paircraft.design.xu2021_surrogate import build_xu2021_field_surrogate
        from paircraft.experiments.xu2021 import load_xu2021_figure_2

        series = next(
            item
            for item in load_xu2021_figure_2(cast(Path, args.source_workbook))
            if item.series_id == "xu2021-fig2ab-de"
        )
        report = build_xu2021_field_surrogate(
            series,
            cast(Path, args.conformance_report),
            cast(Path, args.output_root),
        )
        print(cast(Path, args.output_root) / f"xu2021-surrogate-{report['result_sha256']}.json")
        print(f"verdict={report['verdict']}")
        return 0
    if args.command == "refine-xu2021-field-surrogate":
        from paircraft.design.xu2021_surrogate import build_xu2021_adaptive_surrogate

        report = build_xu2021_adaptive_surrogate(
            cast(Path, args.base_report),
            cast(Path, args.output_root),
        )
        destination = cast(Path, args.output_root) / (
            f"xu2021-adaptive-surrogate-{report['result_sha256']}.json"
        )
        print(destination)
        print(f"verdict={report['verdict']}")
        return 0
    if args.command == "prepare-xu2021-local-recovery":
        from paircraft.design.xu2021_local_recovery import (
            load_xu_field_ridge,
            publish_xu_local_recovery_contract,
            xu_local_recovery_contract,
        )

        contract = xu_local_recovery_contract(load_xu_field_ridge(cast(Path, args.ridge_report)))
        destination = publish_xu_local_recovery_contract(contract, cast(Path, args.output_root))
        print(destination)
        print(f"execution_status={contract['execution_status']}")
        return 0
    if args.command == "run-xu2021-local-recovery":
        from paircraft.design.xu2021_local_recovery_runner import run_xu2021_local_recovery

        bundle, result, document = run_xu2021_local_recovery(
            cast(Path, args.contract),
            cast(Path, args.output_root),
            compatible_checkpoint_dir=cast(Path | None, args.compatible_checkpoint_dir),
        )
        print(bundle)
        print(result)
        print(document["plain_english_summary"])
        return 0
    if args.command == "prepare-xu2021-narrow-local-recovery":
        from paircraft.design.xu2021_narrow_recovery import (
            prepare_narrow_recovery_contract,
        )

        destination = prepare_narrow_recovery_contract(
            cast(Path, args.parent_result),
            cast(Path, args.parent_bundle),
            cast(Path, args.output_root),
        )
        print(destination)
        return 0
    if args.command == "run-xu2021-narrow-local-recovery":
        from paircraft.design.xu2021_narrow_recovery import run_narrow_recovery

        bundle, result, document = run_narrow_recovery(
            cast(Path, args.contract),
            cast(Path, args.output_root),
            compatible_checkpoint_dir=cast(Path | None, args.compatible_checkpoint_dir),
        )
        print(bundle)
        print(result)
        print(document["plain_english_summary"])
        return 0
    if args.command == "prepare-maglov2-readout-design":
        from paircraft.design.maglov_readout import (
            maglov2_readout_design_contract,
            publish_maglov2_readout_design_contract,
        )

        contract = maglov2_readout_design_contract()
        destination = publish_maglov2_readout_design_contract(
            contract, cast(Path, args.output_root)
        )
        print(destination)
        print(f"tesla_optimization_status={contract['tesla_optimization_status']}")
        return 0
    if args.command == "run-maglov2-readout-sweep":
        from paircraft.design.maglov_readout_sweep import run_maglov2_readout_sweep

        destination, sweep_result = run_maglov2_readout_sweep(
            cast(Path, args.contract), cast(Path, args.output_root)
        )
        print(destination)
        print(sweep_result["plain_english_summary"])
        return 0
    if args.command == "audit-maglov2-candidate-readiness":
        from paircraft.design.maglov2_candidate import (
            build_maglov2_candidate_readiness,
            publish_maglov2_candidate_readiness,
        )

        report = build_maglov2_candidate_readiness()
        destination = publish_maglov2_candidate_readiness(report, cast(Path, args.output_root))
        readiness = cast(dict[str, object], report["readiness"])
        print(destination)
        print(f"execution_status={readiness['execution_status']}")
        print(report["plain_english_summary"])
        return 0
    if args.command == "audit-maglov2-odmr-axis":
        from paircraft.design.maglov2_odmr_conformance import (
            build_maglov2_odmr_axis_conformance,
            publish_maglov2_odmr_axis_conformance,
        )

        report = build_maglov2_odmr_axis_conformance(
            cast(Path, args.metadata), cast(Path, args.notebook)
        )
        destination = publish_maglov2_odmr_axis_conformance(report, cast(Path, args.output_root))
        conformance = cast(dict[str, object], report["conformance"])
        print(destination)
        print(f"conformance_status={conformance['status']}")
        print(report["plain_english_summary"])
        return 0
    if args.command == "analyze-maglov2-odmr-spectra":
        from paircraft.design.maglov2_odmr_features import run_maglov2_odmr_feature_audit

        destination, report = run_maglov2_odmr_feature_audit(
            input_root=cast(Path, args.input_root),
            provider_record_path=cast(Path, args.provider_record),
            metadata_path=cast(Path, args.metadata),
            panel_d_notebook_path=cast(Path, args.panel_d_notebook),
            panel_e_notebook_path=cast(Path, args.panel_e_notebook),
            panel_d_cache_path=cast(Path, args.panel_d_cache),
            output_root=cast(Path, args.output_root),
        )
        print(destination)
        print(f"forward_model_readiness={report['forward_model_readiness']}")
        print(report["plain_english_summary"])
        return 0
    if args.command == "build-qbi-measurement-guidance":
        from paircraft.design.qbi_guidance import (
            build_qbi_measurement_guidance_from_paths,
            publish_qbi_measurement_guidance,
        )

        guidance = build_qbi_measurement_guidance_from_paths(
            cast(Path, args.cry4_contract), cast(Path, args.maglov2_contract)
        )
        destination = publish_qbi_measurement_guidance(guidance, cast(Path, args.output_root))
        print(destination)
        print(guidance["discovery_call_summary"])
        return 0
    if args.command == "build-qbi-numeric-guidance":
        from paircraft.design.qbi_numeric_guidance import (
            publish_qbi_numeric_guidance_from_paths,
        )

        cry4_result = cast(Path, args.cry4_result)
        cry4_bundle = cast(Path, args.cry4_bundle)
        maglov2_result = cast(Path, args.maglov2_result)
        destination, guidance = publish_qbi_numeric_guidance_from_paths(
            cast(Path, args.broad_cry4_result),
            cast(Path, args.broad_cry4_bundle),
            cry4_result,
            cry4_bundle,
            maglov2_result,
            cast(Path, args.output_root),
        )
        print(destination)
        print(guidance["discovery_call_summary"])
        return 0

    build_parser().print_help()
    return 0

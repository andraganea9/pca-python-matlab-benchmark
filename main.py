import argparse
import json
import logging
from pathlib import Path


def load_config(profile: str, custom: Path | None = None) -> dict:
    """Incarca un profil experimental."""
    path = custom or Path(__file__).parent / "configs" / f"{profile}.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    positive = ("threads", "repeats", "timeout_s", "memory_limit_mib", "rss_interval_s")
    if any(key in config and config[key] <= 0 for key in positive) or config.get("warmup", 0) < 0:
        raise ValueError(f"Invalid iteration, thread or resource configuration in {path}")
    return config


def main() -> int:
    """Dispatch an experimental command."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="Run automatic tests, theory figures and E1")
    bench = commands.add_parser("benchmark", help="Measure the numerical PCA experiments")
    bench.add_argument("--profile", choices=["quick", "full"], default="quick")
    bench.add_argument("--experiment", choices=["E1", "E2", "E3", "E4", "E5", "E6", "E9"])
    bench.add_argument("--config", type=Path, help="Override the profile with a complete JSON file")
    bench.add_argument("--resume", help="Retry a comparative run using its verified inputs")
    bench.add_argument("--continue-from", help="Reuse valid per-method checkpoints from a comparative run")
    supplement = commands.add_parser("supplement", help="Run a scoped pre-Full experiment")
    supplement.add_argument("study", choices=["fresh-rss", "timing-rounds", "controlled-precision", "semantic-latency"])
    supplement.add_argument("--matlab", type=Path)
    supplement.add_argument("--pilot", action="store_true", help="Run the smaller pilot protocol")
    supplement.add_argument("--allow-long", action="store_true", help="Authorize an E7-S run estimated above 45 minutes")
    bench.add_argument("--comparative", action="store_true", help="Use the shared-data protocol for a Python-only run")
    for sub in (validate, bench):
        sub.add_argument("--environment", choices=["python", "matlab", "both"], default="python")
        sub.add_argument("--matlab", type=Path, help="MATLAB executable")
    compare = commands.add_parser("compare", help="Compare compatible Python and MATLAB runs")
    compare.add_argument("--python-run", required=True)
    compare.add_argument("--matlab-run", required=True)
    for name, description in {
        "prepare-data": "Download and verify the official SciFact dataset",
        "generate-embeddings": "Generate or reuse CPU MiniLM embeddings",
        "semantic": "Measure semantic search and amortization",
        "plots": "Generate publication figures",
        "report": "Generate tables and a measured-results report",
        "export-matlab": "Export shared synthetic and available semantic matrices",
    }.items():
        sub = commands.add_parser(name, help=description)
        if name in {"plots", "report"}:
            sub.add_argument("--run", help="Run ID under results/ (default: latest)")
        if name in {"generate-embeddings", "semantic", "export-matlab"}:
            sub.add_argument("--config", type=Path, help="Override the relevant JSON profile")
        if name == "export-matlab":
            sub.add_argument("--profile", choices=["quick", "full"], default="quick")
        if name == "report":
            sub.add_argument("--matlab-csv", type=Path, help="Optional MATLAB timings using the shared schema")
        if name == "semantic":
            sub.add_argument("--environment", choices=["python", "matlab", "both"], default="python")
            sub.add_argument("--matlab", type=Path)
            sub.add_argument("--resume", help="Retry missing designs from a comparative SciFact run")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        if args.command in {"validate", "benchmark"}:
            from python.experiments.run_experiments import benchmark
            if args.command == "validate" and args.environment != "matlab":
                import pytest
                from uuid import uuid4
                test_root = Path("results") / "tests" / uuid4().hex
                test_root.mkdir(parents=True)
                failure = pytest.main(["-q", "-o", f"cache_dir={test_root / 'cache'}",
                                       "--basetemp", str(test_root / "temp")])
                if failure:
                    return int(failure)
            checkpoint = getattr(args, "continue_from", None)
            if checkpoint and getattr(args, "resume", None):
                raise ValueError("Choose either --continue-from or --resume")
            if args.environment != "python" or getattr(args, "comparative", False):
                from python.experiments.comparative import benchmark_comparative
                validation = args.command == "validate"
                profile = "quick" if validation else args.profile
                result = benchmark_comparative(load_config(profile, None if validation else args.config),
                                               profile, "E1" if validation else args.experiment,
                                               args.environment, args.matlab, validation,
                                               getattr(args, "resume", None), checkpoint=checkpoint)
                print(result)
                completion = json.loads((result / "metadata" / "completion.json").read_text(encoding="utf-8"))
                return int(bool(completion["failed"] or completion.get("rss_failed", 0)
                                or validation and completion["equivalence_failures"]))
            if getattr(args, "resume", None) or checkpoint:
                raise ValueError("Continuation requires the comparative protocol")
            if args.command == "validate":
                from python.visualization.generate_figures import theory
                theory(Path("figures"))
                result = benchmark(load_config("quick"), "validation", "E1")
            else:
                result = benchmark(load_config(args.profile, args.config), args.profile, args.experiment)
            print(result)
        elif args.command == "supplement":
            if args.study == "semantic-latency":
                from python.experiments.semantic_latency import run
                print(run(dict(load_config("semantic"), **load_config("semantic_latency")),
                          args.matlab, args.pilot, allow_long=args.allow_long))
                return 0
            from python.experiments.pre_full import controlled_precision, fresh_rss, timing_rounds
            config = load_config("quick")
            if args.study == "fresh-rss":
                result = fresh_rss(config, args.matlab)
            elif args.study == "timing-rounds":
                result = timing_rounds(config, args.matlab, args.pilot)
            else:
                result = controlled_precision(config, args.matlab, args.pilot)
            print(result)
            completion = json.loads((result / "metadata" / "completion.json").read_text(encoding="utf-8"))
            return int(bool(completion["failed"] or completion.get("equivalence_failures", 0)))
        elif args.command == "prepare-data":
            from python.datasets.scifact_loader import prepare
            print(prepare())
        elif args.command == "generate-embeddings":
            from python.datasets.embedding_generator import embeddings
            print(embeddings(load_config("semantic", args.config)))
        elif args.command == "semantic":
            config = load_config("semantic", args.config)
            if args.environment == "python":
                if args.resume:
                    raise ValueError("--resume requires --environment matlab or both")
                from python.experiments.semantic_evaluation import evaluate
                print(evaluate(config))
            else:
                from python.experiments.comparative_semantic import evaluate_comparative, resume_semantic
                run = (resume_semantic(config, args.environment, args.matlab, args.resume)
                       if args.resume else evaluate_comparative(config, args.environment, args.matlab))
                print(run)
                completion = json.loads((run / "metadata" / "completion.json").read_text(encoding="utf-8"))
                return int(bool(completion["failed"] or completion["full_cosine_failures"]))
        elif args.command == "export-matlab":
            from python.datasets.export_data import export_profile
            print(export_profile(load_config(args.profile, args.config)))
        elif args.command == "compare":
            from python.utils.comparative_reporting import plot_comparative, report_comparative
            from python.utils.result_manager import select_run
            result = report_comparative(select_run(args.python_run), select_run(args.matlab_run))
            print(result)
            plot_comparative(result.parent)
        elif args.command in {"plots", "report"}:
            from python.utils.result_manager import select_run
            run = select_run(args.run)
            metadata = json.loads((run / "metadata" / "run.json").read_text(encoding="utf-8"))
            if metadata["config"].get("protocol_version"):
                from python.utils.comparative_reporting import plot_comparative, report_comparative
                print(plot_comparative(run) if args.command == "plots" else report_comparative(run))
            elif args.command == "plots":
                from python.visualization.generate_figures import run_plots
                run_plots(run)
            else:
                from python.utils.reporting import report
                print(report(run, args.matlab_csv))
    except (ValueError, RuntimeError, OSError, ImportError) as error:
        logging.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

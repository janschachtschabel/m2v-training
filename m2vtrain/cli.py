"""Command line: `python -m m2vtrain init-config|prepare|embed|run|extract-keywords|compare|upload ...`."""

from __future__ import annotations

import argparse
import logging
import signal
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from m2vtrain.config import RunConfig, load_config, save_config
from m2vtrain.sources import SYNTHETIC_DATASET
from m2vtrain.status import RunState, Status, write_status

EXIT_FAILED = 1
EXIT_CANCELLED = 130
LOG_FILE = "run.log"
_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


_MAX_NAME_CHARS = 60  # keeps run and model paths below Windows' 260-character limit
# Third-party loggers that would flood run.log: model2vec warns once per added token, httpx logs every request.
_QUIET_LOGGERS = {"model2vec.tokenizer": logging.ERROR, "httpx": logging.WARNING, "huggingface_hub": logging.WARNING}


def new_run_dir(config: RunConfig, root: Path = Path(".")) -> Path:
    """Create and return a new `<root>/<runs_dir>/<timestamp>-<name>[-n]`, safe as a folder name on Windows."""
    safe = "".join(char if char.isalnum() or char in "-_." else "-" for char in config.name).strip("-.") or "run"
    base = Path(root) / config.runs_dir / f"{datetime.now():%Y%m%d-%H%M%S}-{safe[:_MAX_NAME_CHARS]}"
    base.parent.mkdir(parents=True, exist_ok=True)
    run_dir, suffix = base, 1
    while True:
        try:
            run_dir.mkdir()  # atomic claim, so two starts in the same second never share a folder
            return run_dir
        except FileExistsError:
            suffix += 1
            run_dir = base.with_name(f"{base.name}-{suffix}")


def _setup_logging(run_dir: Path) -> logging.Handler:
    run_dir.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(run_dir / LOG_FILE, encoding="utf-8")
    handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    root = logging.getLogger()
    root.addHandler(handler)
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in root.handlers):
        console = logging.StreamHandler()
        console.setFormatter(logging.Formatter(_LOG_FORMAT))
        root.addHandler(console)
    root.setLevel(logging.INFO)
    for name, level in _QUIET_LOGGERS.items():
        logging.getLogger(name).setLevel(level)
    return handler


def _terminate_as_interrupt(signum, frame) -> None:
    raise KeyboardInterrupt


def _init_config(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if path.exists() and not args.force:
        print(f"{path} exists; use --force to overwrite.", file=sys.stderr)
        return EXIT_FAILED
    raw: dict = {"name": args.name}
    if args.synthetic:
        raw["synthetic"] = {"enabled": True}
        raw["data_files"] = args.data or []
    else:
        raw["data_files"] = args.data or ["data/*.csv.gz", "data/*.csv"]
    if args.keywords:
        raw["keyword_lists"] = {"files": args.keywords}
    if args.folds:
        raw["cross_validation"] = {"folds": args.folds}
    try:
        config = RunConfig.from_dict(raw)
    except ValueError as error:
        print(f"Invalid options: {error}", file=sys.stderr)
        return EXIT_FAILED
    save_config(config, path)
    print(f"Wrote {path}")
    return 0


def _run(args: argparse.Namespace) -> int:
    from m2vtrain.pipeline import run_pipeline  # heavy imports (torch) only when training

    try:
        config = load_config(Path(args.config))
    except (OSError, ValueError) as error:
        print(f"Invalid config: {error}", file=sys.stderr)
        if args.run_dir:  # a UI waiting on this run dir must see the failure
            write_status(Path(args.run_dir), Status(state=RunState.FAILED, stages=[], error=f"Invalid config: {error}"))
        return EXIT_FAILED
    run_dir = Path(args.run_dir) if args.run_dir else new_run_dir(config)
    handler = _setup_logging(run_dir)
    previous = signal.getsignal(signal.SIGTERM)
    if sys.platform != "win32":
        # POSIX: a stop from the UI ends the run like Ctrl+C, so the status says "cancelled". On Windows the UI's
        # stop terminates the process outright and the UI records the cancellation itself.
        signal.signal(signal.SIGTERM, _terminate_as_interrupt)
    try:
        model_dir = run_pipeline(config, run_dir)
    except KeyboardInterrupt:
        return EXIT_CANCELLED
    except Exception:  # already logged with traceback and recorded in status.json
        return EXIT_FAILED
    finally:
        if sys.platform != "win32":
            signal.signal(signal.SIGTERM, previous)
        logging.getLogger().removeHandler(handler)
        handler.close()
    print(f"Model saved to {model_dir}" if model_dir else f"Cross-validation results in {run_dir / 'eval.json'}")
    return 0


def _upload(args: argparse.Namespace) -> int:
    from m2vtrain.export import upload_model

    try:
        url = upload_model(Path(args.model_dir), args.repo_id, private=not args.public)
    except Exception as error:  # missing model, login, Hub errors, network (httpx errors are no OSError)
        print(f"Upload failed: {error}", file=sys.stderr)
        return EXIT_FAILED
    print(f"Uploaded to {url}")
    return 0


def _extract_keywords(args: argparse.Namespace) -> int:
    from m2vtrain.data import DataOptions, load_exports, prepare
    from m2vtrain.sources import keyword_document_frequencies, write_keyword_list

    output = Path(args.output)
    if output.exists() and not args.force:
        print(f"{output} exists; use --force to overwrite.", file=sys.stderr)
        return EXIT_FAILED
    if bool(args.exports) == bool(args.synthetic):
        print("Give export files or --synthetic (not both).", file=sys.stderr)
        return EXIT_FAILED
    try:
        if args.synthetic:
            from m2vtrain.sources import SyntheticOptions, load_synthetic

            df = load_synthetic(SyntheticOptions(enabled=True, dataset=args.dataset, splits=tuple(args.splits)))
        else:
            options = DataOptions(languages=tuple(args.languages))
            df = prepare(load_exports([Path(path) for path in args.exports]), options)
    except (OSError, ValueError) as error:
        print(f"Could not read the {'dataset' if args.synthetic else 'exports'}: {error}", file=sys.stderr)
        return EXIT_FAILED
    written = write_keyword_list(output, keyword_document_frequencies(df["keywords"]), args.min_docs, args.with_counts)
    print(f"Wrote {written} keywords to {output}")
    return 0


def _write_card(args: argparse.Namespace) -> int:
    """Rewrite README.md, training_config.json and eval_results.json of a finished run's model."""
    import json

    from m2vtrain.export import write_model_card

    run_dir = Path(args.run_dir)
    try:
        config = load_config(run_dir / "config.json")
        if args.show_data_facts:
            import dataclasses

            config = dataclasses.replace(config, card=dataclasses.replace(config.card, show_data_facts=True))
        results = json.loads((run_dir / "eval.json").read_text(encoding="utf-8"))
        if args.model_dir:
            model_dir = Path(args.model_dir)
        else:
            stored = json.loads((run_dir / "status.json").read_text(encoding="utf-8")).get("model_dir") or ""
            model_dir = Path(stored) if stored else Path(config.models_dir) / run_dir.name
    except (OSError, ValueError) as error:
        print(f"Could not read the run: {error}", file=sys.stderr)
        return EXIT_FAILED
    if not (model_dir / "model.safetensors").is_file():
        print(f"No model.safetensors in {model_dir}", file=sys.stderr)
        return EXIT_FAILED
    if args.author or args.year:
        import dataclasses

        card_options = dataclasses.replace(
            config.card, author=args.author or config.card.author, year=args.year or config.card.year
        )
        config = dataclasses.replace(config, card=card_options)
    renames = dict(item.split("=", 1) for item in (args.rename or []) if "=" in item)
    if config.name in renames:
        import dataclasses

        config = dataclasses.replace(config, name=renames[config.name])
    benchmark = None
    if args.benchmark:
        from m2vtrain.benchmark import BenchmarkResults

        try:
            benchmark = BenchmarkResults.from_json(json.loads(Path(args.benchmark).read_text(encoding="utf-8")))
        except (OSError, ValueError) as error:
            print(f"Could not read the benchmark results: {error}", file=sys.stderr)
            return EXIT_FAILED
    series = None
    if args.series:
        from m2vtrain.export import series_results

        try:
            siblings = [
                (
                    renames.get(load_config(Path(other) / "config.json").name, load_config(Path(other) / "config.json").name),
                    json.loads((Path(other) / "eval.json").read_text(encoding="utf-8")),
                )
                for other in args.series
            ]
            series = series_results(results, siblings)
        except (OSError, ValueError) as error:
            print(f"Could not read the series runs: {error}", file=sys.stderr)
            return EXIT_FAILED
    path = write_model_card(model_dir, config, results, results.get("facts", {}), series, benchmark=benchmark)
    print(f"Wrote {path}")
    return 0


def _console_logging() -> None:
    logging.basicConfig(level=logging.INFO, format=_LOG_FORMAT)
    for name, level in _QUIET_LOGGERS.items():
        logging.getLogger(name).setLevel(level)


def _load_configs(paths: Sequence[str]) -> list[RunConfig] | None:
    configs = []
    for path in paths:
        try:
            configs.append(load_config(Path(path)))
        except (OSError, ValueError) as error:
            print(f"Invalid config {path}: {error}", file=sys.stderr)
            return None
    return configs


def _prepare(args: argparse.Namespace) -> int:
    import json

    from m2vtrain.plan import Throughput, combined_teacher_work, estimate, prepare_run, report_markdown
    from m2vtrain.targets import text_digests

    configs = _load_configs(args.configs)
    if configs is None:
        return EXIT_FAILED
    _console_logging()
    speed = Throughput(
        teacher_tokens_per_second=args.teacher_tokens_per_second,
        tokenlearn_examples_per_second=args.tokenlearn_rate,
        pairs_per_second=args.pairs_rate,
        tokenlearn_epochs=args.tokenlearn_epochs,
        pairs_epochs=args.pairs_epochs,
    )
    reports, digests = [], []
    for config in configs:
        report, inputs = prepare_run(config, tokenize=not args.no_tokenize, vocabulary=not args.no_vocabulary,
                                     token_sample=args.token_sample)
        gpus = args.gpus or max(len(config.teacher.devices), 1)
        report["estimate_hours"] = estimate(report, config, speed, gpus)
        reports.append(report)
        texts = list(dict.fromkeys(inputs.pool.teacher_texts)) if inputs.pool is not None else []
        digests.append(text_digests(texts))
        del inputs
    combined = combined_teacher_work(configs, digests)
    output = Path(args.output) if args.output else Path("runs") / f"prepare-{datetime.now():%Y%m%d-%H%M%S}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {"runs": reports, "combined_teacher_work": combined, "assumed_throughput": dataclasses_asdict(speed)}
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(report_markdown(reports))
    for name, work in combined.items():
        print(f"Teacher setup {name}: {work['distinct_texts']:,} distinct texts for {', '.join(work['runs'])}, "
              f"{work['to_encode']:,} not cached yet")
    print(f"Report: {output}")
    return 0


def dataclasses_asdict(value) -> dict:
    import dataclasses

    return dataclasses.asdict(value)


def _embed(args: argparse.Namespace) -> int:
    from m2vtrain.plan import embed_runs

    configs = _load_configs(args.configs)
    if configs is None:
        return EXIT_FAILED
    run_dir = Path(configs[0].runs_dir) / f"{datetime.now():%Y%m%d-%H%M%S}-embed"
    handler = _setup_logging(run_dir)
    try:
        summary = embed_runs(configs)
    except KeyboardInterrupt:
        return EXIT_CANCELLED
    except Exception:
        logging.getLogger(__name__).exception("Embedding failed")
        return EXIT_FAILED
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()
    for name, item in summary.items():
        print(f"{name}: {item['texts']:,} texts for {', '.join(item['runs'])} in {item['seconds']:.0f} s")
    return 0


def _export_embeddings(args: argparse.Namespace) -> int:
    from m2vtrain.archive import export_embeddings

    configs = _load_configs(args.configs)
    if configs is None:
        return EXIT_FAILED
    _console_logging()
    try:
        manifest = export_embeddings(configs, Path(args.output), shard_rows=args.shard_rows)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return EXIT_FAILED
    print(f"{manifest['rows']:,} texts with {manifest['dim']}-dim {manifest['dtype']} embeddings in {args.output} "
          f"({manifest['missing_from_store']:,} not in the store)")
    return 0


def _reevaluate(args: argparse.Namespace) -> int:
    import json

    from m2vtrain.export import write_model_card
    from m2vtrain.pipeline import model_dir_for, reevaluate

    run_dir = Path(args.run_dir)
    _console_logging()
    try:
        config = load_config(run_dir / "config.json")
        model_dir = Path(args.model_dir) if args.model_dir else None
        if model_dir is None:
            stored = json.loads((run_dir / "status.json").read_text(encoding="utf-8")).get("model_dir") or ""
            model_dir = Path(stored) if stored else model_dir_for(config, run_dir)
        results = reevaluate(
            run_dir, args.baselines, model_dir=model_dir, redo=args.redo,
            baselines_from=Path(args.baselines_from) if args.baselines_from else None, only=args.only,
        )
    except (OSError, ValueError) as error:
        print(f"Could not re-evaluate the run: {error}", file=sys.stderr)
        return EXIT_FAILED
    path = write_model_card(model_dir, load_config(run_dir / "config.json"), results, results.get("facts", {}))
    print(f"Wrote {run_dir / 'eval.json'} and {path}")
    return 0


def _parse_models(items):
    from m2vtrain.benchmark import BenchmarkModel, model_size_mb

    models = []
    for item in items:
        label, _, name = item.partition("=")
        if not name:
            label, name = Path(item).name or item, item
        models.append(BenchmarkModel(label=label, name=name, size_mb=model_size_mb(name)))
    return models


def _speed(args: argparse.Namespace) -> int:
    from m2vtrain.speed import SpeedOptions, german_texts, run_speed

    options = SpeedOptions(
        threads=tuple(args.threads), batch_size=args.batch_size, max_seconds=args.max_seconds,
        short_texts=args.short_texts, passages=args.passages, queries=args.queries,
    )
    try:
        texts = german_texts(Path(args.texts) if args.texts else None)
        results = run_speed(_parse_models(args.model), Path(args.output), texts, options)
    except (ImportError, ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return EXIT_FAILED
    measured = results.info["speed"]["models"]
    many = str(options.threads[-1])
    for label, values in measured.items():
        row = values["threads"].get(many)
        if row:
            print(f"{label}: {row['short']['texts_per_s']:,.0f} short texts/s, {row['passages']['texts_per_s']:,.0f} passages/s, "
                  f"{row['query']['median_ms']:.2f} ms/query ({many} threads)")
    print(f"Wrote {Path(args.output) / 'results.json'}")
    return 0


def _pair_coverage(args: argparse.Namespace) -> int:
    import json

    from m2vtrain.coverage import coverage_markdown, pair_coverage

    _console_logging()
    models = {}
    for item in args.model or []:
        label, _, name = item.partition("=")
        models[label if name else Path(item).name or item] = name or item
    try:
        result = pair_coverage(load_config(Path(args.config)), models, args.documents, args.max_per_bucket, args.device)
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return EXIT_FAILED
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    serializable = json.loads(json.dumps(result, default=list))
    output.write_text(json.dumps(serializable, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(coverage_markdown(result))
    print(f"Wrote {output}")
    return 0


def _benchmark(args: argparse.Namespace) -> int:
    from m2vtrain.benchmark import run_benchmark

    _console_logging()
    models = _parse_models(args.model)
    try:
        results = run_benchmark(models, Path(args.output), args.tasks or None, extra=not args.no_extra, batch_size=args.batch_size)
    except ImportError as error:
        print(f"Missing optional dependency ({error}); install with: pip install -e .[bench]", file=sys.stderr)
        return EXIT_FAILED
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return EXIT_FAILED
    print(f"Wrote {Path(args.output) / 'results.json'} ({len(results.scores)} models, {len(results.tasks)} tasks)")
    return 0


def _memory(args: argparse.Namespace) -> int:
    from m2vtrain.sparse import memory_table

    print(memory_table(args.dims, args.tokens, args.gpu_gb, args.overhead_gb))
    return 0


def _compare(args: argparse.Namespace) -> int:
    from m2vtrain.report import comparison_table

    run_dirs = [Path(path) for path in args.runs] or sorted(path for path in Path("runs").glob("*") if path.is_dir())
    print(comparison_table(run_dirs, args.mode, not args.no_baselines))
    return 0


def _status(args: argparse.Namespace) -> int:
    from m2vtrain.runs import describe_state, list_runs

    runs = list_runs(Path(args.runs_dir))[: args.limit]
    if not runs:
        print(f"No runs in {args.runs_dir}/")
        return 0
    for run in runs:
        status = run.status
        line = f"{run.run_id}  {describe_state(status)}"
        if status is not None and status.stages:
            line += f"  [{status.stage_index}/{len(status.stages)}] {status.stage}"
            if status.progress is not None and status.state.value == "running":
                line += f" {status.progress:.0%}"
            if status.message:
                line += f"  {status.message}"
            if status.error:
                line += f"\n    {status.error.strip().splitlines()[-1]}"
        print(line)
    return 0


def _stop(args: argparse.Namespace) -> int:
    from m2vtrain.runs import list_runs, stop_run
    from m2vtrain.status import RunState, is_stale

    if args.runs:
        run_dirs = [Path(path) for path in args.runs]
    else:
        run_dirs = [
            run.path
            for run in list_runs(Path(args.runs_dir))
            if run.status is not None and run.status.state is RunState.RUNNING and not is_stale(run.status)
        ]
    if not run_dirs:
        print("No running runs.")
    failed = 0
    for run_dir in run_dirs:
        stopped = stop_run(run_dir)
        failed += not stopped
        print(f"{run_dir.name}: {'stopped' if stopped else 'not running or could not be stopped'}")
    return 1 if failed else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="m2vtrain", description="Train German education Model2Vec models.")
    commands = parser.add_subparsers(dest="command", required=True)

    init = commands.add_parser("init-config", help="write a config file with default options")
    init.add_argument("path")
    init.add_argument("--name", default="m2v-de-bildung")
    init.add_argument("--data", nargs="+", help="data files or glob patterns (default: data/*.csv.gz data/*.csv)")
    init.add_argument("--synthetic", action="store_true", help="use the synthetic dataset (then --data is optional)")
    init.add_argument("--keywords", nargs="+", help="keyword list files (one term per line)")
    init.add_argument("--folds", type=int, default=0, help="k-fold cross-validation with this many folds (default: off)")
    init.add_argument("--force", action="store_true", help="overwrite an existing file")
    init.set_defaults(handler=_init_config)

    run = commands.add_parser("run", help="run training, evaluation and export for a config file")
    run.add_argument("config")
    run.add_argument("--run-dir", help="default: <runs_dir>/<timestamp>-<name>")
    run.set_defaults(handler=_run)

    extract = commands.add_parser(
        "extract-keywords",
        help="write the keywords of local metadata exports as a plain term list (no titles, descriptions or ids)",
    )
    extract.add_argument("exports", nargs="*", help="export files (';'-separated CSV, also .csv.gz)")
    extract.add_argument("output", help="keyword list to write, e.g. data/keywords.txt")
    extract.add_argument("--synthetic", action="store_true", help="read the keywords of the synthetic dataset instead")
    extract.add_argument("--splits", nargs="+", default=["train"], help="synthetic dataset splits (default: train)")
    extract.add_argument("--dataset", default=SYNTHETIC_DATASET, help="synthetic dataset: Hub id or local folder")
    extract.add_argument("--min-docs", type=int, default=3, help="keep keywords used by at least this many documents")
    extract.add_argument("--languages", nargs="+", default=["de"], help="document languages to read (default: de)")
    extract.add_argument("--with-counts", action="store_true", help="also write the document count per keyword")
    extract.add_argument("--force", action="store_true", help="overwrite an existing file")
    extract.set_defaults(handler=_extract_keywords)

    prepare = commands.add_parser(
        "prepare",
        help="load and count the data of runs (no GPU, no training): texts, pairs, tokens, model size, time estimate",
    )
    prepare.add_argument("configs", nargs="+")
    prepare.add_argument("--output", help="JSON report (default: runs/prepare-<timestamp>.json)")
    prepare.add_argument("--no-tokenize", action="store_true", help="skip counting teacher tokens (no tokenizer download)")
    prepare.add_argument("--no-vocabulary", action="store_true", help="skip building the vocabulary (faster)")
    prepare.add_argument("--token-sample", type=int, default=100_000, help="texts sampled for the token count")
    prepare.add_argument("--gpus", type=int, default=0, help="GPUs for the teacher (default: teacher.devices)")
    prepare.add_argument("--teacher-tokens-per-second", type=float, default=35_000.0, help="per GPU (estimate for arctic-embed-l)")
    prepare.add_argument("--tokenlearn-rate", type=float, default=4_350.0, help="examples per second at 256 dims (measured)")
    prepare.add_argument("--pairs-rate", type=float, default=2_220.0, help="pairs per second at 256 dims (measured)")
    prepare.add_argument("--tokenlearn-epochs", type=float, default=18.0, help="expected epochs (early stopping)")
    prepare.add_argument("--pairs-epochs", type=float, default=15.0, help="expected epochs (early stopping)")
    prepare.set_defaults(handler=_prepare)

    embed = commands.add_parser(
        "embed", help="compute the teacher embeddings of one or more runs in one pass (fills the cache, then train)"
    )
    embed.add_argument("configs", nargs="+")
    embed.set_defaults(handler=_embed)

    export = commands.add_parser(
        "export-embeddings", help="write the cached teacher embeddings of runs as parquet (text, kind, document id, vector)"
    )
    export.add_argument("configs", nargs="+")
    export.add_argument("--output", required=True, help="folder for the parquet shards and manifest.json")
    export.add_argument("--shard-rows", type=int, default=500_000)
    export.set_defaults(handler=_export_embeddings)

    reeval = commands.add_parser(
        "reevaluate", help="evaluate a finished run again, e.g. with other comparison models, and rewrite its card"
    )
    reeval.add_argument("run_dir")
    reeval.add_argument("--baselines", nargs="*", default=None, help="replaces the run's baseline_models (none: keep)")
    reeval.add_argument("--model-dir", default=None)
    reeval.add_argument("--redo", action="store_true", help="also evaluate the model and kept baselines again")
    reeval.add_argument("--baselines-from", help="another run's eval.json (same test split): take comparison results from it")
    reeval.add_argument("--only", nargs="+", help="evaluate only these encoders: model, tfidf, teacher or baseline ids")
    reeval.set_defaults(handler=_reevaluate)

    bench = commands.add_parser(
        "benchmark", help="German MTEB benchmarks (MTEB(deu, v1) + WebFAQ, MIRACL-HN, GermanGovService) for several models"
    )
    bench.add_argument("--model", action="append", required=True, help="LABEL=NAME (Hub id or local folder); repeat")
    bench.add_argument("--output", required=True, help="folder for results.json and the mteb cache (resumable)")
    bench.add_argument("--tasks", nargs="*", help="only these tasks")
    bench.add_argument("--no-extra", action="store_true", help="only MTEB(deu, v1)")
    bench.add_argument("--batch-size", type=int, default=64)
    bench.set_defaults(handler=_benchmark)

    coverage = commands.add_parser(
        "pair-coverage", help="which keywords the pair sample holds, and how models find keywords inside and outside it"
    )
    coverage.add_argument("config", help="the run's config.json (or the profile it was started from)")
    coverage.add_argument("--model", action="append", help="LABEL=NAME (Hub id or local folder); repeat")
    coverage.add_argument("--output", required=True, help="JSON file for the result")
    coverage.add_argument("--documents", type=int, default=20000, help="training documents to search in")
    coverage.add_argument("--max-per-bucket", type=int, default=2000, help="keyword queries per group")
    coverage.add_argument("--device", default=None, help="device for transformer models (e.g. cuda)")
    coverage.set_defaults(handler=_pair_coverage)

    speed = commands.add_parser("speed", help="CPU speed of several models (texts/s, query latency) for the cards")
    speed.add_argument("--model", action="append", required=True, help="LABEL=NAME (Hub id or local folder); repeat")
    speed.add_argument("--output", required=True, help="folder of results.json (same as for `benchmark`)")
    speed.add_argument("--texts", help="text file, one text per line (default: sentences of the German STS benchmark)")
    speed.add_argument("--threads", nargs="+", type=int, default=[1, 8], help="thread counts (default: 1 8)")
    speed.add_argument("--batch-size", type=int, default=64)
    speed.add_argument("--max-seconds", type=float, default=60.0, help="time limit per measurement")
    speed.add_argument("--short-texts", type=int, default=2000)
    speed.add_argument("--passages", type=int, default=500)
    speed.add_argument("--queries", type=int, default=200)
    speed.set_defaults(handler=_speed)

    memory = commands.add_parser(
        "memory", help="estimate GPU memory of training per vocabulary size (dense vs. sparse_embeddings)"
    )
    memory.add_argument("--dims", nargs="+", type=int, default=[256, 512, 1024])
    memory.add_argument(
        "--tokens", nargs="+", type=int, default=[800_000, 1_000_000, 1_500_000, 2_000_000, 3_000_000],
        help="vocabulary sizes: teacher tokenizer + added entries (default: 0.8 to 3 million)",
    )
    memory.add_argument("--gpu-gb", type=float, default=16.0, help="GPU memory to fit into (default: 16)")
    memory.add_argument("--overhead-gb", type=float, default=2.2, help="fixed overhead (default: 2.2, measured)")
    memory.set_defaults(handler=_memory)

    compare = commands.add_parser("compare", help="print a Markdown table comparing finished runs")
    compare.add_argument("runs", nargs="*", help="run folders (default: all folders in runs/)")
    compare.add_argument("--mode", choices=["raw", "lemma"], default="raw", help="evaluation input mode")
    compare.add_argument("--no-baselines", action="store_true", help="only the trained models")
    compare.set_defaults(handler=_compare)

    card = commands.add_parser("write-card", help="rewrite the model card of a finished run with the current code")
    card.add_argument("run_dir", help="run folder with config.json and eval.json")
    card.add_argument("--model-dir", help="default: the model folder recorded in the run's status.json")
    card.add_argument("--series", nargs="+", help="run folders of the other models of the same series (same test split)")
    card.add_argument("--benchmark", help="results.json of `m2vtrain benchmark` (labels = published model names)")
    card.add_argument("--rename", nargs="+", help="OLD=NEW: publish runs under other names (this one and the series)")
    card.add_argument("--author", help="creator named under the title and in the citation")
    card.add_argument("--year", type=int, help="year shown with the author")
    card.add_argument(
        "--show-data-facts", action="store_true", help="show document, text and pair counts (only for public data)"
    )
    card.set_defaults(handler=_write_card)

    status = commands.add_parser("status", help="show state and current stage of the latest runs")
    status.add_argument("--runs-dir", default="runs")
    status.add_argument("--limit", type=int, default=10, help="number of runs, newest first (default: 10)")
    status.set_defaults(handler=_status)

    stop = commands.add_parser("stop", help="stop runs (default: all running runs)")
    stop.add_argument("runs", nargs="*", help="run folders (default: every running run in --runs-dir)")
    stop.add_argument("--runs-dir", default="runs")
    stop.set_defaults(handler=_stop)

    upload = commands.add_parser("upload", help="upload a finished model folder to the Hugging Face Hub")
    upload.add_argument("model_dir")
    upload.add_argument("repo_id", help="e.g. JanSchachtschabel/m2v-de-bildung")
    upload.add_argument("--public", action="store_true", help="create the repository public (default: private)")
    upload.set_defaults(handler=_upload)
    return parser


def _tolerant_console() -> None:
    """Escape characters the console code page cannot encode instead of crashing.

    Windows consoles often use cp1252, which cannot represent byte-level BPE
    markers such as 'Ġ' (U+0120) that appear in run messages.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(errors="backslashreplace")
            except (ValueError, OSError):
                pass


def main(argv: Sequence[str] | None = None) -> int:
    _tolerant_console()
    args = build_parser().parse_args(argv)
    return args.handler(args)

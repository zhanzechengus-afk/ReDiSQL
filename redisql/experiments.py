from dataclasses import replace
from pathlib import Path
from statistics import mean, stdev

from .inference import ExecutionEvaluator
from .metrics import execution_predictions, score_structure
from .runtime import Runtime
from .storage import read_jsonl, write_json
from .training import train_model


def training_runs(config):
    for seed in config.training.seeds:
        output = Path(config.output_dir) / f"seed-{seed}"
        yield replace(config, training=replace(config.training, seed=seed), output_dir=str(output))


def train_replicates(config):
    runs = list(training_runs(config))
    for run in runs:
        checkpoint = Path(run.output_dir) / "last.pt"
        if checkpoint.exists():
            raise ValueError(f"existing run at {checkpoint}, use a new output directory or resume individually")
    runtime = Runtime(config.training.device)
    try:
        summaries = [train_model(run) for run in runs]
        result = {"runs": summaries, "selection_split": "internal_validation"}
        if runtime.master:
            write_json(Path(config.output_dir) / "training_runs.json", result)
        return result
    finally:
        runtime.close()


def _metric_names(dataset, requested):
    structural = {"spider": "em", "wikisql": "lf"}.get(dataset)
    metrics = set(requested)
    if "all" in metrics:
        if len(metrics) != 1 or structural is None:
            raise ValueError("use all alone with Spider or WikiSQL")
        return {"ex", structural}
    if not metrics or metrics.difference({"ex", structural}):
        raise ValueError(f"invalid metric selection for {dataset}")
    return metrics


def _score(config, records, predictions, execution, structural, spider_evaluator):
    scores = {}
    if execution is not None:
        scores.update(execution.evaluate(list(execution_predictions(records, predictions))))
    if structural:
        comparison = score_structure(records, predictions, config, spider_evaluator)
        if not scores:
            return comparison
        key = "exact_match" if "exact_match" in comparison else "logical_form_accuracy"
        scores[key] = comparison[key]
        scores["structure_protocol"] = comparison["protocol"]
        scores["structure_correct"] = comparison["correct"]
        for result, detail in zip(scores["outcomes"], comparison["outcomes"], strict=True):
            result["structure_correct"] = detail["correct"]
    return scores


def evaluate_predictions(config, records, source, output, requested, spider_evaluator=None):
    if not records or (set(requested) != {"ex"} and any(row["dataset"] != config.data.dataset for row in records)):
        raise ValueError("provide nonempty references for the configured benchmark")
    metrics = _metric_names(config.data.dataset, requested)
    if spider_evaluator and "em" not in metrics:
        raise ValueError("--spider-evaluator requires --metrics em or all")
    multiple = "{seed}" in str(source)
    paths = {s: Path(str(source).replace("{seed}", str(s))) for s in (config.training.seeds if multiple else (None,))}
    identities = [path.stat() for path in paths.values()]
    if len({(item.st_dev, item.st_ino) for item in identities}) != len(paths):
        raise ValueError("each seed requires a distinct prediction file")
    if Path(output).resolve() in {path.resolve() for path in paths.values()}:
        raise ValueError("output must differ from prediction files")
    execution = ExecutionEvaluator(records, config) if "ex" in metrics else None
    structure = bool(metrics - {"ex"})
    runs = []
    for seed, path in paths.items():
        result = _score(config, records, read_jsonl(path), execution, structure, spider_evaluator)
        if not multiple:
            write_json(output, result)
            return {k: v for k, v in result.items() if k != "outcomes"}
        runs.append({"seed": seed, **result})
    summaries = {}
    for name in ("execution_accuracy", "exact_match", "logical_form_accuracy"):
        if name in runs[0]:
            values = [run[name] for run in runs]
            summaries[name] = {"mean": mean(values), "sample_sd": stdev(values)}
    summary = {"dataset": config.data.dataset, "count": len(records), "seeds": list(paths), "metrics": summaries}
    write_json(output, {**summary, "runs": runs})
    return summary

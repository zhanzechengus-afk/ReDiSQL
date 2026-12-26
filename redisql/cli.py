from pathlib import Path
import argparse
import json
import torch
import yaml
from .analysis import audit_summary, paired_summary, paired_t_holm
from .config import Config
from .corpus import check_references, collect_corpus, dataset_identity
from .experiments import evaluate_predictions, train_replicates
from .inference import load_student, predict_records, profile_model
from .model import ReDiSQLModel
from .runtime import load_checkpoint, resolve_device, seed_everything
from .splits import load_training_splits
from .storage import read_jsonl, write_json, write_jsonl
from .teacher import FrozenTeacher, tokenizer_identity
from .training import load_tokenizer, prepare_records, read_dataset, train_model


def build_parser():
    parser = argparse.ArgumentParser(prog="redisql")
    parser.add_argument("--version", action="version", version="ReDiSQL 0.1.0")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("parameters", "preflight", "prepare", "warmup", "collect", "fit", "train", "predict", "evaluate", "profile", "audit", "paired"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path)
        command.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
        if name in {"train", "warmup", "fit"}:
            command.add_argument("--checkpoint", "--resume", type=Path, required=name == "fit")
            command.add_argument("--corpus", type=Path)
        if name == "train":
            command.add_argument("--all-seeds", action="store_true", help="Run training.seeds on the same split, saving each run under seed-N.")
        if name == "preflight":
            command.add_argument("--output", type=Path, help="Optional reusable split manifest including reference corrections.")
        if name == "collect":
            command.add_argument("--checkpoint", type=Path, required=True)
            command.add_argument("--output", type=Path)
        if name == "prepare":
            command.add_argument("--split", choices=("train", "validation", "dev", "both"), default="both", help="Training pool only. dev is an alias for internal validation.")
            command.add_argument("--output", type=Path)
        if name in {"predict", "profile"}:
            command.add_argument("--checkpoint", type=Path, required=True, help="Path to the checkpoint. Use {seed} in both checkpoint and output paths to process all training seeds.")
            command.add_argument("--input", type=Path, help="Defaults to the official development set for final evaluation.")
            command.add_argument("--output", type=Path, required=True)
            command.add_argument("--mode", choices=("student", "constrained", "execution_rerank", "one_shot"), default="student")
        if name == "evaluate":
            command.add_argument("--predictions", type=Path, required=True, help="Prediction JSONL. A {seed} in the path evaluates all training seeds and reports sample SDs.")
            command.add_argument("--metrics", "--metric", nargs="+", choices=("ex", "em", "lf", "all"), default=["ex"], help="EX, Spider EM, WikiSQL LF, or all metrics for the configured dataset.")
            command.add_argument("--spider-evaluator", type=Path, help="Spider evaluation.py or its directory for EM. Install .[spider] and run python -m nltk.downloader punkt_tab.")
            command.add_argument("--input", type=Path)
            command.add_argument("--output", type=Path, required=True)
        if name == "audit":
            command.add_argument("--input", type=Path, required=True)
            command.add_argument("--output", type=Path, required=True)
        if name == "paired":
            command.add_argument("--method", choices=("bootstrap", "t-holm-counts", "t-holm-ex", "t-holm-summary"),
                                 default="bootstrap", help="Bootstrap or two-sided paired t tests for three seeds with individual 95%% CIs and Holm adjustment across four comparisons.")
            command.description = (
                "JSONL input. Bootstrap uses dataset, seed, first, second. For both datasets, "
                "t-holm-counts uses dataset, seed, count (total examples), redisql, soft_kd, kid "
                "(correct counts). t-holm-ex omits count and takes unrounded EX percentages. "
                "t-holm-summary uses dataset, baseline (soft_kd or kid), gain_pp (ReDiSQL minus baseline), "
                "paired_sd_pp (sample SD of the three differences). Set assumed=true on sensitivity inputs. "
                "Rounded summaries give approximate results."
            )
            command.add_argument("--input", type=Path, required=True)
            command.add_argument("--output", type=Path, required=True)
    return parser


def configured(arguments):
    value = Config.load(arguments.config).to_dict() if arguments.config else Config().to_dict()
    for item in arguments.set:
        if "=" not in item:
            raise ValueError("overrides must use KEY=VALUE")
        name, raw = item.split("=", 1)
        keys = name.split(".")
        cursor = value
        for key in keys[:-1]:
            if key not in cursor or not isinstance(cursor[key], dict):
                raise ValueError(f"unknown configuration key: {name}")
            cursor = cursor[key]
        if keys[-1] not in cursor:
            raise ValueError(f"unknown configuration key: {name}")
        cursor[keys[-1]] = yaml.safe_load(raw)
    return Config.from_dict(value)


def _predict(config, records, device, checkpoint, output, mode, command):
    model = load_student(checkpoint, device)
    config.model = model.config
    tokenizer = load_tokenizer(config, checkpoint.parent / "tokenizer")
    teacher = FrozenTeacher(config.teacher, tokenizer) if mode == "one_shot" else None
    if command == "profile":
        result = profile_model(model, tokenizer, records, config, mode, teacher)
        write_json(output, result)
        return result
    predictions = predict_records(model, tokenizer, records, config, mode, teacher)
    write_jsonl(output, predictions)
    return {"predictions": len(predictions), "output": str(output)}


def run(arguments):
    config = configured(arguments)
    command = arguments.command
    if command == "parameters":
        with torch.device("meta"):
            model = ReDiSQLModel(config.model, auxiliary=True)
        return model.parameter_counts()
    if command == "preflight":
        fit, validation, manifest = load_training_splits(config)
        check_references(fit, config, validation)
        if arguments.output:
            inputs = (config.data.train_path, config.data.validation_path, config.data.official_dev_path, config.data.tables_path)
            if arguments.output.resolve() in {Path(p).expanduser().resolve() for p in inputs if p}:
                raise ValueError("use a separate output path for the manifest")
            write_json(arguments.output, manifest)
        return {"dataset": config.data.dataset, "fit": len(fit), "validation": len(validation),
                "corrections": [row["id"] for row in manifest["reference_corrections"]]}
    if command == "train" and arguments.all_seeds:
        if arguments.checkpoint or arguments.corpus:
            raise ValueError("--all-seeds requires fresh training with a separate corpus per seed")
        return train_replicates(config)
    if command in {"warmup", "train", "fit"}:
        return train_model(config, phase=command, checkpoint=arguments.checkpoint, corpus_path=arguments.corpus)
    if command == "prepare":
        output = arguments.output or Path(config.output_dir) / "prepared"
        fit, validation, manifest = load_training_splits(config)
        requested = "validation" if arguments.split == "dev" else arguments.split
        splits = ("train", "validation") if requested == "both" else (requested,)
        datasets = {"train": fit, "validation": validation}
        tokenizer = load_tokenizer(config)
        sizes = {}
        for split in splits:
            raw = datasets[split]
            encoded = prepare_records(config, raw, tokenizer)
            write_jsonl(output / (split + ".jsonl"), encoded)
            sizes[split] = len(encoded)
        config.save(output / "config.json")
        write_json(output / "split_manifest.json", manifest)
        tokenizer.save_pretrained(output / "tokenizer")
        return {"output_dir": str(output), "examples": sizes}
    if command == "collect":
        seed_everything(config.training.seed, config.training.deterministic)
        device = resolve_device(config.training.device)
        raw, validation, split = load_training_splits(config)
        payload = load_checkpoint(arguments.checkpoint)
        tokenizer = load_tokenizer(config, Path(arguments.checkpoint).parent / "tokenizer")
        if payload.get("epoch") != config.training.warmup_epochs:
            raise ValueError("collection requires the frozen warm-up checkpoint")
        if payload.get("validation_identity") != dataset_identity(validation):
            raise ValueError("collection checkpoint internal validation split differs")
        saved = payload["config"]["model"]
        if saved != config.to_dict()["model"]:
            raise ValueError("checkpoint architecture differs from configuration")
        model = ReDiSQLModel(config.model, auxiliary=payload.get("auxiliary", True)).to(device)
        model.load_state_dict(payload["model"], strict=True)
        records = prepare_records(config, raw, tokenizer)
        if payload.get("dataset_identity") != dataset_identity(records) or payload.get("tokenizer_identity") != tokenizer_identity(tokenizer):
            raise ValueError("collection checkpoint data or tokenizer differs")
        teacher = FrozenTeacher(config.teacher, tokenizer)
        output = arguments.output or Path(config.output_dir) / "corpus"
        _, manifest = collect_corpus(model, tokenizer, teacher, records, config, output)
        write_json(output / "split_manifest.json", split)
        return manifest["statistics"]
    if command in {"predict", "profile"}:
        device = resolve_device(config.training.device)
        if device.type == "cpu":
            torch.set_num_threads(config.evaluation.cpu_threads)
        source = arguments.input or config.data.official_dev_path
        records = read_dataset(config, source, require_query=False, need_database=arguments.mode in {"one_shot", "execution_rerank"})
        paths = (str(arguments.checkpoint), str(arguments.output))
        expand = ["{seed}" in path for path in paths]
        if any(expand) and not all(expand):
            raise ValueError("include {seed} in both checkpoint and output paths")
        seeds = config.training.seeds if all(expand) else (None,)
        runs = []
        for seed in seeds:
            checkpoint, output = [Path(path.replace("{seed}", str(seed))) for path in paths]
            if output.resolve() in {checkpoint.resolve(), Path(source).resolve()}:
                raise ValueError("prediction output must differ from checkpoint and input")
            summary = _predict(config, records, device, checkpoint, output, arguments.mode, command)
            if seed is None:
                return summary
            runs.append({"seed": seed, **summary})
        return {"runs": runs}
    if command == "evaluate":
        source = arguments.input or config.data.official_dev_path
        if arguments.output.resolve() == Path(source).resolve():
            raise ValueError("evaluation output must differ from input")
        records = read_dataset(config, source, need_database=set(arguments.metrics) != {"lf"})
        return evaluate_predictions(config, records, arguments.predictions, arguments.output,
                                    arguments.metrics, arguments.spider_evaluator)
    if command == "audit":
        result = audit_summary(read_jsonl(arguments.input))
        write_json(arguments.output, result)
        return result
    if command == "paired":
        if arguments.input.resolve() == arguments.output.resolve():
            raise ValueError("paired output must differ from input")
        rows = read_jsonl(arguments.input)
        if arguments.method != "bootstrap":
            result = paired_t_holm(rows, arguments.method.removeprefix("t-holm-"))
            write_json(arguments.output, result)
            return result
        keys = [(row["dataset"], row["seed"]) for row in rows]
        if len(keys) != len(set(keys)):
            raise ValueError("paired scores need unique dataset/seed pairs")
        groups = {}
        for row in rows:
            groups.setdefault(row["dataset"], []).append(row)
        result = {dataset: paired_summary([row["first"] for row in values], [row["second"] for row in values], seed=config.training.seed) for dataset, values in groups.items()}
        write_json(arguments.output, result)
        return result
    raise ValueError("unknown command")


def main(argv=None):
    parser = build_parser()
    arguments = parser.parse_args(argv)
    try:
        result = run(arguments)
    except (ValueError, KeyError, FileNotFoundError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


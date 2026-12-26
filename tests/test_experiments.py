import json
from pathlib import Path

import pytest
import torch

from redisql import cli, training
from redisql.config import Config, TrainingConfig
from redisql.data import load_records
from redisql.experiments import training_runs
from redisql.storage import read_jsonl, write_json, write_jsonl
from test_corpus import database, tokenizer
from test_training import raw_records, training_config


def invoke(config, command, *args):
    return cli.run(cli.build_parser().parse_args([command, "--config", str(config), *map(str, args)]))


def test_training_configs_match_seed_protocol_and_separate_outputs():
    for path in (Path(__file__).resolve().parents[1] / "configs").rglob("*.yaml"):
        config = Config.load(path)
        runs = list(training_runs(config))
        assert config.training.seed == 4
        assert [run.training.seed for run in runs] == [4, 28, 58]
        assert len({run.output_dir for run in runs}) == 3
        assert all(run.data.split_seed == 42 for run in runs)


@pytest.mark.parametrize("seeds", [[1], [2, 2], [1, True], [4, -1], [0, 2**32], 17])
def test_seed_schedule_requires_independent_valid_seeds(seeds):
    with pytest.raises(ValueError):
        TrainingConfig(seeds=seeds)


def test_end_to_end_replicates_select_on_the_same_split(database, tokenizer, tmp_path, monkeypatch):
    config = training_config(tokenizer, tmp_path / "models")
    config.training.method = "sft"
    config.evaluation.cpu_threads = 1
    config.data.train_path = str(tmp_path / "fit.json")
    config.data.official_dev_path = str(tmp_path / "official.json")
    record = raw_records(database, tokenizer)[0]
    write_json(config.data.train_path, [{**record, "id": str(i)} for i in range(5)])
    file = tmp_path / "config.json"
    config.save(file)
    monkeypatch.setattr(training, "load_tokenizer", lambda *_: tokenizer)
    monkeypatch.setattr(cli, "load_tokenizer", lambda *_: tokenizer)
    prior_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        overview = invoke(file, "preflight", "--output", tmp_path / "split.json")
        assert overview["fit"] == 4 and overview["validation"] == 1
        results = invoke(file, "train", "--all-seeds")
        assert [run["seed"] for run in results["runs"]] == [4, 28, 58]
        for run in results["runs"]:
            path = Path(run["output_dir"])
            assert (path / "student.pt").is_file()
            assert (path / "split_manifest.json").read_bytes() == (tmp_path / "split.json").read_bytes()
        assert not Path(config.data.official_dev_path).exists()
        with pytest.raises(ValueError, match="existing run"):
            invoke(file, "train", "--all-seeds")
        write_json(config.data.official_dev_path, [{**record, "id": "final"}])
        directory = tmp_path / "models" / "seed-{seed}"
        output = directory / "predictions.jsonl"
        results = invoke(file, "predict", "--checkpoint", directory / "student.pt", "--output", output, "--mode", "constrained")
        for entry in results["runs"]:
            row, = read_jsonl(entry["output"])
            assert row["id"] == "final"
            assert not row["execution_used"] and not row["teacher_called"]
        summary = invoke(file, "evaluate", "--predictions", output, "--output", tmp_path / "report.json")
        assert summary["seeds"] == [4, 28, 58]
        assert "sample_sd" in summary["metrics"]["execution_accuracy"]
    finally:
        torch.set_num_threads(prior_threads)


@pytest.fixture
def wiki_config(tmp_path):
    config = Config()
    config.data.dataset = "wikisql"
    config.data.db_root = str(tmp_path / "cache")
    config.data.tables_path = str(tmp_path / "dev.tables.jsonl")
    config.data.official_dev_path = str(tmp_path / "dev.jsonl")
    write_jsonl(config.data.tables_path, [
        {"id": "1-2", "header": ["Town", "Wins"], "types": ["text", "real"], "rows": [["Paris", 1234]]}
    ])
    query = {"sel": 0, "agg": 0, "conds": [[1, 0, "1,234"]]}
    write_jsonl(config.data.official_dev_path, [{"question": "Which town?", "table_id": "1-2", "sql": query}])
    config.save(tmp_path / "run.json")
    return tmp_path / "run.json", query


def test_wiki_native_lf_and_ex_preserve_original_value(wiki_config, tmp_path):
    file, query = wiki_config
    source, target = tmp_path / "answers.jsonl", tmp_path / "result.json"
    write_jsonl(source, [{"dataset": "wikisql", "id": "wikisql:0", "query": query}])
    args = ("--predictions", source, "--output", target)
    lf = invoke(file, "evaluate", *args, "--metrics", "lf")
    assert lf["logical_form_accuracy"] == 100
    assert not (tmp_path / "cache").exists()
    both = invoke(file, "evaluate", *args, "--metrics", "all")
    assert both["logical_form_accuracy"] == both["execution_accuracy"] == 100
    assert json.loads(target.read_text())["outcomes"][0]["structure_correct"]
    with pytest.raises(ValueError, match="invalid metric"):
        invoke(file, "evaluate", *args, "--metrics", "em")


def test_wiki_inference_without_label_rows_or_db(wiki_config, tmp_path):
    file, _ = wiki_config
    config = Config.load(file)
    source = tmp_path / "questions.jsonl"
    write_jsonl(source, [{"question": "Which town?", "table_id": "1-2"}])
    records = load_records(source, tables_path=config.data.tables_path, dataset="wikisql", require_query=False, need_database=False)
    assert records[0]["query"] == records[0]["db_path"] == ""
    assert "sql" not in records[0]
    assert records[0]["schema"]["tables"][0]["columns"][0]["display_name"] == "Town"


def test_multiple_metrics_use_sample_sd_and_never_reuse_results(tmp_path, wiki_config):
    file, query = wiki_config
    template = tmp_path / "{seed}.jsonl"
    args = ("--predictions", template, "--output", tmp_path / "result.json", "--metrics", "all")
    for seed in [4, 28, 58]:
        row = {"dataset": "wikisql", "id": "wikisql:0", "sql": query if seed != 28 else "bad sql"}
        write_jsonl(tmp_path / f"{seed}.jsonl", [row])
    result = invoke(file, "evaluate", *args)
    for key in ("execution_accuracy", "logical_form_accuracy"):
        assert result["metrics"][key]["mean"] == pytest.approx(200 / 3)
        assert result["metrics"][key]["sample_sd"] == pytest.approx(100 / 3**0.5)
    (tmp_path / "58.jsonl").unlink()
    (tmp_path / "58.jsonl").hardlink_to(tmp_path / "4.jsonl")
    with pytest.raises(ValueError, match="distinct prediction"):
        invoke(file, "evaluate", *args)

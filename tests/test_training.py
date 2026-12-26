import copy
import json

import pytest
import torch

from redisql.config import Config, EvaluationConfig, ModelConfig
from redisql.inference import load_student, predict_records
from redisql.runtime import load_checkpoint
from redisql.training import train_model
from redisql import training
from test_corpus import database, records_for, tokenizer


class UniformTeacher:
    def __init__(self, vocabulary_size, interrupt_after=None):
        self.vocabulary_size = vocabulary_size
        self.interrupt_after = interrupt_after
        self.calls = 0

    @property
    def identity(self):
        return {"model": "training-fixture", "weights": "uniform-fixed"}

    def logits(self, input_ids, attention_mask, labels):
        self.calls += 1
        if self.interrupt_after is not None and self.calls > self.interrupt_after:
            raise InterruptedError("epoch-boundary fixture interruption")
        return torch.zeros(
            labels.shape[0], labels.shape[1], self.vocabulary_size,
            device=input_ids.device,
        )

    def repair(self, question, schema, draft, feedback):
        return "SELECT name FROM employee"


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def training_config(tokenizer, output, epochs=2):
    config = Config(
        model=ModelConfig(
            vocab_size=len(tokenizer), d_model=8, n_heads=2,
            encoder_layers=1, decoder_layers=1, dim_feedforward=16,
            max_input_length=128, max_output_length=12, dropout=0.2,
        ),
        evaluation=EvaluationConfig(batch_size=2, timeout=1, warmup_iterations=0),
        output_dir=str(output),
    )
    config.training.epochs = epochs
    config.training.warmup_epochs = 1
    config.training.selection_start_epoch = 2
    config.training.batch_size = 1
    config.training.effective_batch_size = 2
    config.training.learning_rate = 1e-3
    config.training.dtype = "float32"
    config.training.device = "cpu"
    config.training.deterministic = True
    return config


def raw_records(database, tokenizer):
    values = records_for(database, tokenizer, count=3)
    fields = ("id", "dataset", "question", "query", "db_path", "schema")
    return [{name: value[name] for name in fields} for value in values]


def run(config, tokenizer, records, phase="train", checkpoint=None, teacher=None):
    return train_model(
        config, phase=phase, checkpoint=checkpoint,
        tokenizer=tokenizer, teacher=teacher or UniformTeacher(len(tokenizer)),
        train_records=records, dev_records=[{**records[0], "id": "internal_validation", "question": "List employee names."}],
    )


def assert_checkpoint_training_equal(left, right):
    assert left["epoch"] == right["epoch"]
    assert left["global_step"] == right["global_step"]
    assert left["best_score"] == right["best_score"]
    assert left["bad_epochs"] == right["bad_epochs"]
    assert left["scheduler"] == right["scheduler"]
    assert left["optimizer"]["groups"] == right["optimizer"]["groups"]
    assert left["model"].keys() == right["model"].keys()
    for name in left["model"]:
        assert torch.equal(left["model"][name], right["model"][name]), name
    for name, state in left["optimizer"]["state"].items():
        for key, value in state.items():
            other = right["optimizer"]["state"][name][key]
            assert torch.equal(value, other) if torch.is_tensor(value) else value == other
    assert torch.equal(left["rng"][0]["torch"], right["rng"][0]["torch"])


def test_tiny_real_sqlite_pipeline_and_warmup_fit_resume_parity(database, tokenizer, tmp_path):
    records = raw_records(database, tokenizer)
    complete = training_config(tokenizer, tmp_path / "complete")
    result = run(complete, tokenizer, records)
    assert result["global_step"] == 4
    output = tmp_path / "complete"
    assert all((output / name).is_file() for name in ("warmup.pt", "last.pt", "best.pt", "student.pt"))
    manifest = json.loads((output / "corpus/corpus_manifest.json").read_text())
    assert manifest["statistics"]["accepted_pairs"] == 3
    history = [json.loads(line) for line in (output / "history.jsonl").read_text().splitlines()]
    assert history[1]["examples"] == 3
    assert all(history[1][name] > 0 for name in ("repair", "schema", "ast"))
    deployed = load_student(output / "student.pt")
    assert deployed.parameter_counts()["auxiliary"] == 0
    predictions = predict_records(deployed, tokenizer, records[:1], complete)
    assert len(predictions) == 1
    assert predictions[0]["execution_used"] is False
    staged = copy.deepcopy(complete)
    staged.output_dir = str(tmp_path / "staged")
    warmup = run(staged, tokenizer, records, phase="warmup")
    assert warmup["global_step"] == 2
    resumed = run(staged, tokenizer, records, phase="fit", checkpoint=tmp_path / "staged/warmup.pt")
    assert resumed["global_step"] == 4
    assert_checkpoint_training_equal(
        load_checkpoint(output / "last.pt"),
        load_checkpoint(tmp_path / "staged/last.pt"),
    )


def test_epoch_boundary_interruption_restores_optimizer_and_dropout_rng(database, tokenizer, tmp_path):
    records = raw_records(database, tokenizer)
    complete = training_config(tokenizer, tmp_path / "complete", epochs=3)
    run(complete, tokenizer, records)
    interrupted = copy.deepcopy(complete)
    interrupted.output_dir = str(tmp_path / "interrupted")
    with pytest.raises(InterruptedError, match="epoch-boundary"):
        run(interrupted, tokenizer, records, teacher=UniformTeacher(len(tokenizer), interrupt_after=6))
    checkpoint = tmp_path / "interrupted/last.pt"
    assert load_checkpoint(checkpoint)["epoch"] == 2
    result = run(interrupted, tokenizer, records, checkpoint=checkpoint)
    assert result["global_step"] == 6
    assert_checkpoint_training_equal(
        load_checkpoint(tmp_path / "complete/last.pt"),
        load_checkpoint(checkpoint),
    )


def test_committed_last_checkpoint_has_its_selected_best_artifacts(database, tokenizer, tmp_path, monkeypatch):
    records = raw_records(database, tokenizer)
    config = training_config(tokenizer, tmp_path / "interrupted")
    original = training.atomic_checkpoint

    def interrupt(path, payload):
        original(path, payload)
        if path.name == "last.pt" and payload["epoch"] == 2:
            raise InterruptedError("committed last checkpoint")

    monkeypatch.setattr(training, "atomic_checkpoint", interrupt)
    with pytest.raises(InterruptedError, match="committed last"):
        run(config, tokenizer, records)
    output = tmp_path / "interrupted"
    saved = load_checkpoint(output / "last.pt")
    best = load_checkpoint(output / "best.pt")
    deployed = load_student(output / "student.pt")
    assert best["epoch"] == saved["epoch"] == 2
    for name, value in deployed.state_dict().items():
        assert torch.equal(value, saved["model"][name])


def test_default_pipeline_separates_fit_validation_and_final_evaluation(database, tokenizer, tmp_path, monkeypatch):
    from redisql import cli
    from redisql.splits import load_training_splits
    from redisql.storage import write_json, read_jsonl

    output = tmp_path / "pipeline"
    config = training_config(tokenizer, output, epochs=7)
    config.data.train_path = str(tmp_path / "pool.json")
    config.data.official_dev_path = str(tmp_path / "official.json")
    config.training.patience = 3
    config.evaluation.cpu_threads = 1
    source = raw_records(database, tokenizer)[0]
    pool = [{**source, "id": str(i), "question": f"List names {i}"} for i in range(10)]
    write_json(config.data.train_path, pool)
    config_path = tmp_path / "source.json"
    config.save(config_path)
    fit, validation, partition = load_training_splits(config)
    assert len(fit) == 8 and len(validation) == 2
    seen = []

    def predict(student, tokens, records, settings):
        seen.append([row["id"] for row in records])
        return [{"dataset": row["dataset"], "id": row["id"], "sql": row["query"]} for row in records]

    monkeypatch.setattr(training, "predict_records", predict)
    monkeypatch.setattr(cli, "load_tokenizer", lambda *args: tokenizer)
    monkeypatch.setattr(cli, "FrozenTeacher", lambda *args: UniformTeacher(len(tokenizer)))

    def invoke(name, *args):
        return cli.run(cli.build_parser().parse_args([name, "--config", str(config_path), *map(str, args)]))

    prepared = invoke("prepare")
    assert prepared["examples"] == {"train": 8, "validation": 2}
    fit_ids = [row["id"] for row in fit]
    validation_ids = [row["id"] for row in validation]
    assert [row["id"] for row in read_jsonl(output / "prepared/train.jsonl")] == fit_ids
    assert [row["id"] for row in read_jsonl(output / "prepared/validation.jsonl")] == validation_ids
    train_model(config, phase="warmup", tokenizer=tokenizer, teacher=UniformTeacher(len(tokenizer)))
    checkpoint = output / "warmup.pt"
    corpus = output / "collected"
    stats = invoke("collect", "--checkpoint", checkpoint, "--output", corpus)
    assert stats["records"] == 8
    assert json.loads((corpus / "split_manifest.json").read_text()) == partition
    result = train_model(config, phase="fit", checkpoint=checkpoint, corpus_path=corpus,
                         tokenizer=tokenizer, teacher=UniformTeacher(len(tokenizer)))
    assert json.loads((output / "split_manifest.json").read_text()) == partition
    assert seen == [validation_ids] * 4
    assert result["last_epoch"] == 5
    assert load_checkpoint(output / "best.pt")["epoch"] == 2
    assert all(r["examples"] == 8 for r in read_jsonl(output / "history.jsonl"))
    assert not (tmp_path / "official.json").exists()
    write_json(config.data.official_dev_path, [{**source, "id": "final"}])
    predictions = output / "predictions.jsonl"
    invoke("predict", "--checkpoint", output / "student.pt", "--output", predictions)
    assert [row["id"] for row in read_jsonl(predictions)] == ["final"]
    metrics = invoke("evaluate", "--predictions", predictions, "--output", output / "metrics.json")
    assert metrics["count"] == 1


def test_resume_rejects_changed_validation_records(database, tokenizer, tmp_path):
    records = raw_records(database, tokenizer)
    config = training_config(tokenizer, tmp_path / "resume")
    run(config, tokenizer, records, phase="warmup")
    changed = [{**records[0], "id": "internal_validation", "question": "List ages"}]
    with pytest.raises(ValueError, match="internal validation"):
        train_model(config, phase="fit", checkpoint=tmp_path / "resume/warmup.pt",
                    tokenizer=tokenizer, teacher=UniformTeacher(len(tokenizer)),
                    train_records=records, dev_records=changed)


def test_preflight_lists_invalid_references_before_loading_models(database, tokenizer, tmp_path, monkeypatch):
    config = training_config(tokenizer, tmp_path / "run")
    records = raw_records(database, tokenizer)
    records[0]["query"] = "SELECT x FROM unknown_table"
    records[2]["query"] = "SELECT nope FROM employee"
    monkeypatch.setattr(training, "load_tokenizer", lambda *_: pytest.fail("unexpected model load"))
    with pytest.raises(ValueError, match="2 invalid reference SQL records") as error:
        train_model(config, train_records=records[:2], dev_records=records[2:])
    assert "fit 0" in str(error.value)
    assert "internal validation 2" in str(error.value)
    assert not (tmp_path / "run").exists()

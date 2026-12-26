import json

import pytest

from redisql.config import Config
from redisql.splits import load_training_splits


@pytest.fixture
def pool(tmp_path):
    source = tmp_path / "train.json"
    source.write_text(json.dumps([
        {"question": f"Q{i}", "schema": {"tables": []}, "db_path": "sample.db", "query": "SELECT 1"}
        for i in range(10)
    ]))
    config = Config()
    config.data.train_path = str(source)
    config.data.official_dev_path = str(tmp_path / "dev.json")
    config.data.db_root = str(tmp_path)
    return config


def test_split_is_independent_of_training_seed_and_never_requires_official_dev(pool, tmp_path):
    fit, validation, manifest = load_training_splits(pool)
    assert len(fit) == 8 and len(validation) == 2
    assert {r["id"] for r in fit + validation} == {f"spider:train:{i}" for i in range(10)}
    assert manifest["shared_internal_databases_or_tables"] == 1
    pool.training.seed += 1
    assert load_training_splits(pool) == (fit, validation, manifest)
    pool.data.split_seed += 1
    assert load_training_splits(pool)[2]["fit_rows"] != manifest["fit_rows"]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    pool.data.split_manifest = str(path)
    assert load_training_splits(pool) == (fit, validation, manifest)


@pytest.mark.parametrize("change", [
    {"dataset": "wikisql"}, {"train_sha256": "wrong"}, {"fit_rows": list(range(7))},
    {"validation_rows": [-1, 0]}, {"validation_rows": [True, 1]}, {"validation_rows": [1, 1]},
    {"fit_rows": list(range(8)), "validation_rows": [7, 8]},
])
def test_invalid_row_manifests_are_rejected(pool, tmp_path, change):
    manifest = load_training_splits(pool)[2]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({**manifest, **change}))
    pool.data.split_manifest = str(path)
    with pytest.raises(ValueError):
        load_training_splits(pool)


def test_explicit_subsets_are_not_split_twice_and_must_be_disjoint(pool, tmp_path):
    fit, validation, _ = load_training_splits(pool)
    source, held_out = tmp_path / "fit.json", tmp_path / "validation.json"
    source.write_text(json.dumps(fit))
    held_out.write_text(json.dumps(validation))
    pool.data.train_path, pool.data.validation_path = str(source), str(held_out)
    assert load_training_splits(pool)[:2] == (fit, validation)
    held_out.write_text(json.dumps([fit[0], validation[0]]))
    with pytest.raises(ValueError, match="disjoint"):
        load_training_splits(pool)
    held_out.write_text(json.dumps(validation[:1]))
    with pytest.raises(ValueError, match="80/20"):
        load_training_splits(pool)


@pytest.mark.parametrize("field", ["train_path", "validation_path", "split_manifest"])
def test_official_dev_cannot_be_assigned_to_training_inputs(pool, tmp_path, field):
    official = tmp_path / "dev.json"
    official.write_text("never parse me")
    link = tmp_path / "alias.json"
    link.hardlink_to(official)
    setattr(pool.data, field, str(link))
    with pytest.raises(ValueError, match="official dev"):
        load_training_splits(pool)


def test_wikisql_reads_only_the_training_catalog(pool, tmp_path):
    pool.data.dataset = "wikisql"
    pool.data.tables_path = str(tmp_path)
    rows = [{"table_id": "T", "question": f"Q{i}", "sql": {"sel": 0}} for i in range(5)]
    source = tmp_path / "train.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    pool.data.train_path = str(source)
    (tmp_path / "train.tables.jsonl").write_text(json.dumps({"id": "T", "header": ["x"], "rows": [["y"]]}))
    (tmp_path / "dev.tables.jsonl").write_text("never parse me")
    fit, validation, manifest = load_training_splits(pool)
    assert (len(fit), len(validation)) == (4, 1)
    assert manifest["dataset"] == "wikisql"

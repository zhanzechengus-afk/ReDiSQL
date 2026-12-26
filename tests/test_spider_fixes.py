import json
import sqlite3
from pathlib import Path

import pytest

from redisql.config import Config
from redisql.corpus import check_references
from redisql.data import load_records
from redisql.splits import load_training_splits


@pytest.fixture
def spider(tmp_path):
    db = tmp_path / "mini.sqlite"
    with sqlite3.connect(db) as conn:
        conn.executescript("""
            CREATE TABLE Third_Party_Companies(company_id INT, company_name TEXT);
            CREATE TABLE Maintenance_Contracts(maintenance_contract_company_id INT, contract_end_date INT);
            CREATE TABLE Documents(document_name TEXT, document_type_code TEXT, document_structure_code TEXT);
            INSERT INTO Third_Party_Companies VALUES (1, 'First'), (2, 'Latest');
            INSERT INTO Maintenance_Contracts VALUES (1, 2015), (2, 2020);
            INSERT INTO Documents VALUES ('Record', 'a', 'b');
        """)
        tables = [
            {"name": name, "columns": [{"name": col[1], "type": col[2]} for col in conn.execute(f"PRAGMA table_info({name})")]}
            for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        ]
    common = {"schema": {"tables": tables}, "db_path": str(db)}
    docs = {
        **common, "db_id": "document_management",
        "query": (
            "SELECT document_name FROM documents GROUP BY document_type_code ORDER BY count(*) DESC LIMIT 3 "
            "INTERSECT SELECT document_name FROM documents GROUP BY document_structure_code ORDER BY count(*) DESC LIMIT 3"
        ),
    }
    records = [
        {
            **common, "db_id": "assets_maintenance",
            "question": "What is the description of the type of the company who concluded its contracts most recently?",
            "query": (
                "SELECT T1.company_name FROM Third_Party_Companies AS T1 JOIN Maintenance_Contracts AS T2 "
                "ON T1.company_id  =  T2.maintenance_contract_company_id JOIN Ref_Company_Types AS T3 ON "
                "T1.company_type_code  =  T3.company_type_code ORDER BY T2.contract_end_date DESC LIMIT 1"
            ),
            "query_toks": ["SELECT", "T1.company_name"],
        },
        {**docs, "question": "Find the list of documents that are both in the most three popular type and have the most three popular structure."},
        {**docs, "question": "What are the names of documents that have both one of the three most common types and one of three most common structures?"},
        {**common, "db_id": "document_management", "question": "A", "query": "SELECT 1"},
        {**common, "db_id": "document_management", "question": "B", "query": "SELECT 2"},
    ]
    config = Config()
    config.data.train_path = str(tmp_path / "train.json")
    config.data.official_dev_path = str(tmp_path / "dev.json")
    for path in (config.data.train_path, config.data.official_dev_path):
        Path(path).write_text(json.dumps(records))
    return config, records


def test_training_only_sqlite_corrections_keep_ids_and_replay(spider, tmp_path):
    config, records = spider
    fit, validation, manifest = load_training_splits(config)
    assert (len(fit), len(validation)) == (4, 1)
    changes = manifest["reference_corrections"]
    assert {row["id"] for row in changes} == {f"spider:train:{i}" for i in (0, 1, 2)}
    assert {row["split"] for row in changes} == {"fit", "validation"}
    check_references(fit, config, validation)
    indexed = {row["id"]: row for row in fit + validation}
    with sqlite3.connect(records[0]["db_path"]) as conn:
        for change in changes:
            row = indexed[change["id"]]
            source = records[int(change["id"].split(":")[-1])]
            assert row["source_annotation"]["query"] == change["original_query"] == source["query"]
            assert "query_toks" not in row
            assert change["query"] == row["query"]
            expected = "Latest" if change["db_id"] == "assets_maintenance" else "Record"
            assert conn.execute(row["query"]).fetchall() == [(expected,)]
    assert json.loads(Path(config.data.train_path).read_text()) == records
    assert [row["query"] for row in load_records(config.data.official_dev_path)] == [row["query"] for row in records]
    config.data.split_manifest = str(tmp_path / "manifest.json")
    Path(config.data.split_manifest).write_text(json.dumps(manifest))
    assert load_training_splits(config) == (fit, validation, manifest)
    changes[0]["query"] = "SELECT 42"
    Path(config.data.split_manifest).write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="reference corrections"):
        load_training_splits(config)


@pytest.mark.parametrize("key,value", [
    ("question", "A different question?"), ("db_id", "another_db"), ("query", "SELECT x FROM Missing"),
])
def test_unrecognized_reference_remains_a_preflight_error(spider, key, value):
    config, records = spider
    records[0][key] = value
    Path(config.data.train_path).write_text(json.dumps(records))
    fit, validation, manifest = load_training_splits(config)
    assert len(manifest["reference_corrections"]) == 2
    with pytest.raises(ValueError, match=r"1 invalid reference SQL records: .*spider:train:0"):
        check_references(fit, config, validation)

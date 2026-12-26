import json
import sys

import pytest

from redisql.config import Config
from redisql.data import load_records
from redisql.metrics import score_structure


@pytest.fixture
def wiki(tmp_path):
    table = {"header": ["Town", "Wins", "Week"], "types": ["text", "real", "real"], "rows": []}
    examples = [
        {"question": "Average wins?", "sql": {"sel": 1, "agg": 5, "conds": [[0, 0, "Xi'an"], [2, 1, -3]]}},
        {"question": "Which town?", "sql": {"sel": 0, "agg": 0, "conds": [[1, 2, "24,637"]]}},
    ]
    path = tmp_path / "dev.json"
    path.write_text(json.dumps([dict(row, table_id="1-2", table=table) for row in examples]))
    return load_records(path, db_root=tmp_path, dataset="wikisql")


def _prediction(record, sql):
    return {"dataset": record["dataset"], "id": record["id"], "sql": sql}


def test_wikisql_matches_native_unordered_conditions_and_escaped_literals(wiki):
    sql = """SELECT AVG("x"."col1") FROM "table_1_2" x WHERE (x.col2 > -3 AND x.col0 = 'XI''AN')"""
    values = [_prediction(wiki[1], wiki[1]["sql"]), _prediction(wiki[0], sql)]
    result = score_structure(wiki, values, Config())
    assert result["logical_form_accuracy"] == 100
    assert [row["id"] for row in result["outcomes"]] == [row["id"] for row in wiki]
    assert result["correct"] == result["count"] == 2


def test_wikisql_compares_original_condition_spelling_before_execution_conversion(wiki):
    predictions = [_prediction(row, row["query"]) for row in wiki]
    assert "24637.0" in predictions[1]["sql"]
    assert score_structure(wiki, predictions, Config())["logical_form_accuracy"] == 50
    predictions[1]["sql"] = "SELECT col0 FROM table_1_2 WHERE col1 < '24,637'"
    assert score_structure(wiki, predictions, Config())["logical_form_accuracy"] == 100


@pytest.mark.parametrize("candidate", [
    "",
    "DROP TABLE table_1_2",
    "SELECT col0 FROM table_1_2 WHERE col1 < '24,637'; SELECT 1",
    "SELECT col0 FROM table_1_2 WHERE col1 > '24,637'",
    "SELECT col0 FROM table_1_2 WHERE col1 < '24,637' ORDER BY col0",
    "SELECT col0 FROM table_1_2 WHERE col1 < '24,637' LIMIT 1",
    "SELECT col0 FROM table_1_2 WHERE col1 < '24,637' OR col2 = 0",
    "SELECT col0 FROM table_1_2 JOIN t WHERE col1 < '24,637'",
    "SELECT DISTINCT col0 FROM table_1_2 WHERE col1 < '24,637'",
    "SELECT col0 FROM table_2_3 WHERE col1 < '24,637'",
    "SELECT bad.col0 FROM table_1_2 WHERE col1 < '24,637'",
    "SELECT col0 FROM table_1_2 WHERE col1 < col2",
    "SELECT MAX(col0) FROM table_1_2 WHERE col1 < '24,637'",
    "SELECT col2 FROM table_1_2 WHERE col1 < '24,637'",
    {"sel": 0, "agg": 0, "conds": [[1, 2, None]]},
    {"sel": 0, "agg": 0},
    None,
])
def test_wikisql_incorrect_or_invalid_predictions_stay_in_denominator(wiki, candidate):
    predictions = [_prediction(wiki[0], wiki[0]["query"]), _prediction(wiki[1], candidate)]
    result = score_structure(wiki, predictions, Config())
    assert result["correct"] == 1 and result["count"] == 2


def test_wikisql_native_condition_set_is_case_insensitive_and_unordered(wiki):
    answer = {"sel": 1, "agg": 5, "conds": [[2, 1, "-3"], [0, 0, "XI'AN"], [0, 0, "XI'AN"]]}
    row = {"dataset": "wikisql", "id": wiki[0]["id"], "query": answer}
    assert score_structure(wiki[:1], [row], Config())["correct"] == 1
    row["error"] = "failed"
    assert score_structure(wiki[:1], [row], Config())["correct"] == 0


@pytest.mark.parametrize("ids", [[], [0], [0, 0], [0, 1, 1]])
def test_structural_metrics_require_exact_coverage(wiki, ids):
    predictions = [_prediction(wiki[index], "") for index in ids]
    with pytest.raises(ValueError, match="unique"):
        score_structure(wiki, predictions, Config())


def test_spider_requires_official_evaluator(wiki):
    records = [dict(wiki[0], dataset="spider")]
    with pytest.raises(ValueError, match="spider-evaluator"):
        score_structure(records, [_prediction(records[0], "SELECT 1")], Config())


def test_spider_uses_official_schema_foreign_key_and_exact_match_hooks(tmp_path, monkeypatch):
    path = tmp_path / "evaluation.py"
    (tmp_path / "process_sql.py").write_text("Schema = get_schema = str\n")
    path.write_text("""
from process_sql import Schema, get_schema

def build_foreign_key_map_from_json(path):
    return {"bank": {"account_fk": "id"}}

def get_sql(schema, sql):
    if "FROM bank" not in sql:
        raise AssertionError()
    return {"from": {"table_units": ["bank"]}, "parts": sql.split()[:2]}

def build_valid_col_units(units, schema):
    return units

def rebuild_sql_val(parsed):
    return parsed["parts"]

def rebuild_sql_col(valid, parts, keys):
    return valid, keys.get(parts[1], parts[1])

class Evaluator:
    def eval_exact_match(self, pred, gold):
        return pred == gold
""")
    db = tmp_path / "bank.sqlite"
    db.touch()
    record = {"dataset": "spider", "db_path": str(db), "query": "SELECT id FROM bank"}
    records = [dict(record, id=str(i)) for i in range(3)]
    predictions = [_prediction(row, sql) for row, sql in zip(records, [
        "SELECT account_fk FROM bank", "SELECT name FROM bank", "invalid",
    ])]
    sentinel = object()
    monkeypatch.setitem(sys.modules, "process_sql", sentinel)
    old_path = list(sys.path)
    result = score_structure(records, predictions[::-1], Config(), path)
    assert result["exact_match"] == pytest.approx(100 / 3)
    assert result["correct"] == 1
    assert sys.path == old_path and sys.modules["process_sql"] is sentinel
    records[0]["query"] = "malformed"
    with pytest.raises(ValueError, match="reference parse"):
        score_structure(records, predictions, Config(), path)

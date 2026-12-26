import importlib.util
import sys
from pathlib import Path
from threading import RLock

from sqlglot import exp
from sqlglot.errors import SqlglotError

from .data import _wikisql_query
from .sql import parse_query


_IMPORT_LOCK = RLock()
_AGGREGATES = {exp.Max: 1, exp.Min: 2, exp.Count: 3, exp.Sum: 4, exp.Avg: 5}
_OPERATORS = {exp.EQ: 0, exp.GT: 1, exp.LT: 2}


def _spider_api(path):
    path = Path(path).expanduser()
    if path.is_dir() or path.name == "exec_eval.py":
        path = (path if path.is_dir() else path.parent) / "evaluation.py"
    path = path.resolve(strict=True)
    spec = importlib.util.spec_from_file_location("redisql_spider_em", path)
    if not spec or not spec.loader:
        raise ValueError("expected Spider evaluation.py")
    module = importlib.util.module_from_spec(spec)
    with _IMPORT_LOCK:
        names = ("process_sql", "parse", "exec_eval")
        previous = {key: sys.modules.pop(key) for key in names if key in sys.modules}
        sys.path.insert(0, str(path.parent))
        try:
            spec.loader.exec_module(module)
        except ImportError as exc:
            raise ValueError(f"missing Spider evaluator dependency: {exc}") from exc
        finally:
            sys.path.remove(str(path.parent))
            for key in names:
                sys.modules.pop(key, None)
            sys.modules.update(previous)
    required = ("Evaluator", "Schema", "get_schema", "get_sql", "build_foreign_key_map_from_json",
                "build_valid_col_units", "rebuild_sql_val", "rebuild_sql_col")
    if not all(callable(getattr(module, key, None)) for key in required):
        raise ValueError("expected Spider evaluation.py with the official exact-match API")
    return module


class _SpiderExactMatch:
    protocol = "spider_official_exact_match"
    metric = "exact_match"

    def __init__(self, config, evaluator):
        path = evaluator or config.evaluation.official_evaluator
        if not path or not config.data.tables_path:
            raise ValueError("Spider EM requires --spider-evaluator evaluation.py and data.tables_path")
        self.api = _spider_api(path)
        self.foreign_keys = self.api.build_foreign_key_map_from_json(str(Path(config.data.tables_path).expanduser()))
        self.evaluator = self.api.Evaluator()
        self.schemas = {}

    def _normalize(self, sql, schema, keys):
        parsed = self.api.get_sql(schema, sql)
        valid = self.api.build_valid_col_units(parsed["from"]["table_units"], schema)
        return self.api.rebuild_sql_col(valid, self.api.rebuild_sql_val(parsed), keys)

    def __call__(self, record, prediction):
        path = str(Path(record["db_path"]).resolve(strict=True))
        db = record.get("db_id", Path(path).stem)
        if db not in self.foreign_keys:
            raise ValueError(f"database {db} is absent from Spider tables.json")
        if path not in self.schemas:
            self.schemas[path] = self.api.Schema(self.api.get_schema(path))
        schema, keys = self.schemas[path], self.foreign_keys[db]
        try:
            gold = self._normalize(record["query"], schema, keys)
        except (IndexError, KeyError, ValueError, AssertionError, TypeError, RecursionError) as exc:
            raise ValueError(f"Spider reference parse failed for {record['id']}") from exc
        except LookupError as exc:
            raise ValueError("install the Spider tokenizer data with python -m nltk.downloader punkt_tab") from exc
        sql = prediction.get("sql")
        if not isinstance(sql, str) or not sql.strip():
            return False
        try:
            candidate = self._normalize(sql.replace("value", "1"), schema, keys)
            return bool(self.evaluator.eval_exact_match(candidate, gold))
        except (IndexError, KeyError, ValueError, AssertionError, TypeError, RecursionError, AttributeError, UnboundLocalError):
            return False


def _wiki_key(query, column_count):
    def index(value, count):
        if type(value) is not int or not 0 <= value < count:
            raise ValueError("invalid WikiSQL index")
        return value

    def condition(column, operator, literal):
        if type(literal) not in (str, int, float):
            raise ValueError("invalid WikiSQL condition value")
        return index(column, column_count), index(operator, 3), str(literal).lower()

    if not isinstance(query["conds"], (tuple, list)) or any(
        not isinstance(item, (tuple, list)) or len(item) != 3 for item in query["conds"]
    ):
        raise ValueError("invalid WikiSQL conditions")
    conditions = frozenset(condition(*item) for item in query["conds"])
    return index(query["sel"], column_count), index(query["agg"], 6), conditions


def _wiki_query(sql, table):
    tree = parse_query(sql)
    if not isinstance(tree, exp.Select) or len(tree.expressions) != 1:
        raise ValueError("WikiSQL requires a single projection")
    if any(value and key not in {"expressions", "from", "where"} for key, value in tree.args.items()):
        raise ValueError("unsupported WikiSQL clause")
    source = tree.args["from"].this
    if not isinstance(source, exp.Table) or source.name.lower() != table["name"].lower():
        raise ValueError("wrong WikiSQL table")
    if any(value and key not in {"this", "alias"} for key, value in source.args.items()) or source.alias_column_names:
        raise ValueError("invalid WikiSQL source")
    columns = {item["name"].lower(): idx for idx, item in enumerate(table["columns"])}

    def column(node):
        node = node.unnest()
        if not isinstance(node, exp.Column) or node.db or node.catalog:
            raise ValueError("expected a WikiSQL column")
        if node.table and node.table.lower() != source.alias_or_name.lower():
            raise ValueError("invalid WikiSQL qualifier")
        return columns[node.name.lower()]

    def conditions(node):
        node = node.unnest()
        if isinstance(node, exp.And):
            yield from conditions(node.left)
            yield from conditions(node.right)
            return
        operator = _OPERATORS[type(node)]
        literal = node.right.unnest()
        if isinstance(literal, exp.Neg) and literal.this.is_number:
            value = "-" + literal.this.this
        elif isinstance(literal, exp.Literal):
            value = literal.this
        else:
            raise ValueError("expected a WikiSQL literal")
        yield column(node.left), operator, value

    expr = tree.expressions[0].unalias().unnest()
    agg = _AGGREGATES.get(type(expr), 0)
    if agg:
        if expr.expressions:
            raise ValueError("unexpected aggregate arguments")
        expr = expr.this
    where = tree.args.get("where")
    return {"sel": column(expr), "agg": agg, "conds": list(conditions(where.this)) if where else []}


def execution_predictions(records, predictions):
    schemas = {(r["dataset"], str(r["id"])): r["schema"] for r in records}
    for row in predictions:
        value = row.get("sql", row.get("query"))
        if row.get("error"):
            value = ""
        if row["dataset"] == "wikisql" and isinstance(value, dict):
            table, = schemas[(row["dataset"], str(row["id"]))]["tables"]
            types = [column["type"] for column in table["columns"]]
            try:
                _wiki_key(value, len(types))
                value = _wikisql_query(value, table["name"], len(types), types)
            except (ValueError, KeyError, TypeError, IndexError):
                value = ""
        if not isinstance(value, str):
            raise ValueError("EX requires SQL strings or native WikiSQL queries")
        yield {**row, "sql": value}


class _WikiLogicalForm:
    protocol = "wikisql_unordered_logical_form"
    metric = "logical_form_accuracy"

    def __call__(self, record, prediction):
        table, = record["schema"]["tables"]
        columns = len(table["columns"])
        reference = record.get("sql")
        if not isinstance(reference, dict):
            reference = _wiki_query(record["query"], table)
        gold = _wiki_key(reference, columns)
        if prediction.get("error"):
            return False
        value = prediction.get("sql", prediction.get("query"))
        try:
            candidate = _wiki_query(value, table) if isinstance(value, str) else value
            return _wiki_key(candidate, columns) == gold
        except (SqlglotError, IndexError, KeyError, TypeError, ValueError, RecursionError, AttributeError):
            return False


def score_structure(records, predictions, config, spider_evaluator=None):
    if not records:
        raise ValueError("structural metrics require at least one example")
    dataset = records[0]["dataset"]
    if any(row["dataset"] != dataset for row in records):
        raise ValueError("score one benchmark at a time")
    keys = [(row["dataset"], str(row["id"])) for row in records]
    by_id = {(row["dataset"], str(row["id"])): row for row in predictions}
    if len(set(keys)) != len(keys) or len(by_id) != len(predictions) or set(keys) != by_id.keys():
        raise ValueError("predictions must cover each unique reference ID exactly once")
    if dataset == "spider":
        compare = _SpiderExactMatch(config, spider_evaluator)
    elif dataset == "wikisql":
        compare = _WikiLogicalForm()
    else:
        raise ValueError("structural metrics support Spider and WikiSQL")
    outcomes = [
        {"dataset": dataset, "id": key[1], "correct": compare(row, by_id[key])}
        for key, row in zip(keys, records)
    ]
    correct = sum(row["correct"] for row in outcomes)
    return {
        "protocol": compare.protocol, "count": len(outcomes), "correct": correct,
        compare.metric: 100 * correct / len(outcomes), "outcomes": outcomes,
    }

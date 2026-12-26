import json
import random
from itertools import combinations
from pathlib import Path

from .data import load_records
from .spider import correct_training_references
from .storage import file_fingerprint


def _sizes(size):
    if size < 2:
        raise ValueError("the training pool must contain at least two examples")
    validation = max(1, (size + 2) // 5)
    return size - validation, validation


def _partition(data, size, digest):
    n_fit, n_validation = _sizes(size)
    if data.split_manifest:
        manifest = json.loads(Path(data.split_manifest).expanduser().read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or manifest.get("dataset") != data.dataset:
            raise ValueError("split manifest dataset mismatch")
        if manifest.get("train_sha256") != digest:
            raise ValueError("training pool differs from the split manifest")
        fit, validation = manifest.get("fit_rows"), manifest.get("validation_rows")
        for rows, count in ((fit, n_fit), (validation, n_validation)):
            if not isinstance(rows, list) or len(rows) != count:
                raise ValueError("expected an 80/20 partition of the training pool")
            if any(type(i) is not int or not 0 <= i < size for i in rows):
                raise ValueError("split manifest requires zero-based integer row indices")
        if len(set(fit).union(validation)) != size:
            raise ValueError("split rows must cover the training pool exactly once without overlap")
        return manifest
    rows = list(range(size))
    random.Random(data.split_seed).shuffle(rows)
    return {
        "dataset": data.dataset, "train_sha256": digest, "split_seed": data.split_seed,
        "fit_rows": sorted(rows[:n_fit]), "validation_rows": sorted(rows[n_fit:]),
    }


def _question_keys(records):
    return {
        (str(row.get("db_id") or row.get("table_id") or row["db_path"]),
         " ".join(row["question"].casefold().split()))
        for row in records
    }


def load_training_splits(config):
    data = config.data
    if data.validation_path and data.split_manifest:
        raise ValueError("use either pre-split files or a row manifest")
    sources = (data.train_path, data.validation_path, data.official_dev_path, data.split_manifest)
    paths = [Path(value).expanduser().resolve() for value in sources if value]
    for a, b in combinations(paths, 2):
        if a == b or (a.exists() and b.exists() and a.samefile(b)):
            raise ValueError("training, validation, official dev and manifest paths must be distinct")
    catalog = data.tables_path
    if data.dataset == "wikisql" and catalog:
        train_tables = Path(catalog).expanduser() / "train.tables.jsonl"
        if train_tables.is_file():
            catalog = train_tables
    source = Path(data.train_path).expanduser()
    digest = file_fingerprint(source)
    args = dict(dataset=data.dataset, db_root=data.db_root, tables_path=catalog)
    if data.validation_path:
        fit = load_records(source, **args)
        validation = load_records(data.validation_path, **args)
        if (len(fit), len(validation)) != _sizes(len(fit) + len(validation)):
            raise ValueError("pre-split files must implement the 80/20 partition")
        if {r["id"] for r in fit}.intersection(r["id"] for r in validation):
            raise ValueError("pre-split files require disjoint, stable example IDs")
        manifest = {
            "dataset": data.dataset, "fit_sha256": digest,
            "validation_sha256": file_fingerprint(Path(data.validation_path).expanduser()),
        }
    else:
        pool = load_records(source, id_namespace=f"{data.dataset}:train", **args)
        manifest = _partition(data, len(pool), digest)
        fit = [pool[i] for i in manifest["fit_rows"]]
        validation = [pool[i] for i in manifest["validation_rows"]]
    corrections = correct_training_references(fit, validation) if data.dataset == "spider" else []
    if manifest.get("reference_corrections", corrections) != corrections:
        raise ValueError("reference corrections differ from the split manifest")
    train_keys, validation_keys = _question_keys(fit), _question_keys(validation)
    manifest.update(
        fit=len(fit), validation=len(validation),
        reference_corrections=corrections,
        shared_internal_question_groups=len(train_keys & validation_keys),
        shared_internal_databases_or_tables=len({k[0] for k in train_keys} & {k[0] for k in validation_keys}),
    )
    return fit, validation, manifest

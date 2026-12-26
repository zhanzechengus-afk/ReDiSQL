from collections import Counter
from fractions import Fraction
from statistics import NormalDist, mean, stdev
import math
import numpy as np


def wilson_interval(successes, total, confidence=0.95):
    if total < 1 or not 0 <= successes <= total or not 0 < confidence < 1:
        raise ValueError("invalid binomial counts or confidence")
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def audit_summary(records):
    indexed = {(str(row["dataset"]), str(row["id"])): row for row in records}
    if len(indexed) != len(records):
        raise ValueError("audit records must have unique IDs")
    groups = {}
    for row in records:
        label = row["label"]
        if label not in {"correct", "incorrect", "undecided"}:
            raise ValueError("audit labels must be correct, incorrect, or undecided")
        groups.setdefault(str(row["dataset"]), Counter())[label] += 1
    result = {}
    for dataset, counts in groups.items():
        total = sum(counts.values())
        result[dataset] = {"count": total}
        for label in ("correct", "incorrect", "undecided"):
            result[dataset][label] = {"count": counts[label], "rate": counts[label] / total, "wilson_95_ci": wilson_interval(counts[label], total)}
    return result


def paired_summary(first, second, bootstrap_samples=10000, seed=42):
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    if first.ndim != 1 or second.shape != first.shape or len(first) < 2:
        raise ValueError("paired summaries need at least two matched runs")
    if not np.isfinite(first).all() or not np.isfinite(second).all() or bootstrap_samples < 1:
        raise ValueError("scores must be finite and bootstrap_samples positive")
    delta = second - first
    generator = np.random.default_rng(seed)
    means = np.empty(bootstrap_samples)
    for start in range(0, bootstrap_samples, 1000):
        size = min(1000, bootstrap_samples - start)
        indices = generator.integers(0, len(delta), size=(size, len(delta)))
        means[start:start + size] = delta[indices].mean(1)
    return {"paired_runs": len(delta), "first_mean": float(first.mean()), "first_sd": float(first.std(ddof=1)), "second_mean": float(second.mean()), "second_sd": float(second.std(ddof=1)), "mean_delta": float(delta.mean()), "delta_sd": float(delta.std(ddof=1)), "paired_bootstrap_95_ci": np.percentile(means, [2.5, 97.5]).tolist(), "deltas": delta.tolist(), "bootstrap_samples": bootstrap_samples, "seed": seed}


_BASELINES = ("soft_kd", "kid")


def _paired_runs(rows, input_type):
    groups = {}
    for row in rows:
        runs = groups.setdefault(row["dataset"], {})
        seed = row["seed"]
        if type(seed) is not int or seed in runs:
            raise ValueError("each dataset needs three distinct integer seeds")
        scores = {model: row[model] for model in ("redisql", *_BASELINES)}
        if input_type == "counts":
            count = row["count"]
            if type(count) is not int or count <= 0 or any(run["count"] != count for run in runs.values()):
                raise ValueError("counts require one positive integer denominator per dataset")
            if any(type(x) is not int or not 0 <= x <= count for x in scores.values()):
                raise ValueError("correct counts must be integers between zero and count")
            deltas = {b: Fraction(100 * (scores["redisql"] - scores[b]), count) for b in _BASELINES}
        else:
            if "count" in row or any(type(x) not in (int, float) or not 0 <= x <= 100 for x in scores.values()):
                raise ValueError("supply EX percentages from 0 to 100 without count, or use t-holm-counts")
            ex = {k: Fraction(str(x)) for k, x in scores.items()}
            deltas = {b: ex["redisql"] - ex[b] for b in _BASELINES}
        runs[seed] = {"count": row.get("count"), "deltas": deltas}
    if len(groups) != 2 or any(len(runs) != 3 for runs in groups.values()):
        raise ValueError("expected two datasets with three seeds each")
    summaries = []
    for dataset, runs in groups.items():
        seeds = sorted(runs)
        for baseline in _BASELINES:
            deltas = [runs[s]["deltas"][baseline] for s in seeds]
            summaries.append({"dataset": dataset, "baseline": baseline, "seeds": seeds,
                              "deltas_pp": list(map(float, deltas)), "gain_pp": float(mean(deltas)),
                              "paired_sd_pp": stdev(deltas)})
    return summaries


def paired_t_holm(rows, input_type):
    if input_type not in {"summary", "counts", "ex"}:
        raise ValueError("expected summary, counts, or ex")
    if any(not isinstance(r, dict) or not isinstance(r.get("dataset"), str) or not r["dataset"].strip() for r in rows):
        raise ValueError("each row needs a dataset name")
    if input_type == "summary" and any(type(row.get("assumed", False)) is not bool for row in rows):
        raise ValueError("assumed must be a boolean")
    summaries = rows if input_type == "summary" else _paired_runs(rows, input_type)
    datasets = {row["dataset"] for row in summaries}
    expected = {(d, b) for d in datasets for b in _BASELINES}
    comparisons = []
    critical = 0.95 * math.sqrt(2 / (1 - 0.95**2))
    for row in summaries:
        key = row["dataset"], row["baseline"]
        if not isinstance(key[1], str) or key not in expected or row.get("n", 3) != 3:
            raise ValueError("supply one three-seed summary per dataset and baseline (soft_kd, kid)")
        expected.remove(key)
        gain, sd = row["gain_pp"], row["paired_sd_pp"]
        if type(gain) not in (int, float) or not -100 <= gain <= 100:
            raise ValueError("gain_pp must be between -100 and 100")
        if type(sd) not in (int, float) or not math.isfinite(sd) or sd <= 0:
            raise ValueError("paired t tests require a positive finite paired_sd_pp")
        se = sd / math.sqrt(3)
        t = gain / se
        scale = math.hypot(t, math.sqrt(2))
        p = 1.0 if t == 0 else 2 / (scale * (scale + abs(t)))
        result = {"dataset": key[0], "baseline": key[1], "gain_pp": gain, "paired_sd_pp": sd,
                  "ci95_pp": [gain - critical * se, gain + critical * se], "t": t, "p_raw": p}
        if input_type == "summary":
            result["assumed"] = row.get("assumed", False)
        else:
            result.update(seeds=row["seeds"], deltas_pp=row["deltas_pp"])
        comparisons.append(result)
    if len(datasets) != 2 or expected:
        raise ValueError("the Holm family requires both baselines on each of two datasets")
    adjusted = 0.0
    for rank, result in enumerate(sorted(comparisons, key=lambda r: r["p_raw"])):
        adjusted = min(1.0, max(adjusted, (len(comparisons) - rank) * result["p_raw"]))
        result["p_holm"] = adjusted
    return {"input_type": input_type, "paired_runs": 3, "df": 2, "alternative": "two-sided",
            "sensitivity_analysis": any(result.get("assumed", False) for result in comparisons),
            "comparisons": comparisons}


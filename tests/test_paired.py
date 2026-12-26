import json
import math
import pytest

from redisql import cli
from redisql.analysis import paired_t_holm
from redisql.storage import write_jsonl


@pytest.fixture
def summaries():
    return [
        {"dataset": "spider", "baseline": "soft_kd", "gain_pp": 2.5, "paired_sd_pp": 0.31},
        {"dataset": "spider", "baseline": "kid", "gain_pp": 1.6, "paired_sd_pp": 0.31, "assumed": True},
        {"dataset": "wikisql", "baseline": "soft_kd", "gain_pp": 1.4, "paired_sd_pp": 0.31},
        {"dataset": "wikisql", "baseline": "kid", "gain_pp": 0.9, "paired_sd_pp": 0.31},
    ]


@pytest.fixture
def counts():
    return [
        {"dataset": dataset, "seed": i, "count": n, "redisql": 4 + i, "soft_kd": 3, "kid": 7}
        for dataset, n in (("a", 7), ("b", 13)) for i in (2, 0, 1)
    ]


def invoke(tmp_path, capsys, rows, mode):
    source, target = tmp_path / "data.jsonl", tmp_path / "paired.json"
    write_jsonl(source, rows)
    cli.main(["paired", "--method", "t-holm-" + mode, "--input", str(source), "--output", str(target)])
    result = json.loads(capsys.readouterr().out)
    assert result == json.loads(target.read_text())
    assert result["input_type"] == mode
    assert result["paired_runs"] == 3
    assert result["df"] == 2
    assert result["alternative"] == "two-sided"
    assert result["sensitivity_analysis"] == any(row.get("assumed") for row in rows)
    return result["comparisons"]


def test_table_one_summary(tmp_path, capsys, summaries):
    comparisons = invoke(tmp_path, capsys, summaries, "summary")
    assert [r["assumed"] for r in comparisons] == [False, True, False, False]
    for row, bounds in zip(comparisons, [(1.73, 3.27), (0.83, 2.37), (0.63, 2.17), (0.13, 1.67)], strict=True):
        assert row["ci95_pp"] == pytest.approx(bounds, abs=0.005)
    assert [r["p_raw"] for r in comparisons] == pytest.approx([0.0050862634, 0.0122829505, 0.0159534812, 0.0373459767])
    assert [r["p_holm"] for r in comparisons] == pytest.approx([0.0203450535, 0.0368488515, 0.0368488515, 0.0373459767])
    assert paired_t_holm(summaries[::-1], "summary")["comparisons"] == comparisons[::-1]


def test_counts_and_unrounded_ex_match(tmp_path, capsys, counts):
    scores = [{"dataset": r["dataset"], "seed": r["seed"],
               **{m: 100 * r[m] / r["count"] for m in ("redisql", "soft_kd", "kid")}} for r in counts]
    by_count = invoke(tmp_path, capsys, counts, "counts")
    by_ex = invoke(tmp_path, capsys, scores, "ex")
    assert len(by_count) == 4
    for exact, computed in zip(by_count, by_ex, strict=True):
        n = 7 if exact["dataset"] == "a" else 13
        sign = 1 if exact["baseline"] == "soft_kd" else -1
        assert exact["seeds"] == [0, 1, 2]
        assert exact["paired_sd_pp"] == pytest.approx(100 / n)
        assert exact["gain_pp"] == pytest.approx(sign * 200 / n)
        assert exact["t"] == pytest.approx(sign * 2 * math.sqrt(3))
        assert exact["p_raw"] == pytest.approx(1 - math.sqrt(6 / 7))
        assert exact["p_holm"] == pytest.approx(4 * exact["p_raw"])
        for metric in ("deltas_pp", "paired_sd_pp", "gain_pp", "t", "ci95_pp", "p_raw", "p_holm"):
            assert computed[metric] == pytest.approx(exact[metric])


def test_zero_effect_and_holm_cap(summaries):
    for row in summaries:
        row["gain_pp"] = 0.0
    for result in paired_t_holm(summaries, "summary")["comparisons"]:
        assert result["p_raw"] == result["p_holm"] == 1.0


@pytest.mark.parametrize("change", [
    {"n": 4}, {"assumed": "false"}, {"baseline": "soft_kd"}, {"paired_sd_pp": -1}, {"paired_sd_pp": 0},
    {"gain_pp": math.nan}, {"paired_sd_pp": math.inf},
])
def test_invalid_summary(summaries, change):
    summaries[1].update(change)
    with pytest.raises(ValueError):
        paired_t_holm(summaries, "summary")


@pytest.mark.parametrize("change", [
    {"count": 0}, {"count": 8}, {"seed": 2}, {"redisql": 7.5}, {"kid": 8}, {"soft_kd": -1},
])
def test_invalid_runs(counts, change):
    counts[1].update(change)
    with pytest.raises(ValueError):
        paired_t_holm(counts, "counts")


def test_incomplete_family_and_wrong_units(counts, summaries):
    with pytest.raises(ValueError, match="both baselines"):
        paired_t_holm(summaries[:-1], "summary")
    with pytest.raises(ValueError, match="three seeds"):
        paired_t_holm(counts[:-1], "counts")
    with pytest.raises(ValueError, match="without count"):
        paired_t_holm(counts, "ex")


def test_sensitivity_bound_recalculates_all_four_comparisons(summaries):
    summaries[1]["paired_sd_pp"] = 0.60
    results = paired_t_holm(summaries, "summary")
    assert results["sensitivity_analysis"]
    assert [round(r["p_holm"], 4) for r in results["comparisons"]] == [0.0203, 0.0747, 0.0479, 0.0747]

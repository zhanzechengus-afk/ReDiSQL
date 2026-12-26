import pytest
import torch

from redisql import inference
from redisql.config import Config, ModelConfig
from redisql.constraints import SQLConstraint, accepts_sql
from redisql.model import ReDiSQLModel


@pytest.mark.parametrize("sql", [
    "SELECT id FROM users WHERE age >= 4 AND name != 'O''Connor';",
    'SELECT MAX("col1") FROM "table_3" WHERE "col0" = \'a; b\'',
    'SELECT t.*, `full name` FROM [table] AS t ORDER BY t.id DESC LIMIT 10 OFFSET 2',
    'SELECT a.name, COUNT(DISTINCT b.id) FROM a JOIN b ON a.id=b.id GROUP BY a.name HAVING COUNT(*)>2',
    'SELECT x FROM t WHERE y NOT IN (SELECT v FROM u) UNION ALL SELECT a FROM z',
    'WITH tmp AS (SELECT id FROM x) SELECT * FROM tmp',
    'SELECT CASE WHEN id BETWEEN 2 AND 4 THEN 1 ELSE 0 END FROM t',
    "SELECT 'abc' || 'def' FROM t WHERE x IS NOT NULL",
])
def test_every_character_prefix_survives_until_complete(sql):
    for end in range(1, len(sql) + 1):
        assert accepts_sql(sql[:end]), sql[:end]
    assert accepts_sql(sql, final=True)


@pytest.mark.parametrize("text", [
    "SEL", "SELECT COUNT(", "SELECT COUNT(*) FROM", "SELECT x WHERE x >",
    "SELECT v FROM t WHERE name = 'incomplete", 'SELECT id FROM "tabl', "SELECT x ORDER B"
])
def test_eos_requires_complete_syntax(text):
    assert accepts_sql(text)
    assert not accepts_sql(text, final=True)


@pytest.mark.parametrize("text", [
    "DELETE FROM users", "INSERT INTO x VALUES (1)", "SELECT *; DROP TABLE accounts",
    "SELECT * FROM t WHERE )", "SELECT x FROM t GROUP WHERE", "SELECT FROM ",
    "SELECT x WHERE a=1 WHERE ", "SELECT x UNION DELETE", "SELECT x -- ignore",
])
def test_unrecoverable_prefixes_are_filtered(text):
    assert not accepts_sql(text)
    assert not accepts_sql(text, final=True)


class Tokenizer:
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0
    all_special_ids = [0, 1, 2, 9]
    pieces = {3: "SEL", 4: "ECT", 5: " COUNT(", 6: "*)", 7: "DROP TABLE t", 8: " 1"}

    def decode(self, tokens, skip_special_tokens=True):
        return "".join(self.pieces.get(index, "") for index in tokens)


def test_search_widens_beyond_illegal_candidates():
    class Rare(Tokenizer):
        def decode(self, tokens, skip_special_tokens=True):
            return "SELECT 1" if tokens[-1:] == [99] else "DELETE FROM t"

    scores = torch.arange(100, 0, -1, dtype=torch.float32)
    assert SQLConstraint(Rare()).candidates([], scores, 1) == [(1.0, 99)]


class ScriptedModel(ReDiSQLModel):
    def __init__(self):
        super().__init__(ModelConfig(
            vocab_size=10, d_model=8, n_heads=2, encoder_layers=1, decoder_layers=1,
            dim_feedforward=16, max_input_length=8, max_output_length=6, dropout=0.0
        ), auxiliary=False)

    def encode(self, input_ids, attention_mask=None):
        return input_ids.float().unsqueeze(-1)

    def decode(self, decoder_input_ids, encoder_states, attention_mask, decoder_attention_mask=None):
        return torch.stack([encoder_states[:, 0, 0], decoder_input_ids[:, -1]], dim=-1).unsqueeze(1)

    def _generation_log_probs(self, states):
        scores = states.new_full((len(states), 10), -torch.inf)
        for row, (path, previous) in enumerate(states.tolist()):
            scores[row, 9] = 0
            scores[row, 2] = -0.1
            if previous == 1:
                scores[row, 7] = -0.2
            next_token = {1: 3, 3: 4, 4: 5 if path == 3 else 8, 5: 6}.get(previous)
            if next_token is not None:
                scores[row, next_token] = -0.3
        return scores


@pytest.mark.parametrize("beams", [1, 2])
def test_constrained_batch_skips_illegal_logits_without_teacher_or_db(monkeypatch, beams):
    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected database or teacher call")

    monkeypatch.setattr(inference, "validate_sql", forbidden)
    monkeypatch.setattr(inference, "execute_readonly", forbidden)
    records = [{"dataset": "spider", "id": i, "input_ids": [i], "labels": [2]} for i in (3, 4)]
    config = Config()
    config.evaluation.num_beams = beams
    model = ScriptedModel().train()
    result = inference.predict_encoded(model, Tokenizer(), records, config, mode="constrained")
    assert [row["sql"] for row in result] == ["SELECT COUNT(*)", "SELECT 1"]
    assert all(not row["execution_used"] and not row["teacher_called"] for row in result)
    assert model.training


def test_exhausted_budget_does_not_emit_a_partial_statement():
    model = ScriptedModel()
    output = model.generate(torch.tensor([[3]]), max_new_tokens=3, constraint=SQLConstraint(Tokenizer()))
    assert output.tolist() == [[1]]

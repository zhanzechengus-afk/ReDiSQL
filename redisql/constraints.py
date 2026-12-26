import math
import re
from functools import lru_cache

from sqlglot.errors import SqlglotError

from .sql import parse_query


_GRAMMAR = {
    "start": "with query end",
    "end": "; |",
    "with": "WITH cte ctes | WITH RECURSIVE cte ctes |",
    "cte": "ID columns AS ( query )",
    "ctes": ", cte ctes |",
    "query": "select compound order limit",
    "compound": "UNION all select compound | INTERSECT select compound | EXCEPT select compound |",
    "all": "ALL |",
    "select": "SELECT modifier item items from where group",
    "modifier": "DISTINCT | ALL |",
    "item": "expr alias | * | ID . *",
    "items": ", item items |",
    "alias": "AS ID | ID |",
    "from": "FROM relation joins |",
    "relation": "ID qualifier alias | ( query ) alias",
    "qualifier": ". ID |",
    "joins": ", relation joins | join relation condition joins |",
    "join": "JOIN | INNER JOIN | CROSS JOIN | LEFT outer JOIN | RIGHT outer JOIN | FULL outer JOIN | NATURAL JOIN",
    "outer": "OUTER |",
    "condition": "ON expr | USING ( ID names ) |",
    "columns": "( ID names ) |",
    "names": ", ID names |",
    "where": "WHERE expr |",
    "group": "GROUP BY expr list having |",
    "having": "HAVING expr |",
    "order": "ORDER BY expr dir orders |",
    "orders": ", expr dir orders |",
    "dir": "ASC | DESC |",
    "limit": "LIMIT expr offset |",
    "offset": "OFFSET expr | , expr |",
    "expr": "atom tail",
    "list": ", expr list |",
    "atom": "ID call | NUM | STR | NULL | TRUE | FALSE | unary atom | ( inner ) | EXISTS ( query ) | case | CAST ( expr AS ID )",
    "unary": "NOT | - | + | ~",
    "call": ". ID call | ( args ) |",
    "args": "modifier expr list | * |",
    "inner": "query | expr list",
    "case": "CASE optional when morewhen else END",
    "optional": "expr |",
    "when": "WHEN expr THEN expr",
    "morewhen": "when morewhen |",
    "else": "ELSE expr |",
    "tail": "operator atom tail | predicate tail | NOT predicate tail | IS atom tail | COLLATE ID tail |",
    "predicate": "IN ( inner ) | LIKE atom | GLOB atom | BETWEEN atom AND atom",
    "operator": "= | == | != | <> | < | > | <= | >= | + | - | * | / | % | AND | OR | CONCAT",
}
_RULES = {name: tuple(tuple(branch.split()) for branch in branches.split("|")) for name, branches in _GRAMMAR.items()}
_KEYWORDS = {part for branches in _RULES.values() for branch in branches for part in branch if part.isupper()} - {"ID", "STR", "NUM", "CONCAT"}

_LEXER = re.compile(
    r"""(?P<word>[^\W\d][\w$]*)|(?P<number>(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"""
    r"""|(?P<string>'(?:''|[^'])*'?)|(?P<quoted>"(?:""|[^"])*"?|`(?:``|[^`])*`?|\[[^\]]*\]?)"""
    r"""|(?P<operator>--|/\*|<=|>=|<>|!=|==|\|\||[=<>~+*/%!-]|\|)|(?P<punct>[.,();])|(?P<space>\s+)"""
)


@lru_cache(maxsize=4096)
def _expand(stack):
    if not stack or stack[0] not in _RULES:
        return (stack,)
    return tuple(next_stack for branch in _RULES[stack[0]] for next_stack in _expand(branch + stack[1:]))


_INITIAL = frozenset(_expand(("start",)))


@lru_cache(maxsize=4096)
def _advance(states, symbol):
    return frozenset(
        continuation for stack in states if stack and stack[0] == symbol
        for continuation in _expand(stack[1:])
    )


def _viable_prefix(text, final):
    states = _INITIAL
    offset = 0
    for match in _LEXER.finditer(text):
        if match.start() != offset:
            return False
        offset = match.end()
        kind, value = match.lastgroup, match.group()
        if kind == "space":
            continue
        partial = not final and offset == len(text)
        if kind == "word":
            upper = value.upper()
            if partial and any(stack and (stack[0] == "ID" or (stack[0] in _KEYWORDS and stack[0].startswith(upper))) for stack in states):
                return True
            symbol = upper if upper in _KEYWORDS else "ID"
        elif kind == "number":
            symbol = "NUM"
            if not final and text[offset:] in {"E", "e", "e-", "e+", "E-", "E+"}:
                return bool(_advance(states, symbol))
        elif kind in {"string", "quoted"}:
            closer = "]" if value[0] == "[" else value[0]
            if len(value) == 1 or value[-1] != closer:
                if not partial:
                    return False
            symbol = "STR" if kind == "string" else "ID"
        elif value == "||":
            symbol = "CONCAT"
        elif partial and value in {"!", "|", "."}:
            symbol = {"!": "!=", "|": "CONCAT", ".": "NUM"}[value]
            if _advance(states, symbol):
                return True
            symbol = value
        else:
            symbol = value
        states = _advance(states, symbol)
        if not states:
            return False
    return offset == len(text) and (not final or () in states)


def accepts_sql(text, final=False):
    if not text or "\x00" in text or not _viable_prefix(text, final):
        return False
    if final:
        try:
            parse_query(text)
        except (ValueError, SqlglotError, RecursionError):
            return False
    return True


class SQLConstraint:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.eos = tokenizer.eos_token_id
        self.special = set(getattr(tokenizer, "all_special_ids", ()))
        self.special.update((tokenizer.bos_token_id, tokenizer.pad_token_id))

    def complete(self, tokens):
        return accepts_sql(self.tokenizer.decode(tokens, skip_special_tokens=True), final=True)

    def candidates(self, tokens, scores, count):
        accepted = []
        seen = set()
        width = max(8, count)
        while len(accepted) < count:
            values, indices = scores.topk(min(width, scores.numel()))
            for score, index in zip(values.tolist(), indices.tolist()):
                if not math.isfinite(score) or index in seen:
                    continue
                seen.add(index)
                if index == self.eos:
                    valid = self.complete(tokens)
                elif index in self.special:
                    continue
                else:
                    text = self.tokenizer.decode([*tokens, index], skip_special_tokens=True)
                    valid = accepts_sql(text)
                if valid:
                    accepted.append((score, index))
                    if len(accepted) == count:
                        break
            if width >= scores.numel() or not math.isfinite(values[-1].item()):
                break
            width *= 4
        return accepted

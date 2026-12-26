_COMPANY_JOIN = (
    "SELECT T1.company_name FROM Third_Party_Companies AS T1 "
    "JOIN Maintenance_Contracts AS T2 ON T1.company_id  =  T2.maintenance_contract_company_id"
)
_MISSING_JOIN = " JOIN Ref_Company_Types AS T3 ON T1.company_type_code  =  T3.company_type_code"
_LATEST = " ORDER BY T2.contract_end_date DESC LIMIT 1"
_TOP_DOCUMENTS = "SELECT document_name FROM documents GROUP BY {} ORDER BY count(*) DESC LIMIT 3"
_BRANCHES = tuple(_TOP_DOCUMENTS.format(key) for key in ("document_type_code", "document_structure_code"))
_DOCUMENT_QUESTIONS = {
    "Find the list of documents that are both in the most three popular type and have the most three popular structure.",
    "What are the names of documents that have both one of the three most common types and one of three most common structures?",
}
_CORRECTIONS = {
    (
        "assets_maintenance",
        "What is the description of the type of the company who concluded its contracts most recently?",
        _COMPANY_JOIN + _MISSING_JOIN + _LATEST,
    ): ("spider_1_0_structured_join", _COMPANY_JOIN + _LATEST),
    **{
        ("document_management", question, " INTERSECT ".join(_BRANCHES)): (
            "spider_1_0_sqlite_intersect",
            " INTERSECT ".join(f"SELECT document_name FROM ({branch})" for branch in _BRANCHES),
        )
        for question in _DOCUMENT_QUESTIONS
    },
}


def correct_training_references(fit, validation):
    changes = []
    for split, records in (("fit", fit), ("validation", validation)):
        for record in records:
            if record["dataset"] != "spider":
                continue
            db_id = record.get("db_id")
            match = _CORRECTIONS.get((db_id, record["question"], record["query"]))
            if match is None:
                continue
            rule, query = match
            if db_id == "assets_maintenance" and any(
                table["name"].casefold() == "ref_company_types" for table in record["schema"]["tables"]
            ):
                continue
            changes.append({
                "id": record["id"], "split": split, "db_id": db_id, "rule": rule,
                "original_query": record["query"], "query": query,
            })
            record["source_annotation"] = {
                key: record.pop(key) for key in ("query", "sql", "query_toks", "query_toks_no_value")
                if key in record
            }
            record["query"] = query
    return changes

"""Liquid's parsing.py over the cases test_values reads, one answer a line in the same form:
    python -I tests/values_ref.py path/to/parsing.py cases.json"""
import importlib.util
import json
import sys

sys.stdout.reconfigure(encoding="utf-8")
spec = importlib.util.spec_from_file_location("parsing", sys.argv[1])
parsing = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parsing)
for case in json.load(open(sys.argv[2], encoding="utf-8")):
    kind, text, context = case.get("kind", "number"), case["text"], case.get("context", "")
    if kind == "date":
        value, ambiguous = parsing.parse_date(text, context)
        print(json.dumps(value, ensure_ascii=False), "true" if ambiguous else "false")
    elif kind == "unit":
        print(json.dumps(parsing.written_unit(text), ensure_ascii=False))
    else:
        print(json.dumps(parsing.parse_number(text, context, unit=case.get("unit"))))

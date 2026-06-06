"""Validate every merged record against schema.json (JSON Schema draft 2020-12).
Exit code 1 if any record is invalid. Run from `pipeline/`:
    cd pipeline && python validate.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = Path(__file__).parent / "schema.json"
MERGED = ROOT / "data" / "merged"


def main():
    from jsonschema import Draft202012Validator
    schema = json.load(open(SCHEMA))
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)

    total = bad = 0
    files = sorted(MERGED.glob("merged.*.jsonl"))
    if not files:
        print("No merged files found. Run merge.py first.")
        return
    for p in files:
        for i, line in enumerate(open(p, encoding="utf-8")):
            line = line.strip()
            if not line:
                continue
            total += 1
            errs = list(validator.iter_errors(json.loads(line)))
            if errs:
                bad += 1
                if bad <= 10:
                    print(f"  {p.name}:{i}: {errs[0].message}")
    print(f"validated {total} records across {len(files)} files; {bad} invalid")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

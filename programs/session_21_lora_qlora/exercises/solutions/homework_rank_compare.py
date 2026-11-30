"""Session 21 homework - solution helper: score model outputs for JSON validity and field accuracy."""
import json


def score(outputs, expected):
    """outputs: list of raw model strings; expected: list of dicts with the right answers."""
    valid = correct = 0
    for out, exp in zip(outputs, expected):
        try:
            got = json.loads(out)
            valid += 1
            correct += sum(got.get(k) == v for k, v in exp.items()) / len(exp)
        except json.JSONDecodeError:
            pass
    n = len(expected)
    return {"json_valid": valid / n, "field_accuracy": correct / n}


print(score(['{"category": "billing", "priority": "high"}', "not json"],
            [{"category": "billing", "priority": "high"}, {"category": "account", "priority": "low"}]))

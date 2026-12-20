"""The synthetic data must be the same on every run: the evaluation's truth depends on it."""

import os
import subprocess
import sys

from kyc_assistant.datasets.synthetic.people import ANOMALIES

SCRIPT = """
import json
from dataclasses import asdict
from datetime import date
from kyc_assistant.datasets.synthetic.people import ANOMALIES, Generator
gen = Generator(7, date(2026, 12, 7))
cases = [gen.case(f"c{i}", a) for i, a in enumerate([None, *ANOMALIES])]
print(json.dumps([asdict(c) for c in cases], default=str, sort_keys=True))
"""


def generate(hash_seed: str) -> str:
    env = dict(os.environ, PYTHONHASHSEED=hash_seed)
    return subprocess.run(
        [sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, check=True
    ).stdout


def test_generator_does_not_depend_on_string_hashing():
    # string hashes, and so the order of sets of strings, change from one interpreter to the next
    assert generate("1") == generate("2")


def test_every_anomaly_has_a_rule(rules):
    assert all(rule in rules["rules"] for rule in ANOMALIES.values())

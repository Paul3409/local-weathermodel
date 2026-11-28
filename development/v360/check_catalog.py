"""Validate the approved scope registry without external dependencies."""
import json
from pathlib import Path

catalog = json.loads(Path(__file__).with_name("products.json").read_text())
expected = dict(temperature=11, precipitation=15, wind=13, atmosphere=13, severe=15, synoptic=12)
assert {k: len(v) for k, v in catalog["groups"].items()} == expected
ids = [p for group in catalog["groups"].values() for p in group]
assert len(ids) == len(set(ids)) == 79
print("79 unique planned products; availability not yet verified")

"""Recorded method parameters for tests of historical algorithm interfaces."""

import json
from pathlib import Path

METHOD_FIXTURES = json.loads(
    (Path(__file__).resolve().parent / "fixtures/fleet_methods.json").read_text(
        encoding="utf-8"
    )
)["methods"]
METHOD_FIXTURES.update(json.loads(
    (Path(__file__).resolve().parent / "fixtures/pair_recovery_method_declarations.json").read_text(
        encoding="utf-8"
    )
)["methods"])

# The archived record remains unchanged. Tests pass its implemented algorithm
# parameters to the current controller rather than an obsolete policy flag.
for declaration in METHOD_FIXTURES.values():
    declaration.pop("successor_guard", None)

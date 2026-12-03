#!/usr/bin/env python3
"""Audit every native 1 ms epoch, including roll/pitch and inter-epoch motion."""

import argparse
import json

from distributed_controller.physical_audit import audit_physics

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    args = parser.parse_args()
    report = audit_physics(args.directory)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["required_clearance_passed"] else 1)

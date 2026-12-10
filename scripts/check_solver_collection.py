"""Check the release scenario manifest against pytest's actual marker selection."""

import sys
from collections import Counter

import pytest
from validate_heavy_test_evidence import MARKER_EXPRESSION, load_scenario_manifest


class SelectedTests:
    def pytest_collection_finish(self, session):
        self.selected = Counter(item.nodeid for item in session.items)


def main():
    scenarios = load_scenario_manifest()["requiredScenarios"]
    expected = [
        row["junit"]["classname"].replace(".", "/") + ".py::" + row["junit"]["name"]
        for row in scenarios
    ]
    selected = SelectedTests()
    status = pytest.main(
        ["--collect-only", "-q", "-m", MARKER_EXPRESSION, *expected], plugins=[selected]
    )
    if status:
        return status
    missing = [node for node in expected if selected.selected[node] != 1]
    if missing:
        print("Required solver scenarios missing or duplicated:", *missing, sep="\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

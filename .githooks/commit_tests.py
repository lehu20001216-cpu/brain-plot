"""commit_tests.py <part> <parts> <stop> <domains> <test files...>: one share of the tests of a commit.

Tests marked ``slow`` are left for the release run (docs/testing.md). Of the baseline pages only those of <domains> are
drawn ("all", or names joined by commas). No test starts after <stop> (time.time()); those left out are named.
"""

from collections import Counter
import sys
import time

import pytest


class CommitTests:
    def __init__(self, part, parts, stop, domains):
        self.part, self.parts, self.stop, self.domains = part, parts, stop, domains
        self.late = Counter()

    def _wanted(self, item):
        page = getattr(item, "callspec", None) and item.callspec.params.get("page")
        if page is not None and self.domains != ["all"] and page.parent.name not in self.domains:
            return False
        return item.get_closest_marker("slow") is None

    def pytest_collection_modifyitems(self, items):
        items[:] = [item for item in items if self._wanted(item)][self.part :: self.parts]

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_protocol(self, item):
        if time.time() > self.stop:
            self.late[item.location[0]] += 1
            return True

    def pytest_terminal_summary(self, terminalreporter):
        for file, n in self.late.items():
            terminalreporter.write_line(f"NOT RUN {n} {file}")


if __name__ == "__main__":
    part, parts, stop, domains, *files = sys.argv[1:]
    share = CommitTests(int(part), int(parts), float(stop), domains.split(","))
    code = pytest.main(["-q", "--tb=short", "-p", "no:cacheprovider", *files], plugins=[share])
    sys.exit(0 if code == pytest.ExitCode.NO_TESTS_COLLECTED else code)

"""Recompute the paper from the published CSVs alone."""

import pytest

from paper.analysis import FILES, HERE, load, read_dataset, recovery_groups, statistics
from paper.build import render
from paper.tables import patterns


def test_published_tables_follow_from_csv():
    rows, examples = load()
    for name, value in render(rows, examples).items():
        assert (HERE / "generated" / name).read_text() == value
    groups = recovery_groups(rows)
    assert sorted(k for keys in patterns(rows).values() for k in keys) == sorted(
        groups["supplied"] + groups["extended"]
    )
    counts = statistics(rows)
    for group, keys in groups.items():
        for key in keys:
            subset = rows.copy()
            del subset[key]
            results = statistics(subset)
            assert counts["recovery-before"] - results["recovery-before"] == (
                group == "supplied"
            )
            assert counts["recovery-after"] - results["recovery-after"] == (
                group in ("supplied", "extended")
            )
            assert counts["conditional"] - results["conditional"] == (group != "open")


@pytest.mark.parametrize("filename", FILES)
def test_duplicate_record_rejected(filename):
    files = {name: (HERE / "generated" / name).read_text() for name in FILES}
    files[filename] += files[filename].splitlines(keepends=True)[1]
    with pytest.raises(ValueError, match="repeated key|Duplicate"):
        read_dataset(files)


def test_method_join_uses_keys():
    files = {name: (HERE / "generated" / name).read_text() for name in FILES}
    header, *body = files["guarantees.csv"].splitlines(keepends=True)
    files["guarantees.csv"] = header + "".join(reversed(body))
    assert read_dataset(files) == load()
    files["guarantees.csv"] = header + "".join(body[1:])
    with pytest.raises(ValueError, match="keys differ"):
        read_dataset(files)

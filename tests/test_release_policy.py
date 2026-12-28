"""Regression tests for the release decision before any publishing permissions."""

import pytest

from benchmarks.release_policy import check_tag


@pytest.mark.parametrize(
    "tag,version,preview",
    [
        ("v1.0.0", "1.0.0", False),
        ("v0.1.0-rc.1", "0.1.0rc1", True),
        ("v1.2.3-beta.0", "1.2.3b0", True),
        ("v1.2.3-alpha.7", "1.2.3a7", True),
    ],
)
def test_release_identity(tag, version, preview):
    assert check_tag(tag, version, "a" * 40, "a" * 40, "true") is preview


@pytest.mark.parametrize(
    "tag",
    [
        "",
        "v1.0",
        "v01.0.0",
        "v1.0.0\n",
        "v1.0.0+local",
        "v1.0.0-rc.01",
        "v1.0.0rc1",
        "v1.0.0-dev.0",
        "v2.0.0",
    ],
)
def test_no_aliases_or_mismatches(tag):
    with pytest.raises(ValueError):
        check_tag(tag, "1.0.0", "a" * 40, "a" * 40, "true")


@pytest.mark.parametrize(
    "tagged,main,protected",
    [
        ("a" * 40, "b" * 40, "true"),
        ("", "", "true"),
        ("a" * 40, "a" * 40, "false"),
        ("a" * 40, "a" * 40, ""),
    ],
)
def test_unprotected_or_not_current_main(tagged, main, protected):
    with pytest.raises(ValueError):
        check_tag("v1.0.0", "1.0.0", tagged, main, protected)

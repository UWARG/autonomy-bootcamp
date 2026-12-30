"""
TODO(bootcamper): write the tests for ``src/waypoint_utils.py`` in here.

The example below covers files that parse fine: with and without ``home``,
and files with comments and blank lines in them. The rest is yours:

- Bad data: a file whose top level isn't a mapping, waypoints missing
  ``lat``, ``lon``, or ``alt``, values that aren't numbers, YAML that
  doesn't parse, and a file that isn't there.
- Out of range: latitudes past +/-90 and longitudes past +/-180 get
  rejected.
- Nothing to work with: an empty file, an empty ``waypoints`` list, and
  ``sort_clockwise_sweep`` given a list of 0 or 1 waypoints.
- ``east_north_coordinate_offset_m``: offsets you worked out yourself,
  compared with ``pytest.approx``. Never use ``==`` on meters.
- Ordering: with no ``home``, ``sort_clockwise_sweep`` goes clockwise
  starting from north.
- With a ``home``: the order starts in home's direction instead, and goes
  back to starting at north if home is right on top of the centroid.
- Two waypoints in the same direction: the closer one comes first.
- Parsing gives you frozen ``Coordinate`` objects that can't be changed.

Graded by ``warg run utils grade-tests``: pass on the real code, 90% branch
coverage, and fail on every broken copy in ``grader/mutants/``.
"""

import math

import pytest

from src.constants import EARTH_RADIUS_M
from src.types import Coordinate
from src.waypoint_utils import (
    east_north_coordinate_offset_m,
    parse_waypoints_file,
    sort_clockwise_sweep,
)


# The helper and the test below are given to you.
def write_to_tmp_waypoints_file(tmp_path, text):
    """Write ``text`` to a YAML file and hand back its path.

    ``tmp_path`` is a pytest fixture: a fresh empty directory per test.
    """
    path = tmp_path / "waypoints.yaml"
    path.write_text(text)
    return path


# One test, three files. ``parametrize`` runs the test body once per
# ``(text, expected)`` pair, and ``ids`` names each run so a failure tells you
# which file broke.
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            """
            home: {lat: 1, lon: 2, alt: 3}
            waypoints:
              - {lat: 4, lon: 5, alt: 6}
            """,
            (Coordinate(1, 2, 3), [Coordinate(4, 5, 6)]),
        ),
        (
            """
            waypoints:
              - {lat: 4, lon: 5, alt: 6}
              - {lat: 7, lon: 8, alt: 9}
            """,
            (None, [Coordinate(4, 5, 6), Coordinate(7, 8, 9)]),
        ),
        (
            """
            # a lap

            home: {lat: 1, lon: 2, alt: 3}

            waypoints:
              # first leg
              - {lat: 4, lon: 5, alt: 6}
            """,
            (Coordinate(1, 2, 3), [Coordinate(4, 5, 6)]),
        ),
        (
            "",
            (None, [])
        ),
        (
            """
            home: {lat: 0, lon: 100, alt: 0}
            """,
            (Coordinate(0, 100, 0), [])
        )
    ],
    ids=["home-and-waypoints", "no-home", "comments-and-blank-lines", "empty", "only-home"],
)
def test_parse_waypoints_file_success(tmp_path, text, expected):
    path = write_to_tmp_waypoints_file(tmp_path, text)
    assert parse_waypoints_file(path) == expected

@pytest.mark.parametrize(
    ("text", "msg"),
    [
        (
            """
            home: {lat: 100, lon: 0, alt: 0}
            """,
            "out of range"
        ),
        (
            """
            home: {lat: 0, lon: 200, alt: 0}
            """,
            "out of range"
        ),
        (
            """
            home: {lon: 0, alt: 0}
            """,
            "missing key"
        ),
        (
            "home: 0",
            "must be a mapping"
        ),
        (
            "!@#!@$12w124!@$@#%%#$@!#1212312",
            "invalid YAML"
        ),
        (
            "waypoints: 123",
            "must be a list"
        ),
        (
            "123",
            "expected a mapping"
        ),
        (
            """
            home: {lat: "hey", lon: 0, alt: 0}
            """,
            "non-numeric value"
        ),
        (
            """
            home: {lat: 0, lon: 0}
            """,
            "missing key"
        ),
    ],
    ids=["lat-out-of-range", "lon-out-of-range", "missing-lat", "coord-not-dict", "yaml-error", "waypoints-not-list", "data-not-dict", "non-numeric-lat", "alt-missing"],
)
def test_parse_waypoints_file_error(tmp_path, text, msg):
    path = write_to_tmp_waypoints_file(tmp_path, text)
    try:
        parse_waypoints_file(path)
        assert False
    except ValueError as error:
        assert msg in str(error)

@pytest.mark.parametrize(
    ("waypoints", "home", "expected"),
    [
        (
            [],
            None,
            []
        ),
        (
            [Coordinate(-1, 0, 0), Coordinate(1, 0, 0)],
            None,
            [Coordinate(1, 0, 0), Coordinate(-1, 0, 0)]
        ),
        (
            [Coordinate(1, 0, 0), Coordinate(0, 1, 0), Coordinate(-1, 0, 0), Coordinate(0, -1, 0)],
            Coordinate(-1, 0, 0),
            [Coordinate(-1, 0, 0), Coordinate(0, -1, 0), Coordinate(1, 0, 0), Coordinate(0, 1, 0)]
        ),
        (
            [Coordinate(2, 0, 0), Coordinate(1, 0, 0), Coordinate(-3, 0, 0)],
            None,
            [Coordinate(1, 0, 0), Coordinate(2, 0, 0), Coordinate(-3, 0, 0)]
        ),
    ],
    ids=["empty", "two-points", "circle", "distances"]
)
def test_sort_clockwise_sweep(waypoints, home, expected):
    assert sort_clockwise_sweep(waypoints, home) == expected

EARTH_ONE_DEGREE_M = EARTH_RADIUS_M * math.tau / 360

@pytest.mark.parametrize(
    ("a", "b", "expected_offset"),
    [
        (
            Coordinate(0, 0, 0),
            Coordinate(0, 1, 0),
            (EARTH_ONE_DEGREE_M, 0)
        ),
        (
            Coordinate(0, 0, 0),
            Coordinate(1, 0, 0),
            (0, EARTH_ONE_DEGREE_M)
        ),
        (
            Coordinate(90, 0, 0),
            Coordinate(90, 100, 0),
            (0, 0)
        )
    ],
    ids=["equator", "meridian", "north-pole"]
)
def test_east_north_coordinate_offset_m(a, b, expected_offset):
    east, north = east_north_coordinate_offset_m(a.lat, a.lon, b.lat, b.lon)
    expected_east, expected_north = expected_offset
    assert east == pytest.approx(expected_east, abs=0.001)
    assert north == pytest.approx(expected_north, abs=0.001)

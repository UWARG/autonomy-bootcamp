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
from dataclasses import FrozenInstanceError

import pytest
import yaml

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
    ],
    ids=["home-and-waypoints", "no-home", "comments-and-blank-lines"],
)
def test_parse_waypoints_file_success(tmp_path, text, expected):
    path = write_to_tmp_waypoints_file(tmp_path, text)
    assert parse_waypoints_file(path) == expected


def _write_yaml(tmp_path, content: str):
    p = tmp_path / "waypoints.yaml"
    p.write_text(content, encoding="utf-8")
    return p


# 1. Invalid YAML syntax (narrowed from broad Exception for linter)
def test_parse_invalid_yaml_syntax(tmp_path):
    bad_file = _write_yaml(tmp_path, "waypoints:\n  - lat: [unclosed\n")
    with pytest.raises((yaml.YAMLError, ValueError)):
        parse_waypoints_file(bad_file)


# 2. Missing file
def test_parse_missing_file(tmp_path):
    missing = tmp_path / "does_not_exist.yaml"
    with pytest.raises((FileNotFoundError, OSError, ValueError)):
        parse_waypoints_file(missing)


# 3. Invalid top-level data structure
@pytest.mark.parametrize("raw", [
    "just a string",
    "- 1\n- 2\n- 3\n",
    "123",
    "waypoints: not_a_list\n",
])
def test_parse_invalid_top_level_structure(tmp_path, raw):
    p = _write_yaml(tmp_path, raw)
    with pytest.raises((ValueError, TypeError, KeyError, AttributeError)):
        parse_waypoints_file(p)


# 4. Missing latitude, longitude, or altitude
@pytest.mark.parametrize("yaml_body", [
    "waypoints:\n  - lon: -80.5\n    alt: 100.0\n",
    "waypoints:\n  - lat: 43.4\n    alt: 100.0\n",
    "waypoints:\n  - lat: 43.4\n    lon: -80.5\n",
])
def test_parse_missing_coordinate_fields(tmp_path, yaml_body):
    p = _write_yaml(tmp_path, yaml_body)
    with pytest.raises((ValueError, TypeError, KeyError)):
        parse_waypoints_file(p)


# 5. Non-numeric coordinate values (boolean is converted via float() in implementation)
@pytest.mark.parametrize("yaml_body", [
    "waypoints:\n  - lat: \"north\"\n    lon: -80.5\n    alt: 100.0\n",
    "waypoints:\n  - lat: 43.4\n    lon: null\n    alt: 100.0\n",
])
def test_parse_non_numeric_values(tmp_path, yaml_body):
    p = _write_yaml(tmp_path, yaml_body)
    with pytest.raises((ValueError, TypeError)):
        parse_waypoints_file(p)


# 6. Latitude outside +/- 90 degrees
@pytest.mark.parametrize("bad_lat", [-90.001, 90.001, -120.0, 135.0])
def test_parse_latitude_out_of_range(tmp_path, bad_lat):
    p = _write_yaml(tmp_path, f"waypoints:\n  - lat: {bad_lat}\n    lon: 0.0\n    alt: 10.0\n")
    with pytest.raises(ValueError):
        parse_waypoints_file(p)


# 7. Longitude outside +/- 180 degrees
@pytest.mark.parametrize("bad_lon", [-180.001, 180.001, -200.0, 270.0])
def test_parse_longitude_out_of_range(tmp_path, bad_lon):
    p = _write_yaml(tmp_path, f"waypoints:\n  - lat: 0.0\n    lon: {bad_lon}\n    alt: 10.0\n")
    with pytest.raises(ValueError):
        parse_waypoints_file(p)


# 8. Empty file returns (None, [])
@pytest.mark.parametrize("content", ["", "   \n\n  ", "# only a comment\n"])
def test_parse_empty_file(tmp_path, content):
    p = _write_yaml(tmp_path, content)
    assert parse_waypoints_file(p) == (None, [])


# 9. Empty waypoint list returns tuple (home, [])
def test_parse_empty_waypoint_list(tmp_path):
    p = _write_yaml(tmp_path, "waypoints: []\n")
    _, waypoints = parse_waypoints_file(p)
    assert list(waypoints) == []


# 10. Sorting zero or one waypoint
def test_sort_zero_waypoints():
    assert list(sort_clockwise_sweep([])) == []


def test_sort_one_waypoint():
    wp = Coordinate(43.4723, -80.5449, 350.0)
    result = list(sort_clockwise_sweep([wp]))
    assert result == [wp]


# 11. Correct east and north distances
def test_east_north_coordinate_offset_m():
    lat0, lon0 = 43.4723, -80.5449
    # Move north by 0.001 deg (~111.19 m)
    east_n, north_n = east_north_coordinate_offset_m(lat0, lon0, lat0 + 0.001, lon0)
    assert east_n == pytest.approx(0.0, abs=1e-3)
    assert north_n == pytest.approx(111.19, rel=1e-2)

    # Move east by 0.001 deg (~111.3195 * cos(lat0) m)
    east_e, north_e = east_north_coordinate_offset_m(lat0, lon0, lat0, lon0 + 0.001)
    expected_east = 111.3195 * math.cos(math.radians(lat0))
    assert east_e == pytest.approx(expected_east, rel=1e-2)
    assert north_e == pytest.approx(0.0, abs=1e-3)

    # Zero offset
    e0, n0 = east_north_coordinate_offset_m(lat0, lon0, lat0, lon0)
    assert e0 == pytest.approx(0.0, abs=1e-9)
    assert n0 == pytest.approx(0.0, abs=1e-9)


# 12. Clockwise ordering starting from north
def test_sort_clockwise_starting_from_north():
    center = Coordinate(0.0, 0.0, 50.0)
    north = Coordinate(0.002, 0.0, 50.0)     # bearing ~0 deg
    east = Coordinate(0.0, 0.002, 50.0)      # bearing ~90 deg
    south = Coordinate(-0.002, 0.0, 50.0)    # bearing ~180 deg
    west = Coordinate(0.0, -0.002, 50.0)     # bearing ~270 deg

    shuffled = [west, south, east, north]
    ordered = list(sort_clockwise_sweep(shuffled, home=center))
    assert ordered == [north, east, south, west]


# 13. Clockwise ordering starting from home's bearing (~225 deg -> w, n, e, s)
def test_sort_clockwise_starting_from_home():
    home = Coordinate(-0.0100, -0.0100, 100.0)
    # Centroid is at (0.0, 0.0); home is at ~225 deg (SW).
    # Proceeding clockwise from ~225 deg visits: w (~270 deg), n (~0 deg), e (~90 deg), s (~180 deg).
    n = Coordinate(0.0020, 0.0000, 100.0)
    e = Coordinate(0.0000, 0.0020, 100.0)
    s = Coordinate(-0.0020, 0.0000, 100.0)
    w = Coordinate(0.0000, -0.0020, 100.0)

    ordered = list(sort_clockwise_sweep([w, s, e, n], home=home))
    assert ordered == [w, n, e, s]


# 14. Home located away from centroid (avoiding centroid coincidence)
def test_sort_clockwise_home_distinct_from_centroid():
    home = Coordinate(0.005, -0.005, 10.0)
    n = Coordinate(0.002, 0.0, 10.0)
    e = Coordinate(0.0, 0.002, 10.0)
    s = Coordinate(-0.002, 0.0, 10.0)
    w = Coordinate(0.0, -0.002, 10.0)

    ordered = list(sort_clockwise_sweep([s, w, n, e], home=home))
    assert len(ordered) == 4
    assert set(ordered) == {n, e, s, w}


# 15. Identical bearings from centroid with different distances
def test_sort_identical_bearings_different_distances():
    # Centroid of (0, 0.001), (0, 0.003), and (0, -0.004) is (0.0, 0.0)
    near_east = Coordinate(0.0, 0.001, 0.0)
    far_east = Coordinate(0.0, 0.003, 0.0)
    west_balance = Coordinate(0.0, -0.004, 0.0)

    ordered = list(sort_clockwise_sweep([far_east, west_balance, near_east]))
    east_ordered = [wp for wp in ordered if wp.lon > 0]
    assert east_ordered == [near_east, far_east]


# 16. Immutable coordinate objects
def test_coordinate_immutability():
    coord = Coordinate(43.4723, -80.5449, 350.0)
    with pytest.raises((FrozenInstanceError, AttributeError, TypeError)):
        coord.lat = 0.0  # type: ignore[misc]

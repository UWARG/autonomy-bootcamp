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

import pytest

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


# Bad data

def test_rejects_non_mapping(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "123")
    with pytest.raises(ValueError):
        parse_waypoints_file(path)

@pytest.mark.parametrize(
    "input",
    [
        "waypoints:\n  - {lon: 1, alt: 1}",
        "waypoints:\n  - {lat: 1, alt: 1}",
        "waypoints:\n  - {lon: 1, lat: 1}",
    ],
    ids=["missing-lat", "missing-lon", "missing-alt"],
)
def test_rejects_waypoints_missing(tmp_path, input):
    path = write_to_tmp_waypoints_file(tmp_path, input)
    with pytest.raises(ValueError):
        parse_waypoints_file(path)

def test_rejects_non_numerical_values(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "waypoints:\n  - {lat: a, lon: 1, alt: 1}")
    with pytest.raises(ValueError):
        parse_waypoints_file(path)

def test_rejects_invalid_yaml(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "waypoints:\n - {lat: 1, lon: 1, alt: 1")
    with pytest.raises(ValueError):
        parse_waypoints_file(path)

def test_rejects_file_missing(tmp_path):
    path = tmp_path / "abc.yaml"
    with pytest.raises(OSError):
        parse_waypoints_file(path)


# Latitude & longitude values

@pytest.mark.parametrize(
        "input", 
        [
            "waypoints:\n  - {lat: 91, lon: 0, alt: 0}",
            "waypoints:\n  - {lat: 0, lon: 181, alt: 0}",
            "waypoints:\n  - {lat: -91, lon: 0, alt: 0}",
            "waypoints:\n  - {lat: 0, lon: -181, alt: 0}",
        ],
        ids=["positive-out-of-range-lat", "positive-out-of-range-lon",
             "negative-out-of-range-lat", "negative-out-of-range-lon"],
)
def test_rejects_out_of_range(tmp_path, input):
    path = write_to_tmp_waypoints_file(tmp_path, input)
    with pytest.raises(ValueError):
        parse_waypoints_file(path)

       
# Nothing to work with

def test_empty_file_returns_no_home_no_waypoints(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "")
    assert parse_waypoints_file(path) == (None, [])

def test_empty_waypoints_returns_empty_list(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "waypoints:")
    assert parse_waypoints_file(path) == (None, [])


# east_north_coordinate_offset_m()

def test_offset_value():
    assert east_north_coordinate_offset_m(2, 1, 1, 2) == pytest.approx((111156.9765, -111195.0802))


# sort_clockwise_sweep()

def test_sort_given_no_waypoints():
    assert sort_clockwise_sweep([]) == []

def test_sort_given_one_waypoint():
    assert sort_clockwise_sweep([Coordinate(1, 1, 1)]) == [Coordinate(1, 1, 1)]

def test_sort_with_no_home(): # clockwise starting from north
    north = Coordinate(1, 0, 0) # north-most coordinate
    east = Coordinate(0, 1, 0)
    south = Coordinate(-1, 0, 0)
    west = Coordinate(0, -1, 0)
    assert sort_clockwise_sweep([south, east, west, north]) == [north, east, south, west]

def test_sort_with_home_not_at_centroid(): # clockwise starting from home's direction
    north = Coordinate(1, 0, 0)
    east = Coordinate(0, 1, 0)
    south = Coordinate(-1, 0, 0)
    west = Coordinate(0, -1, 0)
    home = Coordinate(0, 1, 0) # east
    # centroid: (0, 0, 0) -> home not at centroid
    assert sort_clockwise_sweep([west, north, east, south], home) == [east, south, west, north]

def test_order_with_home_at_centroid(): # clockwise starting from north
    north = Coordinate(1, 0, 0)
    east = Coordinate(0, 1, 0)
    south = Coordinate(-1, 0, 0)
    west = Coordinate(0, -1, 0)
    home = Coordinate(0, 0, 0) # at centroid
    assert sort_clockwise_sweep([south, east, west, north], home) == [north, east, south, west]

def test_order_of_waypoints_in_same_direction(): # (closer waypoint first)
    w1 = Coordinate(1, 4, 0)
    w2 = Coordinate(1, 8, 0)
    w3 = Coordinate(1, -1, 0)
    # w1 & w2 have the same relative bearing, but w1 is closer than w2
    assert sort_clockwise_sweep([w3, w1, w2]) == [w1, w2, w3]


# Parsing gives you frozen "Coordinate" objects

def test_parse_gives_frozen_coordinate(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "waypoints:\n  - {lat: 1, lon: 1, alt: 1}")
    _home, waypoint = parse_waypoints_file(path)
    with pytest.raises(AttributeError):
        waypoint[0].lat = 2
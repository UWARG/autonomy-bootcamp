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

from dataclasses import FrozenInstanceError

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

@pytest.mark.parametrize(
    ("text"),
    [
        (
          """
          waypoints:
              - {lon: 5, alt: 6}
          """
        ),
        (
          """
          waypoints:
              - {lat: 0, alt: 6}
          """
        ),
        (
          """
          waypoints:
              - {lat: 0, lon: 5}
          """
        ),
        (
          """
          waypoints:
              - {lon: a, lat: b, alt: c}
          """
        ),
        (
          """
          wrong wrong
          """
        ),
    ],
    ids=["missing-lat", "missing-lon", "missing-alt", "non-number-values", "wrong-formatting"],
)
def test_bad_data(tmp_path, text):
  path = write_to_tmp_waypoints_file(tmp_path, text)  
  with pytest.raises(ValueError):
    parse_waypoints_file(path)

def test_nonexistent_file():
  with pytest.raises(OSError):
    parse_waypoints_file("waypoints.yaml")

@pytest.mark.parametrize(
    ("text"),
    [
        (
          """
          waypoints:
              - {lon: 0, lat: -100, alt: 0}
          """
        ),
        (
          """
          waypoints:
              - {lon: 0, lat: 100, alt: 0}
          """
        ),
        (
          """
          waypoints:
              - {lon: -200, lat: 0, alt: 0}
          """
        ),
        (
          """
          waypoints:
              - {lon: 200, lat: 0, alt: 0}
          """
        ),
    ],
    ids=["smaller-latitude", "larger-latitude", "smaller-longitude", "larger-longitude"],
)
def test_out_of_range(tmp_path, text):
  path = write_to_tmp_waypoints_file(tmp_path, text)
  with pytest.raises(ValueError):
    parse_waypoints_file(path)

def test_empty_file(tmp_path):
  path = write_to_tmp_waypoints_file(tmp_path, "")
  assert parse_waypoints_file(path) == (None, [])

def test_empty_waypoints(tmp_path):
  path = write_to_tmp_waypoints_file(tmp_path, "()")
  with pytest.raises(ValueError):
    parse_waypoints_file(path)

def test_zero_waypoints():
  assert sort_clockwise_sweep([]) == []

def test_one_waypoint():
  list = [Coordinate(1, 2, 3)]
  assert sort_clockwise_sweep(list) == list

@pytest.mark.parametrize(
    ("from_lat", "from_lon", "to_lat", "to_lon", "expected"),
    [
        (
          0, 0, 0, 0, [0, 0]
        ),
        (
          0, 0, 1, 1, [111190.84626559839, 111195.0802335329]
        ),
        (
          0, 0, 0, 1, [111195.0802335329, 0]
        ),
        (
          0, 0, 1, 0, [0, 111195.0802335329]
        ),
    ],
    ids=["no-change", "diagonal-line", "same-lat", "same-long"],
)
def test_coordinate_offsets(from_lat, from_lon, to_lat, to_lon, expected):
  assert(pytest.approx(east_north_coordinate_offset_m(from_lat, from_lon, to_lat, to_lon), abs=0.0000000001) == expected)

@pytest.mark.parametrize(
    ("coordinate_list", "expected_list"),
    [
        (
          ([Coordinate(0, 0, 0), Coordinate(1, 1, 1)], [Coordinate(1, 1, 1), Coordinate(0, 0, 0)])
        ),
        (
          ([Coordinate(0, 0, 0), Coordinate(0, 1, 0)], [Coordinate(0, 1, 0), Coordinate(0, 0, 0)])
        ),
        (
          ([Coordinate(0, 0, 0), Coordinate(0, 1, 0), Coordinate(0, 2, 0), Coordinate(0, 3, 0)],
              [Coordinate(0, 2, 0), Coordinate(0, 3, 0), Coordinate(0, 1, 0), Coordinate(0, 0, 0)])
        ),
        (
          ([Coordinate(0, 1, 0), Coordinate(0, -1, 0), Coordinate(1, 0, 0), Coordinate(-1, 0, 0)],
              [Coordinate(1, 0, 0), Coordinate(0, 1, 0), Coordinate(-1, 0, 0), Coordinate(0, -1, 0)])
        ),
    ],
    ids=["diagonal-points", "shifted-one", "multiple-shifted-over", "zero-centroid"],
)
def test_sort_clockwise_no_home(coordinate_list, expected_list):
  assert sort_clockwise_sweep(coordinate_list) == expected_list

@pytest.mark.parametrize(
    ("home", "coordinate_list", "expected_list"),
    [
        (
          (Coordinate(0, 0, 0),
              [Coordinate(0, 1, 0), Coordinate(0, -1, 0), Coordinate(1, 0, 0), Coordinate(-1, 0, 0)],
              [Coordinate(1, 0, 0), Coordinate(0, 1, 0), Coordinate(-1, 0, 0), Coordinate(0, -1, 0)])
        ),
        (
          (Coordinate(-1, 0, 0),
              [Coordinate(0, 1, 0), Coordinate(0, -1, 0), Coordinate(1, 0, 0), Coordinate(-1, 0, 0)],
              [Coordinate(-1, 0, 0), Coordinate(0, -1, 0), Coordinate(1, 0, 0), Coordinate(0, 1, 0)])
        ),
        (
          (Coordinate(-1000, 0, 0),
              [Coordinate(-1000, 0, 0), Coordinate(2, 0, 0), Coordinate(1, 0, 0)],
              [Coordinate(-1000, 0, 0), Coordinate(1, 0, 0), Coordinate(2, 0, 0)])
        ),
        (
          (Coordinate(0, -1000, 0),
              [Coordinate(0, -1000, 0), Coordinate(0, 2, 0), Coordinate(0, 1, 0)],
              [Coordinate(0, -1000, 0), Coordinate(0, 1, 0), Coordinate(0, 2, 0)])
        ),
    ],
    ids=["home-atop-centroid", "home-as-a-point", "same-longitude-points", "same-latitude-points"],
)
def test_sort_clockwise_with_home(home, coordinate_list, expected_list):
  assert sort_clockwise_sweep(coordinate_list, home) == expected_list

def test_frozen_objects():
  sorted = sort_clockwise_sweep([Coordinate(0, 0, 0), Coordinate(1, 1, 1)])
  assert sorted == [Coordinate(1, 1, 1), Coordinate(0, 0, 0)]
  with pytest.raises(FrozenInstanceError):
    sorted[0].lat = 0
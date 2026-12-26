"""
 write the tests for ``src/waypoint_utils.py`` in here.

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




def test_empty_waypoints(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "waypoints: []")
    assert parse_waypoints_file(path) == (None, [])



def test_missing_alt_raises(tmp_path):
    text = """
    waypoints:
      - {lat: 10, lon: 20}
    """
    path = write_to_tmp_waypoints_file(tmp_path, text)
    with pytest.raises(ValueError, match="missing key"):
        parse_waypoints_file(path)

def test_non_numeric_vals(tmp_path):
    text = """
    waypoints:
      - {lat: 10, lon: A, alt: 6}
    """
    path = write_to_tmp_waypoints_file(tmp_path, text)
    with pytest.raises(ValueError, match="non-numeric"):
        parse_waypoints_file(path)

def test_lat_out_range(tmp_path):
    text = """
    waypoints:
      - {lat: 100, lon: 5, alt: 6}
    """
    path = write_to_tmp_waypoints_file(tmp_path, text)
    with pytest.raises(ValueError, match="out of range"):
        parse_waypoints_file(path)


def test_long_out_range(tmp_path):
    text = """
    waypoints:
      - {lat: 70, lon: 200, alt: 6}
    """
    path = write_to_tmp_waypoints_file(tmp_path, text)
    with pytest.raises(ValueError, match="out of range"):
        parse_waypoints_file(path)

def test_not_a_mapping(tmp_path):
    text = "hello"
    path = write_to_tmp_waypoints_file(tmp_path, text)
    with pytest.raises(ValueError, match="expected a mapping"):
        parse_waypoints_file(path)

def test_broken_yaml(tmp_path):
    text = "{hai"
    path = write_to_tmp_waypoints_file(tmp_path, text)
    with pytest.raises(ValueError, match="invalid YAML"):
        parse_waypoints_file(path)


def test_missing_file(tmp_path):
    with pytest.raises(OSError):
        parse_waypoints_file(tmp_path / "nope.yaml")

def test_empty_file(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "")
    assert parse_waypoints_file(path) == (None, [])  



def test_coordinate_is_frozen(tmp_path):
    text = """
    waypoints:
      - {lat: 4, lon: 5, alt: 6}
    """
    path = write_to_tmp_waypoints_file(tmp_path, text)
    _home, waypoints = parse_waypoints_file(path)
    with pytest.raises(FrozenInstanceError):
        waypoints[0].lat = 9

def test_offset_north():
    east, north = east_north_coordinate_offset_m(0, 0, 1, 0)
    assert east == pytest.approx(0, abs=1)
    assert north == pytest.approx(111195, abs=1)



def test_offset_east():
    east, north = east_north_coordinate_offset_m(60, 0, 60, 1)
    assert east == pytest.approx(55597.5, abs=1)
    assert north == pytest.approx(0, abs=1)


def test_sort_no_waypoints():
    assert sort_clockwise_sweep([]) == []


def test_sort_one_waypoint():
    waypoint = Coordinate(10, 20, 6)
    assert sort_clockwise_sweep([waypoint]) == [waypoint]


def test_sort_clockwise_from_north():
    north = Coordinate(1, 0, 10)
    east = Coordinate(0, 1, 10)
    south = Coordinate(-1, 0, 10)
    west = Coordinate(0, -1, 10)
    result = sort_clockwise_sweep([west, south, north, east])
    assert result == [north, east, south, west]


def test_sort_starts_at_home_direction():
    north = Coordinate(1, 0, 10)
    east = Coordinate(0, 1, 10)
    south = Coordinate(-1, 0, 10)
    west = Coordinate(0, -1, 10)
    home = Coordinate(0, 5, 10)
    result = sort_clockwise_sweep([west, south, north, east], home)
    assert result == [east, south, west, north]

def test_sort_starts_at_home_center():
    north = Coordinate(1, 0, 10)
    east = Coordinate(0, 1, 10)
    south = Coordinate(-1, 0, 10)
    west = Coordinate(0, -1, 10)
    home = Coordinate(0, 0, 10)
    result = sort_clockwise_sweep([west, south, north, east], home)
    assert result == [north, east, south, west]

def test_sort_closer_first():
    near = Coordinate(1, 0, 10)
    far = Coordinate(2, 0, 10)
    south = Coordinate(-3, 0, 10)
    result = sort_clockwise_sweep([far, south, near])
    assert result == [near, far, south]

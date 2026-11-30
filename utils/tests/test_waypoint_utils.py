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



def test_parse_missing_lon(tmp_path):
    text = """
    waypoints:
      - {lat: 4, alt: 6}
    """
    path = write_to_tmp_waypoints_file(tmp_path, text)
    with pytest.raises(ValueError):
        parse_waypoints_file(path)

def test_parse_missing_lat(tmp_path):
    text = """
    waypoints:
      - {lon: 4, alt: 6}
    """
    path = write_to_tmp_waypoints_file(tmp_path, text)
    with pytest.raises(ValueError):
        parse_waypoints_file(path)

def test_parse_missing_alt(tmp_path):
    text = """
    waypoints:
      - {lon: 4, lat: 6}
    """
    path = write_to_tmp_waypoints_file(tmp_path, text)
    with pytest.raises(ValueError):
        parse_waypoints_file(path)

def test_parse_non_numeric_lat(tmp_path):
    text = """
    waypoints:
      - {lon: 4, lat: hello, alt: 4}
      """
    path = write_to_tmp_waypoints_file(tmp_path, text)
    with pytest.raises(ValueError):
        parse_waypoints_file(path)

def test_parse_latitude_out_of_range(tmp_path):
    text = """
    waypoints:
      - {lon: 4, lat: 91, alt: 3}
      """
    path = write_to_tmp_waypoints_file(tmp_path, text)
    with pytest.raises(ValueError, match="out of range"):
        parse_waypoints_file(path)

def test_parse_lat_too_low(tmp_path):
    text = """
    waypoints:
      - {lat: -91, lon: 4, alt: 3}
    """
    path = write_to_tmp_waypoints_file(tmp_path, text)
    with pytest.raises(ValueError, match="out of range"):
        parse_waypoints_file(path)


def test_parse_lon_too_high(tmp_path):
    text = """
    waypoints:
      - {lat: 4, lon: 181, alt: 3}
    """
    path = write_to_tmp_waypoints_file(tmp_path, text)
    with pytest.raises(ValueError, match="out of range"):
        parse_waypoints_file(path)

def test_parse_lon_too_low(tmp_path):
    text = """
    waypoints:
      - {lat: 4, lon: -181, alt: 3}
    """
    path = write_to_tmp_waypoints_file(tmp_path, text)
    with pytest.raises(ValueError, match="out of range"):
        parse_waypoints_file(path)

def test_parse_empty_file(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "")
    assert parse_waypoints_file(path) == (None, [])


def test_parse_empty_waypoints(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "waypoints: []")
    assert parse_waypoints_file(path) == (None, [])

@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[]", "expected a mapping"),
        ("waypoints: {lat: 4, lon: 5, alt: 6}", "must be a list"),
        ("waypoints: [123]", "must be a mapping"),
        ("waypoints: [", "invalid YAML"),
    ],
    ids=[
        "top-level-is-list",
        "waypoints-is-mapping",
        "waypoint-is-number",
        "invalid-yaml",
    ],
    )

def test_parse_bad_structure(tmp_path, text, message):
    path = write_to_tmp_waypoints_file(tmp_path, text)
    with pytest.raises(ValueError, match=message):
        parse_waypoints_file(path)


def test_parse_missing_file(tmp_path):
    path = tmp_path / "does_not_exist.yaml"
    with pytest.raises(OSError):
        parse_waypoints_file(path)

@pytest.mark.parametrize(
    ("coordinates", "expected"),
    [
        ((43, -80, 43, -80), (0, 0)),
        ((0, 0, 0.001, 0), (0, 111.19508)),
        ((60, 0, 60, 0.001), (55.59754, 0)),
    ],
    ids=["same-location", "north-at-equator", "east-at-latitude-60"],
)
def test_coordinate_offsets(coordinates, expected):
    result = east_north_coordinate_offset_m(*coordinates)
    assert result == pytest.approx(expected, abs=0.001)

def test_sort_clockwise_from_north():
    north = Coordinate(0.001, 0, 10)
    east = Coordinate(0, 0.001, 10)
    south = Coordinate(-0.001, 0, 10)
    west = Coordinate(0, -0.001, 10)

    points = [south, west, east, north]
    result = sort_clockwise_sweep(points)

    assert result == [north, east, south, west]

@pytest.mark.parametrize(
    "points",
    [[], [Coordinate(1, 2, 3)]],
    ids=["empty", "single-waypoint"],
)
def test_sort_small_inputs(points):
    assert sort_clockwise_sweep(points) == points

def test_sort_starts_from_home_direction():
    north = Coordinate(0.001, 0, 10)
    east = Coordinate(0, 0.001, 10)
    south = Coordinate(-0.001, 0, 10)
    west = Coordinate(0, -0.001, 10)
    home = Coordinate(0, 0.002, 10)

    result = sort_clockwise_sweep(
        [south, west, east, north], home=home
    )
    assert result == [east, south, west, north]


def test_sort_home_at_centroid_starts_from_north():
    north = Coordinate(0.001, 0, 10)
    east = Coordinate(0, 0.001, 10)
    south = Coordinate(-0.001, 0, 10)
    west = Coordinate(0, -0.001, 10)
    home = Coordinate(0, 0, 10)

    result = sort_clockwise_sweep(
        [south, west, east, north], home=home
    )
    assert result == [north, east, south, west]


def test_sort_same_direction_nearer_first():
    near_north = Coordinate(0.001, 0, 10)
    far_north = Coordinate(0.002, 0, 10)
    south = Coordinate(-0.003, 0, 10)
    east = Coordinate(0, 0.001, 10)
    west = Coordinate(0, -0.001, 10)

    result = sort_clockwise_sweep(
        [far_north, west, south, east, near_north]
    )
    assert result == [near_north, far_north, east, south, west]


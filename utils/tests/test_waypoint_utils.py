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



# Invalid input tests


@pytest.mark.parametrize(
    "text",
    [
        "[1, 2, 3]",
        "waypoints: invalid",
        "waypoints: [123]",
        "waypoints: [{lon: 2, alt: 3}]",
        "waypoints: [{lat: 1, alt: 3}]",
        "waypoints: [{lat: 1, lon: 2}]",
        "waypoints: [{lat: invalid, lon: 2, alt: 3}]",
        "waypoints: [{lat: 1, lon: 2, alt: null}]",
        "waypoints: [",
        "home: invalid",
    ],
)
def test_parse_invalid_data(tmp_path, text):
    path = write_to_tmp_waypoints_file(tmp_path, text)

    with pytest.raises(ValueError):
        parse_waypoints_file(path)


def test_missing_file(tmp_path):
    with pytest.raises(OSError):
        parse_waypoints_file(tmp_path / "missing.yaml")


# Coordinate validation tests

@pytest.mark.parametrize(
    ("lat", "lon"),
    [
        (91, 0),
        (-91, 0),
        (0, 181),
        (0, -181),
    ],
)
def test_out_of_range_coordinates(tmp_path, lat, lon):
    text = f"waypoints: [{{lat: {lat}, lon: {lon}, alt: 3}}]"
    path = write_to_tmp_waypoints_file(tmp_path, text)

    with pytest.raises(ValueError):
        parse_waypoints_file(path)


@pytest.mark.parametrize(
    ("lat", "lon"),
    [
        (90, 180),
        (-90, -180),
    ],
)
def test_valid_coordinate_boundaries(tmp_path, lat, lon):
    text = f"waypoints: [{{lat: {lat}, lon: {lon}, alt: 3}}]"
    path = write_to_tmp_waypoints_file(tmp_path, text)

    assert parse_waypoints_file(path) == (
        None,
        [Coordinate(lat, lon, 3)],
    )


# Empty input tests


@pytest.mark.parametrize("text", ["", "waypoints: []", "{}"])
def test_empty_file(tmp_path, text):
    path = write_to_tmp_waypoints_file(tmp_path, text)

    assert parse_waypoints_file(path) == (None, [])


def test_sort_empty_list():
    assert sort_clockwise_sweep([]) == []


def test_sort_single_coordinate():
    coordinate = Coordinate(1, 2, 3)

    assert sort_clockwise_sweep([coordinate]) == [coordinate]


# Coordinate offset tests


@pytest.mark.parametrize(
    ("coordinates", "expected"),
    [
        ((0, 0, 0, 0), (0, 0)),
        ((0, 0, 0, 1), (111195.08, 0)),
        ((0, 0, 1, 0), (0, 111195.08)),
        ((0, 0, -1, -1), (-111190.85, -111195.08)),
        ((60, 0, 60, 1), (55597.54, 0)),
        ((30, 0, 60, 1), (78626.80, 3335852.41)),
    ],
)
def test_coordinate_offset(coordinates, expected):
    result = east_north_coordinate_offset_m(*coordinates)

    assert result == pytest.approx(expected, abs=0.1)


# Ordering tests using synthetic coordinates


def test_clockwise_order():
    north = Coordinate(11, 20, 0)
    east = Coordinate(10, 21, 0)
    south = Coordinate(9, 20, 0)
    west = Coordinate(10, 19, 0)

    points = [south, west, north, east]

    assert sort_clockwise_sweep(points) == [
        north, east, south, west
    ]


def test_order_with_home():
    north = Coordinate(11, 20, 0)
    east = Coordinate(10, 21, 0)
    south = Coordinate(9, 20, 0)
    west = Coordinate(10, 19, 0)
    home = Coordinate(10, 22, 0)

    points = [south, north, west, east]

    assert sort_clockwise_sweep(points, home) == [
        east, south, west, north
    ]


def test_home_at_centroid():
    north = Coordinate(11, 20, 0)
    east = Coordinate(10, 21, 0)
    south = Coordinate(9, 20, 0)
    west = Coordinate(10, 19, 0)
    home = Coordinate(10, 20, 0)

    points = [west, south, east, north]

    assert sort_clockwise_sweep(points, home) == [
        north, east, south, west
    ]


def test_same_angle_closer_first():
    near = Coordinate(1, 0, 0)
    far = Coordinate(2, 0, 0)
    opposite = Coordinate(-3, 0, 0)

    points = [far, opposite, near]

    assert sort_clockwise_sweep(points) == [
        near, far, opposite
    ]


# Immutability test


def test_coordinate_is_frozen(tmp_path):
    text = "waypoints: [{lat: 1, lon: 2, alt: 3}]"
    path = write_to_tmp_waypoints_file(tmp_path, text)

    _, waypoints = parse_waypoints_file(path)

    with pytest.raises(FrozenInstanceError):
        waypoints[0].lat = 5




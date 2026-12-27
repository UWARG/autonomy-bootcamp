"""Tests for waypoint parsing, offsets and clockwise sweeps."""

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


@pytest.mark.parametrize("text", ["", "waypoints: []", "{}"])
def test_empty_lap(tmp_path, text):
    path = write_to_tmp_waypoints_file(tmp_path, text)
    assert parse_waypoints_file(path) == (None, [])


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        parse_waypoints_file(tmp_path / "missing.yaml")


@pytest.mark.parametrize(
    "text",
    [
        "waypoints: [",
        "[1, 2, 3]",
        "waypoints: {lat: 1, lon: 2, alt: 3}",
        "home: invalid",
        "waypoints: [42]",
        "waypoints: [{lon: 2, alt: 3}]",
        "waypoints: [{lat: 1, alt: 3}]",
        "waypoints: [{lat: 1, lon: 2}]",
        "waypoints: [{lat: north, lon: 2, alt: 3}]",
        "waypoints: [{lat: 1, lon: null, alt: 3}]",
        "waypoints: [{lat: 1, lon: 2, alt: high}]",
    ],
)
def test_invalid_yaml_or_structure(tmp_path, text):
    path = write_to_tmp_waypoints_file(tmp_path, text)
    with pytest.raises(ValueError):
        parse_waypoints_file(path)


@pytest.mark.parametrize("lat, lon", [(91, 0), (-91, 0), (0, 181), (0, -181)])
@pytest.mark.parametrize("field", ["home", "waypoints"])
def test_out_of_range(tmp_path, lat, lon, field):
    point = f"{{lat: {lat}, lon: {lon}, alt: 10}}"
    value = point if field == "home" else f"[{point}]"
    path = write_to_tmp_waypoints_file(tmp_path, f"{field}: {value}")
    with pytest.raises(ValueError):
        parse_waypoints_file(path)


@pytest.mark.parametrize("lat, lon", [(90, 180), (-90, -180)])
def test_inclusive_bounds(tmp_path, lat, lon):
    text = f'waypoints: [{{lat: "{lat}", lon: "{lon}", alt: "1.5"}}]'
    path = write_to_tmp_waypoints_file(tmp_path, text)
    assert parse_waypoints_file(path) == (None, [Coordinate(lat, lon, 1.5)])


def test_parsed_coordinate_is_frozen(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "waypoints: [{lat: 1, lon: 2, alt: 3}]")
    _, points = parse_waypoints_file(path)
    with pytest.raises(FrozenInstanceError):
        points[0].lat = 5


@pytest.mark.parametrize(
    "start, end, expected",
    [
        ((10, -5), (10, -5), (0, 0)),
        ((0, 0), (0, 1), (111195.080, 0)),
        # At a mean latitude of 60 degrees, longitude spans half the equatorial distance.
        ((59, 10), (61, 9), (-55597.540, 222390.160)),
        ((61, 9), (59, 10), (55597.540, -222390.160)),
    ],
)
def test_offset_metres(start, end, expected):
    assert east_north_coordinate_offset_m(*start, *end) == pytest.approx(expected, abs=0.001)


@pytest.mark.parametrize("points", [[], [Coordinate(1, 2, 3)]])
def test_short_sweep(points):
    assert sort_clockwise_sweep(points) == points


@pytest.mark.parametrize(
    "home, start",
    [
        (None, 0),
        (Coordinate(0, 0, 0), 0),
        (Coordinate(0, 2, 0), 1),
        (Coordinate(-1, 1, 0), 2),
    ],
)
def test_clockwise_sweep(home, start):
    north = Coordinate(1, 0, 10)
    east = Coordinate(0, 1, 10)
    south = Coordinate(-1, 0, 10)
    west = Coordinate(0, -1, 10)
    clockwise = [north, east, south, west]
    result = sort_clockwise_sweep([west, south, east, north], home)
    assert result == clockwise[start:] + clockwise[:start]


def test_same_bearing_nearest_first():
    # Balance the two northern points so the centroid is at the origin.
    far = Coordinate(2, 0, 10)
    near = Coordinate(1, 0, 10)
    south = Coordinate(-3, 0, 10)
    assert sort_clockwise_sweep([far, south, near]) == [near, far, south]

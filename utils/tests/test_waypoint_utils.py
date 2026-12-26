"""Tests for waypoint parsing, coordinate offsets, and clockwise ordering."""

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
    "text",
    ["[1, 2, 3]", "42", "not a mapping"],
    ids=["list", "number", "string"],
)
def test_parse_rejects_non_mapping(tmp_path, text):
    path = write_to_tmp_waypoints_file(tmp_path, text)
    with pytest.raises(ValueError):
        parse_waypoints_file(path)


@pytest.mark.parametrize(
    "text",
    [
        "waypoints: {lat: 1, lon: 2, alt: 3}",
        "waypoints: invalid",
        "waypoints: 42",
    ],
    ids=["mapping", "string", "number"],
)
def test_parse_rejects_non_list_waypoints(tmp_path, text):
    path = write_to_tmp_waypoints_file(tmp_path, text)
    with pytest.raises(ValueError):
        parse_waypoints_file(path)


@pytest.mark.parametrize("entry", ["42", "[1, 2, 3]", "null"])
def test_parse_rejects_non_mapping_waypoint(tmp_path, entry):
    path = write_to_tmp_waypoints_file(tmp_path, f"waypoints: [{entry}]")
    with pytest.raises(ValueError):
        parse_waypoints_file(path)


@pytest.mark.parametrize(
    "entry",
    ["{lon: 2, alt: 3}", "{lat: 1, alt: 3}", "{lat: 1, lon: 2}"],
    ids=["missing-lat", "missing-lon", "missing-alt"],
)
def test_parse_rejects_missing_keys(tmp_path, entry):
    path = write_to_tmp_waypoints_file(tmp_path, f"waypoints: [{entry}]")
    with pytest.raises(ValueError):
        parse_waypoints_file(path)


@pytest.mark.parametrize(
    "entry",
    [
        "{lat: invalid, lon: 2, alt: 3}",
        "{lat: 1, lon: invalid, alt: 3}",
        "{lat: 1, lon: 2, alt: invalid}",
        "{lat: null, lon: 2, alt: 3}",
    ],
    ids=["bad-lat", "bad-lon", "bad-alt", "null-lat"],
)
def test_parse_rejects_non_numeric_values(tmp_path, entry):
    path = write_to_tmp_waypoints_file(tmp_path, f"waypoints: [{entry}]")
    with pytest.raises(ValueError):
        parse_waypoints_file(path)


@pytest.mark.parametrize(
    "entry", ["42", "{lat: 1, lon: 2}", "{lat: 91, lon: 0, alt: 3}"]
)
def test_parse_rejects_invalid_home(tmp_path, entry):
    path = write_to_tmp_waypoints_file(tmp_path, f"home: {entry}\nwaypoints: []")
    with pytest.raises(ValueError):
        parse_waypoints_file(path)


def test_parse_rejects_invalid_yaml(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "waypoints: [")
    with pytest.raises(ValueError):
        parse_waypoints_file(path)


def test_parse_missing_file(tmp_path):
    with pytest.raises(OSError):
        parse_waypoints_file(tmp_path / "missing.yaml")


@pytest.mark.parametrize(
    ("lat", "lon"),
    [(90.01, 0), (-90.01, 0), (0, 180.01), (0, -180.01)],
    ids=["north", "south", "east", "west"],
)
def test_parse_rejects_out_of_range_coordinates(tmp_path, lat, lon):
    text = f"waypoints: [{{lat: {lat}, lon: {lon}, alt: 15}}]"
    path = write_to_tmp_waypoints_file(tmp_path, text)
    with pytest.raises(ValueError):
        parse_waypoints_file(path)


@pytest.mark.parametrize(
    ("lat", "lon"), [(90, 180), (-90, -180), (90, -180), (-90, 180)]
)
def test_parse_accepts_boundary_coordinates(tmp_path, lat, lon):
    text = f"waypoints: [{{lat: {lat}, lon: {lon}, alt: -5}}]"
    path = write_to_tmp_waypoints_file(tmp_path, text)
    assert parse_waypoints_file(path) == (None, [Coordinate(lat, lon, -5)])


def test_parse_converts_numeric_strings(tmp_path):
    text = 'waypoints: [{lat: "43.5", lon: "-80.5", alt: "15.25"}]'
    path = write_to_tmp_waypoints_file(tmp_path, text)
    _, waypoints = parse_waypoints_file(str(path))
    assert waypoints == [Coordinate(43.5, -80.5, 15.25)]
    assert isinstance(waypoints[0].lat, float)
    assert isinstance(waypoints[0].lon, float)
    assert isinstance(waypoints[0].alt, float)


@pytest.mark.parametrize(
    "text",
    ["", "# no waypoints\n", "{}", "waypoints: []", "waypoints: null"],
    ids=["empty", "comment-only", "empty-mapping", "empty-list", "null-list"],
)
def test_parse_empty_waypoints(tmp_path, text):
    path = write_to_tmp_waypoints_file(tmp_path, text)
    assert parse_waypoints_file(path) == (None, [])


def test_parse_home_without_waypoints(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "home: {lat: 1, lon: 2, alt: 3}")
    assert parse_waypoints_file(path) == (Coordinate(1, 2, 3), [])


def test_parse_returns_frozen_coordinates(tmp_path):
    path = write_to_tmp_waypoints_file(
        tmp_path,
        "home: {lat: 1, lon: 2, alt: 3}\nwaypoints: [{lat: 4, lon: 5, alt: 6}]",
    )
    home, waypoints = parse_waypoints_file(path)
    with pytest.raises(FrozenInstanceError):
        home.lat = 10
    with pytest.raises(FrozenInstanceError):
        waypoints[0].lon = 10
    with pytest.raises(FrozenInstanceError):
        waypoints[0].alt = 10


# One degree of latitude is approximately 111,195.08 meters. At latitude
# 60 degrees, one degree of longitude is half that distance.
@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        ((0, 0), (0, 0), (0, 0)),
        ((0, 0), (0, 1), (111195.08, 0)),
        ((0, 0), (0, -1), (-111195.08, 0)),
        ((0, 0), (1, 0), (0, 111195.08)),
        ((0, 0), (-1, 0), (0, -111195.08)),
        ((60, 10), (60, 11), (55597.54, 0)),
        ((50, 10), (70, 12), (111195.08, 2223901.60)),
        ((70, 12), (50, 10), (-111195.08, -2223901.60)),
        ((0, 0), (0.001, 0.002), (222.39016, 111.19508)),
    ],
    ids=[
        "same-point", "east", "west", "north", "south", "high-latitude",
        "diagonal", "reverse-diagonal", "small-offset",
    ],
)
def test_east_north_coordinate_offset_m(start, end, expected):
    assert east_north_coordinate_offset_m(*start, *end) == pytest.approx(
        expected, abs=0.01, rel=0
    )


@pytest.mark.parametrize("waypoints", [[], [Coordinate(1, 2, 3)]])
def test_sort_empty_or_single_waypoint(waypoints):
    result = sort_clockwise_sweep(waypoints)
    assert result == waypoints
    assert result is not waypoints


# Use a translated centroid to make sure sorting is relative to the lap,
# rather than the geographic origin or the home coordinate.
NORTH = Coordinate(44, -80, 10)
EAST = Coordinate(43, -79, 20)
SOUTH = Coordinate(42, -80, 30)
WEST = Coordinate(43, -81, 40)


def test_sort_clockwise_from_north():
    waypoints = [SOUTH, WEST, NORTH, EAST]
    assert sort_clockwise_sweep(waypoints) == [NORTH, EAST, SOUTH, WEST]
    assert waypoints == [SOUTH, WEST, NORTH, EAST]


@pytest.mark.parametrize(
    ("home", "expected"),
    [
        (Coordinate(43, -78, 0), [EAST, SOUTH, WEST, NORTH]),
        (Coordinate(41, -80, 0), [SOUTH, WEST, NORTH, EAST]),
        (Coordinate(43, -82, 0), [WEST, NORTH, EAST, SOUTH]),
        (Coordinate(44, -79, 0), [EAST, SOUTH, WEST, NORTH]),
        (Coordinate(44, -81, 0), [NORTH, EAST, SOUTH, WEST]),
    ],
    ids=["east-home", "south-home", "west-home", "northeast-home", "northwest-home"],
)
def test_sort_clockwise_from_home(home, expected):
    assert sort_clockwise_sweep([SOUTH, WEST, NORTH, EAST], home) == expected


def test_sort_home_at_centroid_starts_north():
    home = Coordinate(43, -80, 100)
    assert sort_clockwise_sweep([WEST, SOUTH, EAST, NORTH], home) == [
        NORTH, EAST, SOUTH, WEST
    ]


def test_sort_same_bearing_nearest_first():
    near = Coordinate(1, 0, 100)
    far = Coordinate(2, 0, 0)
    south = Coordinate(-3, 0, 10)
    east = Coordinate(0, 1, 10)
    west = Coordinate(0, -1, 10)
    assert sort_clockwise_sweep([far, west, south, near, east]) == [
        near, far, east, south, west
    ]

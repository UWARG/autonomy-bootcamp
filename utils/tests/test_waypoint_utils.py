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

import dataclasses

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


# ---------------------------------------------------------------------------
# Parsing: bad data
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "- {lat: 1, lon: 2, alt: 3}\n",
        "just a string\n",
    ],
    ids=["top-level-list", "top-level-string"],
)
def test_parse_waypoints_file_rejects_non_mapping_top_level(tmp_path, text):
    path = write_to_tmp_waypoints_file(tmp_path, text)
    with pytest.raises(ValueError):
        parse_waypoints_file(path)


@pytest.mark.parametrize(
    "waypoint",
    [
        "{lon: 2, alt: 3}",
        "{lat: 1, alt: 3}",
        "{lat: 1, lon: 2}",
    ],
    ids=["missing-lat", "missing-lon", "missing-alt"],
)
def test_parse_waypoints_file_rejects_missing_keys(tmp_path, waypoint):
    path = write_to_tmp_waypoints_file(tmp_path, f"waypoints:\n  - {waypoint}\n")
    with pytest.raises(ValueError):
        parse_waypoints_file(path)


@pytest.mark.parametrize(
    "waypoint",
    [
        "{lat: abc, lon: 2, alt: 3}",
        "{lat: 1, lon: [2], alt: 3}",
        "{lat: 1, lon: 2, alt: null}",
    ],
    ids=["text-lat", "list-lon", "null-alt"],
)
def test_parse_waypoints_file_rejects_non_numeric_values(tmp_path, waypoint):
    path = write_to_tmp_waypoints_file(tmp_path, f"waypoints:\n  - {waypoint}\n")
    with pytest.raises(ValueError):
        parse_waypoints_file(path)


def test_parse_waypoints_file_rejects_waypoint_that_is_not_a_mapping(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "waypoints:\n  - 42\n")
    with pytest.raises(ValueError):
        parse_waypoints_file(path)


def test_parse_waypoints_file_rejects_waypoints_that_is_not_a_list(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "waypoints: {lat: 1, lon: 2, alt: 3}\n")
    with pytest.raises(ValueError):
        parse_waypoints_file(path)


def test_parse_waypoints_file_rejects_bad_home(tmp_path):
    path = write_to_tmp_waypoints_file(
        tmp_path, "home: {lat: 1, lon: 2}\nwaypoints:\n  - {lat: 4, lon: 5, alt: 6}\n"
    )
    with pytest.raises(ValueError):
        parse_waypoints_file(path)


def test_parse_waypoints_file_rejects_invalid_yaml(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "waypoints: [unclosed\n")
    with pytest.raises(ValueError):
        parse_waypoints_file(path)


def test_parse_waypoints_file_missing_file_raises_os_error(tmp_path):
    with pytest.raises(OSError):
        parse_waypoints_file(tmp_path / "does_not_exist.yaml")


# ---------------------------------------------------------------------------
# Parsing: out of range
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "waypoint",
    [
        "{lat: 90.1, lon: 0, alt: 0}",
        "{lat: -90.1, lon: 0, alt: 0}",
        "{lat: 0, lon: 180.1, alt: 0}",
        "{lat: 0, lon: -180.1, alt: 0}",
    ],
    ids=["lat-too-high", "lat-too-low", "lon-too-high", "lon-too-low"],
)
def test_parse_waypoints_file_rejects_out_of_range(tmp_path, waypoint):
    path = write_to_tmp_waypoints_file(tmp_path, f"waypoints:\n  - {waypoint}\n")
    with pytest.raises(ValueError):
        parse_waypoints_file(path)


@pytest.mark.parametrize(
    "waypoint",
    [
        "{lat: 90, lon: 180, alt: 0}",
        "{lat: -90, lon: -180, alt: 0}",
    ],
    ids=["max-corner", "min-corner"],
)
def test_parse_waypoints_file_accepts_range_limits(tmp_path, waypoint):
    path = write_to_tmp_waypoints_file(tmp_path, f"waypoints:\n  - {waypoint}\n")
    _home, waypoints = parse_waypoints_file(path)
    assert len(waypoints) == 1


# ---------------------------------------------------------------------------
# Parsing: nothing to work with
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    ["", "# only a comment\n", "waypoints: []\n", "waypoints:\n"],
    ids=["empty-file", "only-comment", "empty-list", "waypoints-null"],
)
def test_parse_waypoints_file_empty_input_gives_no_waypoints(tmp_path, text):
    path = write_to_tmp_waypoints_file(tmp_path, text)
    assert parse_waypoints_file(path) == (None, [])


# ---------------------------------------------------------------------------
# Parsing: frozen Coordinate objects
# ---------------------------------------------------------------------------


def test_parsed_coordinates_are_frozen(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "waypoints:\n  - {lat: 4, lon: 5, alt: 6}\n")
    _home, waypoints = parse_waypoints_file(path)
    with pytest.raises(dataclasses.FrozenInstanceError):
        waypoints[0].lat = 10.0


# ---------------------------------------------------------------------------
# east_north_coordinate_offset_m
# ---------------------------------------------------------------------------

# One degree of latitude (or longitude at the equator) on a sphere of
# radius 6371008.8 m is 6371008.8 * pi / 180 = 111195.08 m.
ONE_DEGREE_M = 111195.08


def test_offset_one_degree_north():
    east, north = east_north_coordinate_offset_m(0.0, 0.0, 1.0, 0.0)
    assert east == pytest.approx(0.0, abs=1e-6)
    assert north == pytest.approx(ONE_DEGREE_M, abs=0.01)


def test_offset_one_degree_east_at_equator():
    east, north = east_north_coordinate_offset_m(0.0, 0.0, 0.0, 1.0)
    assert east == pytest.approx(ONE_DEGREE_M, abs=0.01)
    assert north == pytest.approx(0.0, abs=1e-6)


def test_offset_east_shrinks_with_latitude():
    # At 60 degrees north, cos(60) = 0.5, so a degree of longitude is half as long.
    east, north = east_north_coordinate_offset_m(60.0, 0.0, 60.0, 1.0)
    assert east == pytest.approx(ONE_DEGREE_M / 2, abs=0.01)
    assert north == pytest.approx(0.0, abs=1e-6)


def test_offset_south_west_is_negative():
    east, north = east_north_coordinate_offset_m(1.0, 1.0, 0.0, 0.0)
    assert east < 0
    assert north == pytest.approx(-ONE_DEGREE_M, abs=0.01)


# ---------------------------------------------------------------------------
# sort_clockwise_sweep
# ---------------------------------------------------------------------------

# Four points around a centroid at (0, 0).
NORTH = Coordinate(1.0, 0.0, 0.0)
EAST = Coordinate(0.0, 1.0, 0.0)
SOUTH = Coordinate(-1.0, 0.0, 0.0)
WEST = Coordinate(0.0, -1.0, 0.0)


@pytest.mark.parametrize("waypoints", [[], [NORTH]], ids=["zero", "one"])
def test_sort_clockwise_sweep_zero_or_one_waypoint(waypoints):
    assert sort_clockwise_sweep(waypoints) == waypoints


def test_sort_clockwise_sweep_no_home_starts_north_and_goes_clockwise():
    shuffled = [SOUTH, WEST, NORTH, EAST]
    assert sort_clockwise_sweep(shuffled) == [NORTH, EAST, SOUTH, WEST]


def test_sort_clockwise_sweep_starts_in_homes_direction():
    home = Coordinate(0.0, 5.0, 0.0)  # due east of the centroid
    shuffled = [SOUTH, WEST, NORTH, EAST]
    assert sort_clockwise_sweep(shuffled, home) == [EAST, SOUTH, WEST, NORTH]


def test_sort_clockwise_sweep_home_on_centroid_starts_north():
    home = Coordinate(0.0, 0.0, 0.0)  # right on top of the centroid
    shuffled = [SOUTH, WEST, NORTH, EAST]
    assert sort_clockwise_sweep(shuffled, home) == [NORTH, EAST, SOUTH, WEST]


def test_sort_clockwise_sweep_same_direction_closer_first():
    near_east = Coordinate(0.0, 1.0, 0.0)
    far_east = Coordinate(0.0, 2.0, 0.0)
    west = Coordinate(0.0, -3.0, 0.0)  # keeps the centroid at (0, 0)
    result = sort_clockwise_sweep([far_east, west, near_east])
    assert result == [near_east, far_east, west]

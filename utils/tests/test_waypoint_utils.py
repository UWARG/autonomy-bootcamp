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

def test_sort_clockwise_sweep_empty_list():
    assert sort_clockwise_sweep([]) == []

def test_sort_clockwise_sweep_one_coordinate():
    coordinate = [Coordinate(1, 2, 3)]
    assert sort_clockwise_sweep(coordinate) == coordinate

def test_sort_clockwise_sweep_dual_direction_closer_first():
    coordinates = [Coordinate(0,100,3), Coordinate(0,50,3), Coordinate(0,10,3)]
    assert sort_clockwise_sweep(coordinates) == [Coordinate(0,100,3), Coordinate(0,50,3), Coordinate(0,10,3)]

def test_sort_clockwise_sweep_no_home_start_north():
    coordinates = [
        Coordinate(60, 10, 1),
        Coordinate(-30, -10, 1),
        Coordinate(90, 30, 1) 
    ] # centroid (40, 10)
    sorted_coordinates = [
        Coordinate(60, 10, 1),
        Coordinate(90, 30, 1),
        Coordinate(-30, -10, 1)
    ] # calculated with math.atan2 cause my brain can't handle the imagining
    assert sort_clockwise_sweep(coordinates) == sorted_coordinates

def test_sort_clockwise_sweep_start_home():
    coordinates = [
        Coordinate(60, 10, 1),
        Coordinate(-30, -10, 1),
        Coordinate(90, 30, 1) 
    ] # centroid (40, 10)
    sorted_coordinates = [
        Coordinate(-30, -10, 1),
        Coordinate(60, 10, 1),
        Coordinate(90, 30, 1),
    ]
    home = Coordinate(10,20,0)
    assert sort_clockwise_sweep(coordinates, home) == sorted_coordinates

def test_sort_clockwise_sweep_home_on_centroid():
    coordinates = [
        Coordinate(60, 10, 1),
        Coordinate(-30, -10, 1),
        Coordinate(90, 30, 1) 
    ] # centroid (40, 10)
    sorted_coordinates = [
        Coordinate(60, 10, 1),
        Coordinate(90, 30, 1),
        Coordinate(-30, -10, 1)
    ]
    home = Coordinate(40, 10, 0)
    assert sort_clockwise_sweep(coordinates, home) == sorted_coordinates

def test_east_north_coordinate_offset_m():
    from_lat, from_lon, to_lat, to_lon = -10.0005, -20.0001, -10.0002, -20.0002
    result = [-10.950565901, 33.358524121]
    assert east_north_coordinate_offset_m(from_lat, from_lon, to_lat, to_lon) == pytest.approx(result)

@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        (
            """
            home: {lat: 100, lon: 2, alt: 3} 
            waypoints:
                - {lat: 4, lon: 5, alt: 6}
            """,
            "out of range",
        ),
        (
            """lat: 3 lat: 4""",
            "mapping values are not allowed here"
        ),
        (
            """guh""",
            "expected a mapping",
        ),
        (
            """home: {guh}""",
            "home is missing key\\(s\\)",
        ),
        (
            """waypoints: {lat: 1, lon: 2, alt: 3}""",
            "must be a list",
        ),
        (
            """waypoints: 
                - {lat: guh, lon: gah, alt: gulp}""",
            "non-numeric",
        ),
        (
            """waypoints: 
                - {lat: 10, lon: 100}""",
            "missing key\\(s\\) alt",
        ),
    ]
)

def test_parse_waypoints_file_format_and_content(tmp_path, entry, expected):
    path = write_to_tmp_waypoints_file(tmp_path, entry)
    with pytest.raises(ValueError, match=expected):
        parse_waypoints_file(path)

def test_parse_waypoints_file_empty(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "")
    assert parse_waypoints_file(path) == (None, [])

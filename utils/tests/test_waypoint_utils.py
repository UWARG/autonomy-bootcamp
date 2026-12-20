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

# Tests

def test_east_north():
    assert east_north_coordinate_offset_m(1,2,1,2) == pytest.approx((0,0))
    assert east_north_coordinate_offset_m(0,0,1,0) == pytest.approx((0,111195),abs=1)
    assert east_north_coordinate_offset_m(0,0,0,1) == pytest.approx((111195,0),abs=1)
    assert east_north_coordinate_offset_m(0,0,1,1) == pytest.approx((111190.8,111195),abs=1) 
    assert east_north_coordinate_offset_m(0,0,0,-1) == pytest.approx((-111195,0),abs=1)
    assert east_north_coordinate_offset_m(0,0,-1,0) == pytest.approx((0,-111195),abs=1)

def test_bad_data_lat(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "waypoints:\n - {lon: 5, alt: 6}")
    with pytest.raises(ValueError):
        parse_waypoints_file(path)

def test_bad_data_lon(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "waypoints:\n - {lat: 5, alt: 6}")
    with pytest.raises(ValueError):
        parse_waypoints_file(path)
    
def test_bad_data_alt(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "waypoints:\n - {lon: 6, lat: 5}")
    with pytest.raises(ValueError):
        parse_waypoints_file(path)

def test_bad_data_NaN(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "waypoints:\n - {lon: 6, lat: 5, alt: hello}")
    with pytest.raises(ValueError):
        parse_waypoints_file(path)

def test_bad_data_no_waypoint(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "[lon: 6, lat: 5, alt: 7]")
    with pytest.raises(ValueError):
        parse_waypoints_file(path)

def test_bad_data_no_format(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "waypoints:\n - {lon: 6, lat: 5, alt: 7")
    with pytest.raises(ValueError):
        parse_waypoints_file(path)

def test_bad_data_no_file(tmp_path):
    path = tmp_path / "waypoints.yaml"
    with pytest.raises(FileNotFoundError):
        parse_waypoints_file(path)

def test_bad_data_lon1(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "waypoints:\n - {lon: -181, lat: 3, alt: 7}")
    with pytest.raises(ValueError):
        parse_waypoints_file(path)

def test_bad_data_lon2(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "waypoints:\n - {lon: 181, lat: 3, alt: 7}")
    with pytest.raises(ValueError):
        parse_waypoints_file(path)

def test_bad_data_lat1(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "waypoints:\n - {lon: 3, lat: -91, alt: 7}")
    with pytest.raises(ValueError):
        parse_waypoints_file(path)

def test_bad_data_lat2(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "waypoints:\n - {lon: 3, lat: 91, alt: 7}")
    with pytest.raises(ValueError):
        parse_waypoints_file(path)

def test_edge1(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "waypoints:\n - {lon: 180, lat: 90, alt: 7}")
    assert parse_waypoints_file(path) == (None, [Coordinate(90, 180, 7)])

def test_edge2(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "waypoints:\n - {lon: -180, lat: -90, alt: 7}")
    assert parse_waypoints_file(path) == (None, [Coordinate(-90, -180, 7)])

def test_emptyfile(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "")
    assert parse_waypoints_file(path) == (None, [])

def test_emptylist(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "waypoints:\n []")
    assert parse_waypoints_file(path) == (None, [])

def test_sortempty():
    assert sort_clockwise_sweep([]) == []

def test_sortone():
    assert sort_clockwise_sweep([Coordinate(1,2,3)]) == [Coordinate(1,2,3)]

def test_frozen(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "waypoints:\n - {lat: 1, lon: 2, alt: 3}")
    _home, waypoint = parse_waypoints_file(path)
    with pytest.raises(AttributeError):
        waypoint[0].lat = 10

def test_no_home():
    north = Coordinate(1,0,0)
    east = Coordinate(0,1,0)
    south = Coordinate(-1,0,0)
    west = Coordinate(0,-1,0)
    assert sort_clockwise_sweep([east, south, west, north]) == [north, east, south, west]

def test_home():
    north = Coordinate(1,0,0)
    east = Coordinate(0,1,0)
    south = Coordinate(-1,0,0)
    west = Coordinate(0,-1,0)
    home = Coordinate(-2,0,0)
    assert sort_clockwise_sweep([east, south, west, north], home) == [south, west, north, east]

def test_homemid():
    north = Coordinate(1,0,0)
    east = Coordinate(0,1,0)
    south = Coordinate(-1,0,0)
    west = Coordinate(0,-1,0)
    home = Coordinate(0,0,0)
    assert sort_clockwise_sweep([east, south, west, north], home) == [north, east, south, west]

def test_samelong():
    north1 = Coordinate(1,0,0)
    north2 = Coordinate(2,0,0)
    south = Coordinate(-3,0,0)
    assert sort_clockwise_sweep([south, north2, north1]) == [north1, north2, south]
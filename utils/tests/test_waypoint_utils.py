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

def test_not_mapping(tmp_path):
  path = write_to_tmp_waypoints_file(tmp_path, "hi")
  with pytest.raises(ValueError):
    parse_waypoints_file(path)

def test_waypoints_missing_alt(tmp_path):
  path = write_to_tmp_waypoints_file(tmp_path, "waypoints: [{lat: 0, lon: 0}]")
  with pytest.raises(ValueError):
    parse_waypoints_file(path)

def test_waypoints_missing_lon(tmp_path):
  path = write_to_tmp_waypoints_file(tmp_path, "waypoints: [{lat: 0, alt: 0}]")
  with pytest.raises(ValueError):
    parse_waypoints_file(path)

def test_waypoints_missing_lat(tmp_path):
  path = write_to_tmp_waypoints_file(tmp_path, "waypoints: [{lon: 0, alt: 0}]")
  with pytest.raises(ValueError):
    parse_waypoints_file(path)

def test_empty_waypoints(tmp_path):
  path = write_to_tmp_waypoints_file(tmp_path, "waypoints: []")
  assert parse_waypoints_file(path) == (None, [])

def test_non_numerical_alt(tmp_path):
  path = write_to_tmp_waypoints_file(tmp_path, "waypoints: [{lat: 0, lon: 0, alt: a}]")
  with pytest.raises(ValueError):
    parse_waypoints_file(path)

def test_non_numerical_lat(tmp_path):
  path = write_to_tmp_waypoints_file(tmp_path, "waypoints: [{lat: a, lon: 0, alt: 0}]")
  with pytest.raises(ValueError):
    parse_waypoints_file(path) 

def test_non_numerical_lon(tmp_path):
  path = write_to_tmp_waypoints_file(tmp_path, "waypoints: [{lat: 0, lon: a, alt: 0}]")
  with pytest.raises(ValueError):
    parse_waypoints_file(path) 

def test_invalid_yaml(tmp_path):
  path = write_to_tmp_waypoints_file(tmp_path, "{h")
  with pytest.raises(ValueError):
    parse_waypoints_file(path)

def test_empty_file(tmp_path):
  path = write_to_tmp_waypoints_file(tmp_path, "")
  assert parse_waypoints_file(path) == (None, [])

def test_out_of_range_lat(tmp_path):
  path = write_to_tmp_waypoints_file(tmp_path, "waypoints: [{lat: -91, lon: 0, alt: 0}]")
  with pytest.raises(ValueError):
    parse_waypoints_file(path) 

def test_out_of_range_lon(tmp_path):
  path = write_to_tmp_waypoints_file(tmp_path, "waypoints: [{lat: 0, lon: 500, alt: 0}]")
  with pytest.raises(ValueError):
    parse_waypoints_file(path) 

def test_nonexistent_file(tmp_path):
  path = tmp_path / "hi.yaml"
  with pytest.raises(FileNotFoundError):
    parse_waypoints_file(path)

def test_sort_empty():
  assert sort_clockwise_sweep([]) == []

n = Coordinate(1, 0, 0)
e = Coordinate(0, 1, 0)
s = Coordinate(-1, 0, 0)
s_far = Coordinate(-2, 0, 0)
w = Coordinate(0, -1, 0)

def test_sort_one():
  assert sort_clockwise_sweep([n]) == [n]

def test_sort():
  assert sort_clockwise_sweep([e, n, w, s]) == [n, e, s, w]

def test_far():
  assert sort_clockwise_sweep([s_far, e, n, w, s]) == [n, e, s, s_far, w]

def test_sort_home():
  home = w
  assert sort_clockwise_sweep([e, n, w, s], home=home) == [w, n, e, s]

def test_offset():
  east, north = east_north_coordinate_offset_m(0.0, 0.0, 1.0, 0.0)
  assert (east, north) == pytest.approx((0.0, 111195.0802335329))

  east, north = east_north_coordinate_offset_m(60.0, 10.0, 60.0, 9.0)
  assert (east, north) == pytest.approx((-55597.54011676647, 0.0))

def test_frozen(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, "waypoints: [{lat: 0, lon: 0, alt: 0}]")
    _, waypoints = parse_waypoints_file(path)
    with pytest.raises(AttributeError):
        waypoints[0].alt = 1
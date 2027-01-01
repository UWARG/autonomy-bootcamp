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

#Bad Data

def test_parse_waypoints_file_no_mapping(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, 
      """
      - 1
      - 2
      - 3 
      """)
    with pytest.raises(ValueError):
      parse_waypoints_file(path)

def test_parse_waypoints_file_no_lat(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, 
      """
      # a lap

      home: {lat: 1, lon: 2, alt: 3}

      waypoints:
        # first leg
        - {lon: 5, alt: 6}
      """)
    with pytest.raises(ValueError):
      parse_waypoints_file(path)

def test_parse_waypoints_file_no_lon(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, 
      """
      # a lap

      home: {lat: 1, lon: 2, alt: 3}

      waypoints:
        # first leg
        - {lat: 5, alt: 6}
      """)
    with pytest.raises(ValueError):
      parse_waypoints_file(path)

def test_parse_waypoints_file_no_alt(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, 
      """
      # a lap

      home: {lat: 1, lon: 2, alt: 3}

      waypoints:
        # first leg
        - {lat: 5, lon: 6}
      """)
    with pytest.raises(ValueError):
      parse_waypoints_file(path)

@pytest.mark.parametrize(
    "text",
    [
        "waypoints:\n  - {lat: hello, lon: 5, alt: 6}",
        "waypoints:\n  - {lat: 4, lon: hello, alt: 6}",
        "waypoints:\n  - {lat: 4, lon: 5, alt: hello}",
    ]
)

def test_parse_waypoints_file_no_num(tmp_path, text):
    path = write_to_tmp_waypoints_file(tmp_path, text)

    with pytest.raises(ValueError):
        parse_waypoints_file(path)

def test_parse_waypoints_file_no_yaml(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, 
      """
      # a lap

      home: {lat: 1, lon: 2, alt: 3}

      waypoints:
        # first leg
        - {lat: 5, lon: 6
      """)
    
    with pytest.raises(ValueError):
      parse_waypoints_file(path)

def test_parse_waypoints_file_no_file(tmp_path):
    path = tmp_path / "missing.yaml"

    with pytest.raises(FileNotFoundError):
        parse_waypoints_file(path)

#Out of Range

@pytest.mark.parametrize(
    "text",
    [
        "waypoints:\n  - {lat: -100, lon: 5, alt: 6}",
        "waypoints:\n  - {lat: 100, lon: 5, alt: 6}",
        "waypoints:\n  - {lat: 4, lon: -195, alt: 6}",
        "waypoints:\n  - {lat: 4, lon: 195, alt: 6}"
    ]
)

def test_parse_waypoints_file_out_range(tmp_path, text):
    path = write_to_tmp_waypoints_file(tmp_path, text)

    with pytest.raises(ValueError):
        parse_waypoints_file(path)

#nothing to work with

def test_parse_waypoints_file_empty_yaml(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, 
      """
      """)
    
    assert parse_waypoints_file(path) == (None, [])

def test_parse_waypoints_file_empty_waypoints(tmp_path):
    path = write_to_tmp_waypoints_file(tmp_path, 
      """
       # a lap
      
            home: {lat: 1, lon: 2, alt: 3}
      
            waypoints:  []
      """)
    
    assert parse_waypoints_file(path) == (Coordinate(1, 2, 3), [])

def test_sort_clockwise_sweep_no_waypoints():
    assert sort_clockwise_sweep([]) == []


def test_sort_clockwise_sweep_one_waypoint():
    assert sort_clockwise_sweep([Coordinate(1, 2, 3)]) == [Coordinate(1, 2, 3)]

def test_east_north_coordinate_offset_m():
    result = east_north_coordinate_offset_m(1, 2, 3, 4)

    assert result == pytest.approx(
        (222254.6863900903, 222390.1604670658), abs=0.01)

#ordering

def test_sort_clockwise_sweep_no_home():
    waypoints = [
        Coordinate(-1, 0, 0),  # start south
        Coordinate(0, -1, 0), # start ewst
        Coordinate(1, 0, 0),  # start north
        Coordinate(0, 1, 0),  # start east
    ]

    result = sort_clockwise_sweep(waypoints)

    assert result == [
        Coordinate(1, 0, 0),  # end north
        Coordinate(0, 1, 0),  # end east
        Coordinate(-1, 0, 0), # end south
        Coordinate(0, -1, 0), # end west
    ]

def test_sort_clockwise_sweep_home():
    home = Coordinate(-1, 0, 0)  # start south
    
    waypoints = [
        Coordinate(-1, 0, 0),  # start south
        Coordinate(0, -1, 0), # start ewst
        Coordinate(1, 0, 0),  # start north
        Coordinate(0, 1, 0),  # start east
    ]

    result = sort_clockwise_sweep(waypoints, home)

    assert result == [
        Coordinate(-1, 0, 0),  # end south
        Coordinate(0, -1, 0),  # end west
        Coordinate(1, 0, 0), # end north
        Coordinate(0, 1, 0), # end east
    ]

def test_sort_clockwise_sweep_home_at_centroid():
    home = Coordinate(0, 0, 0)

    waypoints = [
        Coordinate(-1, 0, 0),  # South
        Coordinate(0, -1, 0),  # West
        Coordinate(1, 0, 0),   # North
        Coordinate(0, 1, 0),   # East
    ]

    result = sort_clockwise_sweep(waypoints, home)

    assert result == [
        Coordinate(1, 0, 0),   # North
        Coordinate(0, 1, 0),   # East
        Coordinate(-1, 0, 0),  # South
        Coordinate(0, -1, 0),  # West
    ]

def test_sort_clockwise_sweep_closest_first():
    waypoints = [
        Coordinate(2, 0, 0),   # far
        Coordinate(-3, 0, 0),  # south
        Coordinate(1, 0, 0),   # close
    ]

    result = sort_clockwise_sweep(waypoints)

    assert result == [
        Coordinate(1, 0, 0),
        Coordinate(2, 0, 0),
        Coordinate(-3, 0, 0),
    ]

def test_coordinate_is_frozen():
    coordinate = Coordinate(1, 2, 3)

    with pytest.raises(AttributeError):
        coordinate.lat = 5
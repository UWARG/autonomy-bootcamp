"""
The perception sweep: YOU put this together. Details in the function below.

No new behavior classes. You arrange existing ones under a composite. Make
``tests/test_perception.py`` pass:

    warg run airside test
"""

from __future__ import annotations

from collections.abc import Callable

import py_trees


def create_perception_sweep(
    waypoint_count: int,
    fly_factory: Callable[[int], py_trees.behaviour.Behaviour],
    capture_factory: Callable[[int], py_trees.behaviour.Behaviour],
) -> py_trees.behaviour.Behaviour:
    """
    Builds the part of the tree that visits every waypoint in order.

    For each waypoint ``i`` from ``0`` to ``waypoint_count - 1``, the drone
    first flies there (that's the behavior ``fly_factory(i)`` gives you) and
    then takes a picture (that's ``capture_factory(i)``), in exactly this
    order:

        fly(0), capture(0), fly(1), capture(1), ..., fly(n-1), capture(n-1)

    What it has to do (``tests/test_perception.py`` checks all of this):

    - Children run in exactly the order above. A capture never runs before
      its fly succeeds, and waypoint ``i + 1`` never starts before waypoint
      ``i`` is completely finished.
    - If any child returns FAILURE, the whole thing returns FAILURE, and the
      mission gives up on the sweep and goes to land.
    - It returns SUCCESS only once *every* waypoint has been flown to and
      captured, in order.
    - A child that already succeeded must not run again on a later tick.
      Look at the ``memory`` argument on py_trees composites for this. If a
      finished capture ran again it would send the same picture out twice.

    You get the two factories handed to you rather than making the behaviors
    yourself, so this same code works with the real flying and capturing
    behaviors in the container and with fake ones in the tests.

    Args:
        waypoint_count: How many waypoints to visit.
        fly_factory: Call it with a waypoint index, get back the behavior
            that flies there.
        capture_factory: Call it with a waypoint index, get back the
            behavior that takes the picture there.

    Returns:
        The behavior at the top of the sweep.
    """
    children: list[py_trees.behaviour.Behaviour] = []
    for index in range(waypoint_count):
        children.append(fly_factory(index))
        children.append(capture_factory(index))

    # memory=True: pick up where we left off on the next tick, so a fly or
    # capture that already succeeded never runs again.
    return py_trees.composites.Sequence(
        name="PerceptionSweep", memory=True, children=children
    )

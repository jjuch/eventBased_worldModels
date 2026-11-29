import pytest
from pydantic import ValidationError

from ball_simulator.rendering.config import EnvironmentRenderConfig, RoomRandomisationConfig
from ball_simulator.rendering.room_appearance import FLOOR, ROOM_WALLS, draw_room_appearance


def test_appearance_is_reproducible_and_differs_between_trajectories():
    config = RoomRandomisationConfig(seed=3)
    first = draw_room_appearance(config, "00000013")
    assert first == draw_room_appearance(config, 13)
    assert first != draw_room_appearance(config, "00000014")
    assert first != draw_room_appearance(RoomRandomisationConfig(seed=4), 13)
    assert set(first["walls"]) == set(ROOM_WALLS)


def test_appearance_respects_ranges_and_never_opens_the_floor():
    config = RoomRandomisationConfig(open_wall_probability=1.0, checker_size=(0.2, 0.3))
    for trajectory in range(20):
        appearance = draw_room_appearance(config, trajectory)
        assert not appearance["walls"][FLOOR]["open"]
        assert all(wall["open"] for name, wall in appearance["walls"].items() if name != FLOOR)
        for wall in appearance["walls"].values():
            assert 0.2 <= wall["checker_size"] <= 0.3
            assert all(0.0 <= channel <= 1.0 for channel in wall["colour"])
        assert 0.0 <= appearance["world_strength"] <= 0.25


def test_randomisation_needs_the_room_and_ordered_ranges():
    with pytest.raises(ValidationError, match="enclosure"):
        EnvironmentRenderConfig(randomisation=RoomRandomisationConfig())
    with pytest.raises(ValidationError, match="lower bound"):
        RoomRandomisationConfig(checker_size=(0.5, 0.1))
    assert EnvironmentRenderConfig(enclosure=True, randomisation={}).randomisation is not None

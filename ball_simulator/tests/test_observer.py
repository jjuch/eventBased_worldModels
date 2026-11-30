import torch

from ball_world_model.geometry.se3 import compose
from ball_world_model.models.observer import SE3Observer, SE3ObserverConfig


def _small_observer() -> SE3Observer:
    return SE3Observer(
        SE3ObserverConfig(
            feature_channels=32,
            descriptor_dim=64,
            motion_dim=32,
            scene_dim=32,
            keypoints=4,
            keypoint_dim=8,
        )
    )


def test_observer_output_shapes():
    model = _small_observer()
    images = torch.randn(2, 6, 3, 64, 64)
    time = torch.arange(6).float().mul(0.01).expand(2, -1)
    output = model(images, time)

    assert output.object_in_camera.position.shape == (2, 6, 3)
    assert output.object_in_camera.rotation.shape == (2, 6, 3, 3)
    for body in (output.object, output.camera):
        assert body.frame_poses.position.shape == (2, 6, 3)
        assert body.interval_twists.linear.shape == (2, 5, 3)
        assert body.interval_accelerations.angular.shape == (2, 5, 3)
        assert body.current.twist.angular.shape == (2, 3)
    assert output.gravity.shape == (2, 3)
    assert output.interval_dt.shape == (2, 5)

    rotation = output.object_in_camera.rotation
    assert torch.allclose(
        rotation.transpose(-1, -2) @ rotation, torch.eye(3).expand_as(rotation), atol=1e-5
    )


def test_camera_is_identity_at_the_anchor_and_object_pose_is_derived():
    model = _small_observer().eval()
    output = model(torch.randn(2, 5, 3, 64, 64))
    camera = output.camera.frame_poses
    assert torch.equal(camera.position[:, -1], torch.zeros(2, 3))
    assert torch.equal(camera.rotation[:, -1], torch.eye(3).expand(2, 3, 3))
    expected = compose(
        camera.position,
        camera.rotation,
        output.object_in_camera.position,
        output.object_in_camera.rotation,
    )
    assert torch.allclose(output.object.frame_poses.position, expected[0])
    assert torch.allclose(output.object.frame_poses.rotation, expected[1])


def test_current_twist_extrapolates_last_interval_by_half_a_step():
    model = _small_observer().eval()
    output = model(torch.randn(1, 5, 3, 64, 64))
    for body in (output.object, output.camera):
        half_step = 0.5 * output.interval_dt[:, -1:]
        expected = (
            body.interval_twists.linear[:, -1]
            + half_step * body.interval_accelerations.linear[:, -1]
        )
        assert torch.allclose(body.current.twist.linear, expected)


def test_every_interval_has_its_own_estimate():
    """The temporal mixers must not collapse the window to one shared twist."""
    torch.manual_seed(0)
    model = _small_observer().eval()
    output = model(torch.randn(1, 8, 3, 64, 64))
    assert output.object.interval_twists.linear.std(dim=1).max() > 0
    assert output.camera.interval_twists.linear.std(dim=1).max() > 0


def test_channel_normalisation_keeps_features_local():
    """With per-pixel normalisation, changing a distant image region leaves features unchanged.

    The backbone's receptive field is 91 px; pixels 200 px away must not matter. GroupNorm,
    with whole-image statistics, fails this.
    """
    from ball_world_model.models.frame_encoder import CoordinateAwareFrameEncoder

    torch.manual_seed(0)
    images = torch.randn(1, 1, 3, 256, 256)
    changed = images.clone()
    changed[..., :, :48] = -3.0  # a dark band at the left edge
    for normalisation, should_match in (("channel", True), ("group", False)):
        encoder = CoordinateAwareFrameEncoder(16, normalisation).eval()
        with torch.no_grad():
            right = encoder(images)[..., -4:]  # last 4 cells = rightmost 64 px
            right_changed = encoder(changed)[..., -4:]
        assert torch.allclose(right, right_changed, atol=1e-5) == should_match


def _small_glimpse_observer() -> SE3Observer:
    return SE3Observer(
        SE3ObserverConfig(
            feature_channels=32,
            descriptor_dim=64,
            motion_dim=32,
            scene_dim=32,
            keypoints=4,
            keypoint_dim=8,
            normalisation="channel",
            object_readout="glimpse",
            glimpse_px=24,
        )
    )


def test_glimpse_crop_is_centred_on_the_located_pixel():
    from ball_world_model.models.glimpse import ObjectGlimpse

    glimpse = ObjectGlimpse(16, 4, 8, 32, glimpse_px=9)
    image = torch.arange(32 * 32, dtype=torch.float32).reshape(1, 1, 32, 32).expand(1, 3, -1, -1)
    column, row = 10, 20
    centre = torch.tensor([[-1 + 2 * column / 31, -1 + 2 * row / 31]])
    crops, grid = glimpse.crop(image, centre)
    assert crops.shape == (1, 3, 9, 9)
    assert torch.allclose(crops[0, 0, 4, 4], image[0, 0, row, column])
    assert torch.allclose(crops[0, 0, 4, 5], image[0, 0, row, column + 1])  # x right
    assert torch.allclose(crops[0, 0, 5, 4], image[0, 0, row + 1, column])  # y down
    assert torch.allclose(grid[0, 4, 4], centre[0])


def test_glimpse_observer_output_shapes_and_derived_object_pose():
    model = _small_glimpse_observer().eval()
    output = model(torch.randn(2, 5, 3, 64, 64))
    assert output.object_in_camera.position.shape == (2, 5, 3)
    assert output.object.interval_twists.linear.shape == (2, 4, 3)
    assert output.keypoint_coordinates.shape == (2, 5, 4, 2)
    expected = compose(
        output.camera.frame_poses.position,
        output.camera.frame_poses.rotation,
        output.object_in_camera.position,
        output.object_in_camera.rotation,
    )
    assert torch.allclose(output.object.frame_poses.position, expected[0])


def test_glimpse_object_pose_ignores_pixels_outside_the_crop(monkeypatch):
    """With the object located, background outside the crop cannot change the object pose."""
    torch.manual_seed(0)
    model = _small_glimpse_observer().eval()
    images = torch.randn(1, 4, 3, 96, 96)
    changed = images.clone()
    changed[..., :, :30] = -3.0  # dark band, far from the crop around the image centre

    def fixed_centre(maps):
        batch, time, _, height, width = maps.shape
        return torch.zeros(batch, time, 2), torch.full((batch, time, height, width), 1.0)

    monkeypatch.setattr(model.glimpse, "locate", fixed_centre)
    with torch.no_grad():
        first, second = model(images), model(changed)
    assert torch.allclose(
        first.object_in_camera.position, second.object_in_camera.position, atol=1e-5
    )
    assert torch.allclose(
        first.object_in_camera.rotation, second.object_in_camera.rotation, atol=1e-5
    )


def test_glimpse_locator_learns_only_from_its_own_target():
    """The pose must not pull on the locator (it would use the centre as a free bias and move
    the crop off the object); the locator heatmap loss must reach it."""
    from ball_world_model.training.losses import locator_loss

    model = _small_glimpse_observer()
    output = model(torch.randn(1, 4, 3, 64, 64))
    output.object_in_camera.position.sum().backward(retain_graph=True)
    assert model.glimpse.locator.weight.grad is None or not model.glimpse.locator.weight.grad.any()
    locator_loss(output.object_locator_weights, torch.zeros(1, 4, 2)).backward()
    assert model.glimpse.locator.weight.grad.abs().sum() > 0

import torch

from ball_world_model.evaluation.attention import _differences, attention_figure
from ball_world_model.models.observer import SE3Observer, SE3ObserverConfig


def _model(readout: str) -> SE3Observer:
    return SE3Observer(
        SE3ObserverConfig(
            feature_channels=16, descriptor_dim=32, motion_dim=16, scene_dim=16, keypoints=3,
            keypoint_dim=4, normalisation="channel", object_readout=readout, glimpse_px=24,
        )
    ).eval()


def test_attention_figures_for_both_read_outs(tmp_path):
    window = torch.randn(4, 3, 64, 64)
    for readout in ("image", "glimpse"):
        path = tmp_path / f"{readout}.png"
        attention_figure(path, _model(readout), window, "imagenet", torch.zeros(2), readout)
        assert path.stat().st_size > 0


def test_identical_predictions_differ_by_nothing():
    model = _model("glimpse")
    with torch.no_grad():
        prediction = model(torch.randn(2, 4, 3, 64, 64))
    quantities = {
        "object_in_camera_position": prediction.object_in_camera.position,
        "object_in_camera_rotation": prediction.object_in_camera.rotation,
        "object_linear_velocity": prediction.object.interval_twists.linear,
        "object_angular_velocity": prediction.object.interval_twists.angular,
        "camera_position": prediction.camera.frame_poses.position,
        "gravity": prediction.gravity,
    }
    for name, value in _differences(quantities, quantities).items():
        assert torch.all(value < 1e-3), name

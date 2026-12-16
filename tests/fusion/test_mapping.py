import cv2
import numpy as np

from parking.fusion.mapping import find_duplicate_spaces, group_pairs, shared_names

# 바닥 좌표의 칸 6개(가로 한 줄). 카메라 A는 그대로, 카메라 B는 비스듬히 본다.
WORLD = [[[0.05 + 0.15 * k, 0.3], [0.17 + 0.15 * k, 0.3], [0.17 + 0.15 * k, 0.7], [0.05 + 0.15 * k, 0.7]]
         for k in range(6)]
TILT = cv2.getPerspectiveTransform(
    np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]),
    np.float32([[0.1, 0.2], [0.9, 0.1], [0.95, 0.9], [0.05, 0.8]]),
)


def _view(matrix, names, order):
    spaces = []
    for k in order:
        points = cv2.perspectiveTransform(np.float32(WORLD[k]).reshape(-1, 1, 2), matrix).reshape(-1, 2)
        spaces.append({"space_id": names[k], "points": points.tolist()})
    return spaces


def test_group_pairs_keeps_one_space_per_camera():
    # (0,0)-(1,0) 이 먼저 묶이면 (0,1)-(1,0) 은 카메라 0 칸이 둘이 되므로 버린다.
    groups = group_pairs([2, 1], [(0.9, (0, 0), (1, 0)), (0.8, (0, 1), (1, 0))])
    assert groups == [[(0, 0), (1, 0)]]


def test_shared_names_prefers_name_already_shared():
    layouts = [
        [{"space_id": "A-7"}, {"space_id": "1-2"}],
        [{"space_id": "A-7"}, {"space_id": "2-2"}],
        [{"space_id": "3-1"}],
    ]
    renames = shared_names(layouts, [[(0, 0), (1, 0), (2, 0)], [(0, 1), (1, 1)]])
    assert renames == {(2, 0): "A-7", (1, 1): "1-2"}


def test_seeded_match_names_neighbors_from_one_shared_space():
    names_a = {k: f"1-{k + 1}" for k in range(6)}
    names_b = {k: f"2-{k + 1}" for k in range(6)}
    names_b[0] = "1-1"  # 사람이 같은 칸 하나만 맞춰 둠
    first = _view(np.eye(3), names_a, range(6))
    second = _view(TILT, names_b, [3, 0, 5, 1, 4])  # 순서가 다르고 한 칸(2)은 안 보임
    image = np.zeros((10, 10, 3), np.uint8)

    result = find_duplicate_spaces([image, image], [first, second], use_features=False)

    assert result.seeded_pairs == 1
    renamed = {second[i]["space_id"]: name for (camera, i), name in result.renames.items() if camera == 1}
    assert renamed == {"2-2": "1-2", "2-4": "1-4", "2-5": "1-5", "2-6": "1-6"}


def test_no_seed_and_no_features_changes_nothing():
    first = _view(np.eye(3), {k: f"1-{k + 1}" for k in range(6)}, range(6))
    second = _view(TILT, {k: f"2-{k + 1}" for k in range(6)}, range(6))
    image = np.zeros((10, 10, 3), np.uint8)
    result = find_duplicate_spaces([image, image], [first, second], use_features=False)
    assert result.renames == {}


def _project(world_xy, calibration, size):
    """바닥 좌표 → 정규화 화면 좌표 (mapping._ground_view 의 역)."""
    width, height = size
    origin = calibration["location"]
    forward = calibration["look_at"] - origin
    forward = forward / np.linalg.norm(forward)
    right = np.cross([0, 0, 1], forward)
    right = right / np.linalg.norm(right)
    axes = np.stack((right, -np.cross(forward, right), forward))
    focal = width / (2 * np.tan(np.deg2rad(calibration["fov"] / 2)))
    points = np.column_stack((world_xy, np.full(len(world_xy), calibration["ground_z"])))
    local = (points - origin) @ axes.T
    pixels = focal * local[:, :2] / local[:, 2:] + np.array([width, height]) / 2
    return (pixels / [width, height]).tolist()


def test_calibrated_cameras_match_same_ground_bays(tmp_path):
    import json

    from parking.fusion.mapping import camera_calibration

    cameras = [
        {"name": "CAM01", "location": [-10, -10, 8], "look_at": [5, 2, 0]},
        {"name": "CAM02", "location": [20, -12, 8], "look_at": [5, 2, 0]},
    ]
    (tmp_path / "session.json").write_text(json.dumps({
        "horizontal_fov": 80, "ground_z": 0.0, "cameras": cameras,
        "videos": {"CAM01": "a1.mp4", "CAM02": "a2.mp4"},
    }))
    calibs = [camera_calibration(tmp_path / "a1.mp4"), camera_calibration(tmp_path / "a2.mp4")]
    assert calibs[0]["world"] == calibs[1]["world"]
    assert camera_calibration(tmp_path / "other.mp4") is None

    size = (1280, 720)
    bays = [np.array([[x, 0], [x + 2.6, 0], [x + 2.6, 5], [x, 5]]) for x in np.arange(0, 13, 2.8)]
    first = [{"space_id": f"1-{k + 1}", "points": _project(b, calibs[0], size)} for k, b in enumerate(bays)]
    order = [3, 0, 4, 2, 1]
    second = [{"space_id": f"2-{n + 1}", "points": _project(bays[k], calibs[1], size)} for n, k in enumerate(order)]
    image = np.zeros((size[1], size[0], 3), np.uint8)

    result = find_duplicate_spaces([image, image], [first, second], calibrations=calibs, use_features=False)

    assert result.calibrated_pairs == 1
    expected = {(1, n): f"1-{k + 1}" for n, k in enumerate(order)}
    assert result.renames == expected

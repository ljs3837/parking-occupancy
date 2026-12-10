from parking.perception.occupancy import OccupancyFilter, assign_occupancy, overlap_ratio


def test_overlap_full_cover():
    # unit square slot, vehicle covers most of it
    space = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    ratio = overlap_ratio(space, (10, 10, 90, 90), width=100, height=100)
    assert ratio > 0.5


def test_assign_one_car_one_slot():
    spaces = [
        {"space_id": "S1", "points": [[0.0, 0.0], [0.4, 0.0], [0.4, 0.5], [0.0, 0.5]]},
        {"space_id": "S2", "points": [[0.6, 0.0], [1.0, 0.0], [1.0, 0.5], [0.6, 0.5]]},
    ]
    vehicles = [{"xyxy": (5, 5, 35, 45), "conf": 0.9, "label": "car"}]
    states = assign_occupancy(spaces, vehicles, width=100, height=100, ratio_threshold=0.1)
    by_id = {s["space_id"]: s["state"] for s in states}
    assert by_id["S1"] == "occupied"
    assert by_id["S2"] == "vacant"


def test_occupancy_filter_needs_hits():
    filt = OccupancyFilter(hits_needed=2)
    first = filt.update([{"space_id": "S1", "state": "occupied", "confidence": 0.8}])
    assert first[0]["state"] == "occupied"  # unknown → first raw accepted until confirmed
    # establish vacant
    filt2 = OccupancyFilter(hits_needed=2)
    filt2.update([{"space_id": "S1", "state": "vacant", "confidence": 1.0}])
    filt2.update([{"space_id": "S1", "state": "vacant", "confidence": 1.0}])
    one = filt2.update([{"space_id": "S1", "state": "occupied", "confidence": 0.9}])
    assert one[0]["state"] == "vacant"
    two = filt2.update([{"space_id": "S1", "state": "occupied", "confidence": 0.9}])
    assert two[0]["state"] == "occupied"


def test_car_body_hiding_back_slot_counts_for_slot_it_stands_on():
    # 화면 위쪽(먼) 좁은 칸은 앞칸에 선 차의 차체에 통째로 가려진다. 바퀴가 닿은 앞칸이 점유다.
    spaces = [
        {"space_id": "back", "points": [[0.2, 0.40], [0.8, 0.40], [0.8, 0.46], [0.2, 0.46]]},
        {"space_id": "front", "points": [[0.2, 0.46], [0.8, 0.46], [0.8, 0.62], [0.2, 0.62]]},
    ]
    car = {"xyxy": (25, 20, 75, 58), "conf": 0.9, "label": "car"}
    by_id = {s["space_id"]: s["state"] for s in assign_occupancy(spaces, [car], width=100, height=100)}
    assert by_id == {"back": "vacant", "front": "occupied"}


def test_diagonal_car_mask_uses_its_own_bottom_not_box_corner():
    # 대각선 차: 박스 오른쪽 아래 모서리는 빈 바닥(옆 칸)이다. 마스크 아래쪽은 왼쪽 칸에 있다.
    spaces = [
        {"space_id": "left", "points": [[0.0, 0.5], [0.5, 0.5], [0.5, 1.0], [0.0, 1.0]]},
        {"space_id": "right", "points": [[0.5, 0.5], [1.0, 0.5], [1.0, 1.0], [0.5, 1.0]]},
    ]
    mask = [[10, 95], [40, 95], [90, 30], [60, 30]]
    car = {"xyxy": (10, 30, 90, 95), "conf": 0.9, "label": "car", "points": mask}
    by_id = {s["space_id"]: s["state"] for s in assign_occupancy(spaces, [car], width=100, height=100)}
    assert by_id == {"left": "occupied", "right": "vacant"}


def test_car_in_aisle_does_not_occupy_slot():
    spaces = [{"space_id": "S1", "points": [[0.0, 0.0], [1.0, 0.0], [1.0, 0.4], [0.0, 0.4]]}]
    car = {"xyxy": (20, 10, 80, 90), "conf": 0.9, "label": "car"}
    states = assign_occupancy(spaces, [car], width=100, height=100)
    assert states[0]["state"] == "vacant"

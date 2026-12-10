"""라벨링용 합성 주차장 CCTV 사진(640x360)을 절차적으로 그린다.

지면은 위에서 본 지도(아스팔트·주차선·얼룩·그림자)를 호모그래피로 카메라에 투영하고,
차량·나무·건물·가로등은 3D 다각형으로 먼 것부터 덧그린다. 마지막에 렌즈 왜곡과
학습에 쓰는 degrade_cctv(저화질 압축)를 건다.

사용:
    python scripts/synth_cctv.py --count 100 --out data/synthetic_cctv
정답 칸(참고용)은 outputs/synthetic_cctv_gt/<이름>.json 에 정규화 좌표로 저장한다.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from parking.app.paths import DATA_DIR, ROOT  # noqa: E402
from parking.training.degrade import degrade_cctv  # noqa: E402

OUT_W, OUT_H = 640, 360
RENDER_W, RENDER_H = 1280, 720  # 2배로 그린 뒤 줄여서 계단 현상을 줄인다.
MAP_SIZE_M = 140.0  # 지면 지도 한 변(m), 원점 중심
MAP_PPM = 14.0  # 지도 해상도(px/m)
NEAR = 0.3

CAR_COLORS = [  # (BGR, 가중치) 국내 차량 색 분포 흉내
    ((235, 235, 232), 30), ((200, 200, 198), 10), ((150, 152, 155), 12), ((95, 95, 98), 8),
    ((28, 28, 30), 18), ((120, 60, 20), 5), ((40, 40, 150), 4), ((60, 90, 140), 3),
    ((170, 170, 120), 3), ((40, 70, 40), 2), ((150, 160, 170), 3), ((70, 50, 40), 2),
]


# ---------------------------------------------------------------- 카메라

@dataclass
class Camera:
    pos: np.ndarray
    yaw: float
    pitch: float
    f: float
    k1: float  # 배럴 왜곡 (0이면 없음)
    cx: float = RENDER_W / 2
    cy: float = RENDER_H / 2

    def __post_init__(self):
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        self.fwd = np.array([sy * cp, cy * cp, -sp])
        self.right = np.array([cy, -sy, 0.0])
        self.down = np.cross(self.fwd, self.right)
        self.R = np.stack([self.right, self.down, self.fwd])  # world -> cam

    def to_cam(self, pts: np.ndarray) -> np.ndarray:
        return (np.asarray(pts, float) - self.pos) @ self.R.T

    def project_cam(self, pc: np.ndarray) -> np.ndarray:
        z = pc[:, 2:3]
        return np.hstack([self.cx + self.f * pc[:, 0:1] / z, self.cy + self.f * pc[:, 1:2] / z])

    def project(self, pts: np.ndarray) -> np.ndarray | None:
        """3D 다각형을 근평면으로 자르고 투영. 전부 뒤에 있으면 None."""
        pc = clip_near(self.to_cam(pts))
        if len(pc) < 2:
            return None
        return self.project_cam(pc)

    def depth(self, p) -> float:
        return float(np.linalg.norm(np.asarray(p, float) - self.pos))

    def ground_homography(self) -> np.ndarray:
        """지도 픽셀 -> 이미지 픽셀."""
        K = np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1]])
        # 지면점 (X,Y,0): cam = R @ ([X,Y,0]-C) = X*r1 + Y*r2 - R@C
        H_world = K @ np.column_stack([self.R[:, 0], self.R[:, 1], -self.R @ self.pos])
        s = 1.0 / MAP_PPM
        half = MAP_SIZE_M / 2
        # 지도 (u,v) -> 월드 X = u*s - half, Y = half - v*s
        M = np.array([[s, 0, -half], [0, -s, half], [0, 0, 1]])
        return H_world @ M


def clip_near(pc: np.ndarray) -> np.ndarray:
    out = []
    n = len(pc)
    for i in range(n):
        a, b = pc[i], pc[(i + 1) % n]
        ina, inb = a[2] > NEAR, b[2] > NEAR
        if ina:
            out.append(a)
        if ina != inb:
            t = (NEAR - a[2]) / (b[2] - a[2])
            out.append(a + t * (b - a))
    return np.array(out)


def densify(pts: np.ndarray, step: float) -> np.ndarray:
    out = []
    n = len(pts)
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        k = max(1, int(np.linalg.norm(b - a) / step))
        for t in np.arange(k) / k:
            out.append(a + t * (b - a))
    return np.array(out)


# ---------------------------------------------------------------- 렌즈 왜곡

def distort_maps(k1: float):
    """출력(왜곡) 픽셀 -> 원본 픽셀 대응. 원본 = c + (d-c)*(1 + k1*r^2)."""
    ys, xs = np.mgrid[0:RENDER_H, 0:RENDER_W].astype(np.float32)
    cx, cy, norm = RENDER_W / 2, RENDER_H / 2, RENDER_W / 2
    dx, dy = (xs - cx) / norm, (ys - cy) / norm
    scale = 1 + k1 * (dx * dx + dy * dy)
    return (cx + dx * scale * norm).astype(np.float32), (cy + dy * scale * norm).astype(np.float32)


def distort_points(pts: np.ndarray, k1: float) -> np.ndarray:
    """원본 픽셀 -> 왜곡 픽셀 (고정점 반복)."""
    if k1 == 0:
        return pts
    cx, cy, norm = RENDER_W / 2, RENDER_H / 2, RENDER_W / 2
    u = (pts - [cx, cy]) / norm
    d = u.copy()
    for _ in range(20):
        r2 = (d ** 2).sum(1, keepdims=True)
        d = u / (1 + k1 * r2)
    return d * norm + [cx, cy]


# ---------------------------------------------------------------- 장면

@dataclass
class Slot:
    corners: np.ndarray  # 4x2 월드 좌표(m), 진입 쪽 두 점이 먼저
    heading: float  # 칸 안쪽 방향(rad)


@dataclass
class Scene:
    slots: list[Slot] = field(default_factory=list)
    lines: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)
    line_color: tuple = (225, 225, 225)
    line_width: float = 0.13
    line_alpha: float = 0.9
    marks: list = field(default_factory=list)  # 칸 안 표시(장애인 등)
    lot_poly: np.ndarray | None = None
    cars: list = field(default_factory=list)
    trees: list = field(default_factory=list)
    poles: list = field(default_factory=list)
    buildings: list = field(default_factory=list)
    people: list = field(default_factory=list)
    curbs: list = field(default_factory=list)
    planters: list = field(default_factory=list)


def rot(a: float) -> np.ndarray:
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def make_row(rng, origin, axis_angle, n, width, depth, slant, facing):
    """주차칸 한 줄. axis_angle: 줄 방향, facing: +1/-1 칸이 줄 기준 어느 쪽으로 뻗는지."""
    ax = np.array([math.cos(axis_angle), math.sin(axis_angle)])
    nrm = np.array([-ax[1], ax[0]]) * facing
    into = rot(slant * facing) @ nrm  # 비스듬 주차면 칸 축이 기운다
    step = width / max(math.cos(slant), 0.4)
    slots = []
    for i in range(n):
        a = origin + ax * step * i
        b = a + ax * step
        c = b + into * depth
        d = a + into * depth
        slots.append(Slot(np.array([a, b, c, d]), math.atan2(into[1], into[0])))
    return slots


def build_scene(rng) -> Scene:
    sc = Scene()
    if rng.random() < 0.22:
        sc.line_color = (60, 200, 235)  # 노란 선
    else:
        g = int(rng.uniform(200, 245))
        sc.line_color = (g, g, g)
    sc.line_width = rng.uniform(0.1, 0.16)
    sc.line_alpha = rng.uniform(0.45, 0.95)
    style = rng.choice(["box", "open", "open", "t"], p=[0.45, 0.25, 0.15, 0.15])

    width = rng.uniform(2.3, 2.7)
    depth = rng.uniform(4.8, 5.4)
    slant = 0.0 if rng.random() < 0.8 else math.radians(rng.choice([30, 45]))
    aisle = rng.uniform(5.5, 7.5)
    n_pairs = int(rng.choice([1, 2, 2, 3]))
    n_slots = int(rng.integers(8, 20))
    base_angle = rng.uniform(-0.15, 0.15)
    x0 = -n_slots * width / 2

    # 통로를 사이에 두고 마주보는 두 줄씩. 다음 쌍의 첫 줄은 앞 쌍의 둘째 줄과 등을 맞댄다.
    rows = []
    y = -aisle / 2
    for _ in range(n_pairs):
        rows.append((np.array([x0, y]), -1))  # 통로 가장자리에서 -y로 뻗는 줄
        y += aisle
        rows.append((np.array([x0, y]), +1))
        y += depth * 2
    if rng.random() < 0.3:  # 한쪽 줄만 있는 주차장
        rows = rows[1:]
    for origin, facing in rows:
        o = rot(base_angle) @ origin
        jitter = int(rng.integers(-2, 3))
        n = max(4, n_slots + jitter)
        row_slots = make_row(rng, o, base_angle, n, width, depth, slant, facing)
        if rng.random() < 0.3:  # 줄 중간에 기둥·화단으로 빈 곳
            cut = int(rng.integers(2, n - 2))
            planter = row_slots[cut]
            row_slots = row_slots[:cut] + row_slots[cut + 1 :]
            sc.planters.append(planter.corners)
        sc.slots.extend(row_slots)
        for s in row_slots:
            a, b, c, d = s.corners
            if style == "box":
                segs = [(a, d), (b, c), (d, c)]
            elif style == "open":
                segs = [(a, d), (b, c)]
            else:  # T자: 칸 경계 짧은 선 + 안쪽 끝선
                segs = [(d + (a - d) * 0.25, d), (c + (b - c) * 0.25, c), (d, c)]
            sc.lines.extend(segs)
            if rng.random() < 0.04:
                sc.marks.append(("disabled", s))
        if style == "box" and rng.random() < 0.5:
            first, last = row_slots[0].corners, row_slots[-1].corners
            sc.lines.append((first[0], last[1]))

    pts = np.vstack([s.corners for s in sc.slots])
    lo, hi = pts.min(0) - 4, pts.max(0) + 4
    sc.lot_poly = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])

    # 차량
    occ = rng.uniform(0.15, 0.95)
    for s in sc.slots:
        if rng.random() < occ:
            sc.cars.append(make_parked_car(rng, s))
    if rng.random() < 0.35:  # 통로 주행 차량
        cx = rng.uniform(lo[0] + 3, hi[0] - 3)
        cy = rng.uniform(-aisle / 2 + 1, aisle / 2 - 1) - 0
        sc.cars.append(make_car(rng, np.array([cx, cy]) @ rot(base_angle).T, base_angle + rng.choice([0, math.pi])))

    # 주변 시설
    for _ in range(int(rng.integers(0, 4))):
        side = rng.choice(4)
        p = edge_point(rng, lo, hi, side, margin=rng.uniform(1.5, 3))
        sc.poles.append((p, rng.uniform(6, 9)))
    n_trees = int(rng.integers(2, 14))
    for _ in range(n_trees):
        side = rng.choice(4)
        p = edge_point(rng, lo, hi, side, margin=rng.uniform(2, 6))
        sc.trees.append((p, rng.uniform(1.5, 3.2), rng.uniform(4, 9)))
    for c in sc.planters:
        if rng.random() < 0.6:
            sc.trees.append((c.mean(0), rng.uniform(1.2, 2.2), rng.uniform(3, 6)))
    for side in range(4):
        if rng.random() < 0.55:
            sc.buildings.extend(make_buildings(rng, lo, hi, side))
    for _ in range(int(rng.poisson(1.2))):
        p = rng.uniform(lo, hi)
        sc.people.append((p, rng.uniform(1.55, 1.85), tuple(int(v) for v in rng.integers(20, 200, 3))))
    for side in range(4):
        if rng.random() < 0.6:
            sc.curbs.append(side)
    return sc


def edge_point(rng, lo, hi, side, margin):
    if side == 0:
        return np.array([rng.uniform(lo[0], hi[0]), lo[1] - margin])
    if side == 1:
        return np.array([rng.uniform(lo[0], hi[0]), hi[1] + margin])
    if side == 2:
        return np.array([lo[0] - margin, rng.uniform(lo[1], hi[1])])
    return np.array([hi[0] + margin, rng.uniform(lo[1], hi[1])])


def make_buildings(rng, lo, hi, side):
    out = []
    gap = rng.uniform(4, 12)
    if side in (0, 1):
        x = lo[0] - rng.uniform(0, 10)
        while x < hi[0] + 8:
            w = rng.uniform(8, 25)
            d = rng.uniform(8, 15)
            y0 = lo[1] - gap - d if side == 0 else hi[1] + gap
            out.append(building(rng, np.array([x, y0]), w, d))
            x += w + rng.uniform(0, 4)
    else:
        y = lo[1] - rng.uniform(0, 10)
        while y < hi[1] + 8:
            w = rng.uniform(8, 15)
            d = rng.uniform(8, 25)
            x0 = lo[0] - gap - w if side == 2 else hi[0] + gap
            out.append(building(rng, np.array([x0, y]), w, d))
            y += d + rng.uniform(0, 4)
    return out


def building(rng, xy, w, d):
    h = rng.uniform(4, 22)
    palette = [(200, 200, 205), (170, 180, 190), (90, 110, 160), (60, 80, 190), (180, 170, 150),
               (140, 140, 140), (210, 215, 220), (110, 90, 80), (60, 120, 220)]
    color = palette[int(rng.integers(len(palette)))]
    return {"xy": xy, "w": w, "d": d, "h": h, "color": color,
            "floors": max(1, int(h / rng.uniform(2.8, 3.5))), "win": rng.random() < 0.85}


def make_parked_car(rng, slot: Slot):
    a, b, c, d = slot.corners
    center = (a + b + c + d) / 4
    into = np.array([math.cos(slot.heading), math.sin(slot.heading)])
    across = np.array([-into[1], into[0]])
    center = center + across * rng.normal(0, 0.15) + into * rng.normal(0, 0.2)
    heading = slot.heading + rng.normal(0, 0.04) + (math.pi if rng.random() < 0.35 else 0)
    return make_car(rng, center, heading)


def make_car(rng, center, heading):
    kind = rng.choice(["sedan", "suv", "hatch", "van", "truck"], p=[0.45, 0.3, 0.12, 0.08, 0.05])
    dims = {"sedan": (4.7, 1.83, 1.45), "suv": (4.6, 1.88, 1.7), "hatch": (4.0, 1.75, 1.5),
            "van": (5.1, 1.95, 1.95), "truck": (5.0, 1.75, 1.95)}[kind]
    L, W, H = (v * rng.uniform(0.94, 1.06) for v in dims)
    colors, weights = zip(*CAR_COLORS)
    color = np.array(colors[rng.choice(len(colors), p=np.array(weights) / sum(weights))], float)
    color = np.clip(color + rng.normal(0, 6, 3), 0, 255)
    return {"c": np.asarray(center, float), "h": heading, "L": L, "W": W, "H": H, "kind": kind, "color": color}


# ---------------------------------------------------------------- 지면 지도

def to_map(pts):
    pts = np.asarray(pts, float)
    half = MAP_SIZE_M / 2
    return np.stack([(pts[:, 0] + half) * MAP_PPM, (half - pts[:, 1]) * MAP_PPM], 1)


def fill_map(img, pts, color, alpha=1.0):
    p = np.round(to_map(pts) * 4).astype(np.int32)
    if alpha >= 1:
        cv2.fillPoly(img, [p], color, cv2.LINE_AA, shift=2)
    else:
        layer = img.copy()
        cv2.fillPoly(layer, [p], color, cv2.LINE_AA, shift=2)
        cv2.addWeighted(layer, alpha, img, 1 - alpha, 0, img)


def noise_field(rng, size, scale, octaves=4):
    out = np.zeros((size, size), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        s = max(2, int(size / (scale / 2 ** o)))
        small = rng.standard_normal((s, s)).astype(np.float32)
        out += amp * cv2.resize(small, (size, size), interpolation=cv2.INTER_CUBIC)
        total += amp
        amp *= 0.5
    return out / total


def render_ground_map(rng, sc: Scene, light) -> np.ndarray:
    size = int(MAP_SIZE_M * MAP_PPM)
    # 주변: 잔디/보도/도로 아스팔트
    surround = rng.choice(["grass", "asphalt", "concrete"], p=[0.45, 0.35, 0.2])
    if surround == "grass":
        base = np.array([60, 125, 95]) * rng.uniform(0.7, 1.1)
    elif surround == "asphalt":
        base = np.full(3, rng.uniform(70, 110))
    else:
        base = np.array([165, 170, 172]) * rng.uniform(0.8, 1.05)
    img = np.empty((size, size, 3), np.float32)
    img[:] = base
    n = noise_field(rng, size, 60)
    img += n[..., None] * (22 if surround == "grass" else 10)

    # 주차장 바닥
    lot = sc.lot_poly
    pave = rng.choice(["asphalt", "asphalt", "asphalt", "concrete", "pavers"])
    if pave == "asphalt":
        tone = rng.uniform(55, 125)
        col = np.array([tone, tone * rng.uniform(0.98, 1.03), tone * rng.uniform(0.97, 1.02)])
    elif pave == "concrete":
        tone = rng.uniform(140, 185)
        col = np.array([tone, tone, tone * 0.98])
    else:
        tone = rng.uniform(120, 170)
        col = np.array([tone * 0.95, tone, tone * 1.03])
    mask = np.zeros((size, size), np.uint8)
    cv2.fillPoly(mask, [np.round(to_map(lot) * 4).astype(np.int32)], 255, cv2.LINE_AA, shift=2)
    lotimg = np.empty_like(img)
    lotimg[:] = col
    lotimg += noise_field(rng, size, 30)[..., None] * 9
    lotimg += rng.standard_normal((size, size, 1)).astype(np.float32) * 5  # 골재 질감
    if pave == "pavers":
        step = int(0.25 * MAP_PPM)
        lotimg[::step, :] *= 0.85
        lotimg[:, ::step] *= 0.85
    if pave == "concrete":
        step = int(rng.uniform(4, 6) * MAP_PPM)
        lotimg[::step, :] *= 0.8
        lotimg[:, ::step] *= 0.8
    m = (mask.astype(np.float32) / 255)[..., None]
    img = img * (1 - m) + lotimg * m

    # 얼룩·보수 자국·기름때
    stain = np.zeros((size, size), np.float32)
    pts = np.vstack([s.corners for s in sc.slots])
    for _ in range(int(rng.integers(10, 60))):
        p = rng.uniform(pts.min(0), pts.max(0))
        q = to_map(p[None])[0]
        ax = (int(rng.uniform(0.3, 2.5) * MAP_PPM), int(rng.uniform(0.2, 1.5) * MAP_PPM))
        cv2.ellipse(stain, (int(q[0]), int(q[1])), ax, rng.uniform(0, 180), 0, 360, float(rng.uniform(0.1, 0.35)), -1)
    for s in sc.slots:  # 칸 가운데 기름 자국
        if rng.random() < 0.5:
            q = to_map(s.corners.mean(0)[None])[0]
            cv2.ellipse(stain, (int(q[0]), int(q[1])), (int(0.6 * MAP_PPM), int(1.4 * MAP_PPM)),
                        math.degrees(-s.heading) + 90, 0, 360, float(rng.uniform(0.08, 0.25)), -1)
    if rng.random() < 0.5:  # 덧씌운 아스팔트 띠
        p = rng.uniform(pts.min(0), pts.max(0))
        w = rng.uniform(1, 4)
        fill_map_mask = np.zeros_like(stain)
        cv2.fillPoly(fill_map_mask, [np.round(to_map(np.array([[p[0] - 30, p[1]], [p[0] + 30, p[1]],
                                                               [p[0] + 30, p[1] + w], [p[0] - 30, p[1] + w]])) * 4).astype(np.int32)],
                     float(rng.uniform(-0.2, 0.2)), cv2.LINE_AA, shift=2)
        stain += fill_map_mask
    stain = cv2.GaussianBlur(stain, (0, 0), 3) * (mask / 255)
    img *= (1 - stain)[..., None]

    # 주차선
    lines = np.zeros((size, size), np.float32)
    for a, b in sc.lines:
        d = b - a
        nn = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9) * sc.line_width / 2
        poly = np.array([a - nn, b - nn, b + nn, a + nn])
        cv2.fillPoly(lines, [np.round(to_map(poly) * 4).astype(np.int32)], 1.0, cv2.LINE_AA, shift=2)
    wear = np.clip(1 - np.abs(noise_field(rng, size, 8)) * rng.uniform(0.2, 0.9), 0, 1)
    lines *= wear * sc.line_alpha
    for kind, s in sc.marks:
        c = s.corners.mean(0)
        box = c + (s.corners - c) * 0.45
        fill_map(img, box, (180, 110, 40))
    lc = np.array(sc.line_color, np.float32)
    img = img * (1 - lines[..., None]) + lc * lines[..., None]

    # 연석·화단
    for side in sc.curbs:
        lo, hi = lot.min(0), lot.max(0)
        t = 0.25
        if side == 0:
            poly = [[lo[0], lo[1] - t], [hi[0], lo[1] - t], [hi[0], lo[1]], [lo[0], lo[1]]]
        elif side == 1:
            poly = [[lo[0], hi[1]], [hi[0], hi[1]], [hi[0], hi[1] + t], [lo[0], hi[1] + t]]
        elif side == 2:
            poly = [[lo[0] - t, lo[1]], [lo[0], lo[1]], [lo[0], hi[1]], [lo[0] - t, hi[1]]]
        else:
            poly = [[hi[0], lo[1]], [hi[0] + t, lo[1]], [hi[0] + t, hi[1]], [hi[0], hi[1]]]
        fill_map(img, np.array(poly), (185, 188, 190))
    for c in sc.planters:
        fill_map(img, c, (190, 192, 195))
        cc = c.mean(0)
        fill_map(img, cc + (c - cc) * 0.85, (50, 110, 80))

    # 그림자
    shadow = np.zeros((size, size), np.float32)
    sun = light["sun_dir"]
    for car in sc.cars:
        box = car_box_points(car)
        proj = box[:, :2] + sun[:2] / max(sun[2], 0.15) * box[:, 2:3]
        hull = cv2.convexHull(np.round(to_map(proj) * 4).astype(np.int32))
        cv2.fillPoly(shadow, [hull], 1.0, cv2.LINE_AA, shift=2)
        # 차 바로 밑 접촉 그림자
        foot = box[:4, :2]
        c = foot.mean(0)
        cv2.fillPoly(shadow, [np.round(to_map(c + (foot - c) * 1.05) * 4).astype(np.int32)], 1.0, cv2.LINE_AA, shift=2)
    for (p, r, h) in sc.trees:
        q = to_map((p + sun[:2] / max(sun[2], 0.15) * h)[None])[0]
        blob = np.zeros_like(shadow)
        cv2.circle(blob, (int(q[0]), int(q[1])), int(r * MAP_PPM), 1.0, -1)
        blob *= (noise_field(rng, size, 6) > -0.2)
        shadow = np.maximum(shadow, blob * 0.85)
    for b in sc.buildings:
        x, y, w, d, h = b["xy"][0], b["xy"][1], b["w"], b["d"], b["h"]
        base = np.array([[x, y], [x + w, y], [x + w, y + d], [x, y + d]])
        off = sun[:2] / max(sun[2], 0.15) * h
        hull = cv2.convexHull(np.round(to_map(np.vstack([base, base + off])) * 4).astype(np.int32))
        cv2.fillPoly(shadow, [hull], 1.0, cv2.LINE_AA, shift=2)
    for p, h in sc.poles:
        e = p + sun[:2] / max(sun[2], 0.15) * h
        cv2.line(shadow, tuple(int(v) for v in to_map(p[None])[0]), tuple(int(v) for v in to_map(e[None])[0]),
                 1.0, max(1, int(0.2 * MAP_PPM)), cv2.LINE_AA)
    shadow = cv2.GaussianBlur(shadow, (0, 0), light["soft"] * MAP_PPM + 0.5)
    img *= (1 - shadow * light["shadow"])[..., None]
    img *= light["ground_gain"]
    img += light["tint"]
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- 3D 물체

def car_box_points(car):
    L, W, H = car["L"], car["W"], car["H"]
    fw = np.array([math.cos(car["h"]), math.sin(car["h"])])
    sd = np.array([-fw[1], fw[0]])
    c = car["c"]
    pts = []
    for z in (0.0, H):
        for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
            p = c + fw * sx * L / 2 + sd * sy * W / 2
            pts.append([p[0], p[1], z])
    return np.array(pts)


def prism(c, fw, sd, front, back, half_w_bot, half_w_top, z0, z1, front_top=None, back_top=None):
    """앞뒤 길이가 위아래로 다른 각기둥(차체·캐빈). 면 목록(이름, 꼭짓점)."""
    ft = front if front_top is None else front_top
    bt = back if back_top is None else back_top

    def P(x, y, z):
        p = c + fw * x + sd * y
        return np.array([p[0], p[1], z])

    b = [P(front, half_w_bot, z0), P(front, -half_w_bot, z0), P(-back, -half_w_bot, z0), P(-back, half_w_bot, z0)]
    t = [P(ft, half_w_top, z1), P(ft, -half_w_top, z1), P(-bt, -half_w_top, z1), P(-bt, half_w_top, z1)]
    return [
        ("top", np.array(t[::-1])),
        ("front", np.array([b[0], b[1], t[1], t[0]])),
        ("back", np.array([b[2], b[3], t[3], t[2]])),
        ("left", np.array([b[3], b[0], t[0], t[3]])),
        ("right", np.array([b[1], b[2], t[2], t[1]])),
    ]


def shade(color, normal, light):
    lam = max(0.0, float(np.dot(normal, light["sun_dir"])))
    sky = 0.5 + 0.5 * normal[2]
    k = light["ambient"] * (0.55 + 0.45 * sky) + light["diffuse"] * lam
    return np.clip(np.asarray(color, float) * k + light["tint"], 0, 255)


def face_normal(poly):
    n = np.cross(poly[1] - poly[0], poly[2] - poly[0])
    return n / (np.linalg.norm(n) + 1e-9)


def car_faces(car, light, rng):
    L, W, H = car["L"], car["W"], car["H"]
    fw = np.array([math.cos(car["h"]), math.sin(car["h"])])
    sd = np.array([-fw[1], fw[0]])
    c = car["c"]
    kind = car["kind"]
    body_h = H * (0.52 if kind in ("sedan", "hatch") else 0.55)
    faces = []
    col = car["color"]
    glass = np.array([45, 42, 40]) if light["ambient"] > 0.5 else np.array([25, 25, 25])
    body = prism(c, fw, sd, L / 2, L / 2, W / 2, W / 2 * 0.97, 0.3, body_h,
                 front_top=L / 2 - 0.08, back_top=L / 2 - 0.05)
    under = prism(c, fw, sd, L / 2 - 0.05, L / 2 - 0.05, W / 2 * 0.96, W / 2, 0.0, 0.3)
    for name, poly in under:
        if name != "top":
            faces.append((poly, np.array([22, 22, 24]), name))
    for name, poly in body:
        faces.append((poly, col, name))
    if kind == "truck":
        cab = prism(c + fw * (L / 2 - 1.0), fw, sd, 1.0, 0.7, W / 2 * 0.97, W / 2 * 0.92, body_h, H,
                    front_top=0.75, back_top=0.7)
        bed = prism(c - fw * 0.75, fw, sd, 0.8, L / 2 - 0.75, W / 2, W / 2, body_h, body_h + 0.35)
        parts = [(cab, True), (bed, False)]
    else:
        if kind == "sedan":
            fr, bk, ft, bt = L * 0.22, L * 0.28, L * 0.02, L * 0.12
        elif kind == "suv":
            fr, bk, ft, bt = L * 0.28, L * 0.47, L * 0.10, L * 0.42
        elif kind == "hatch":
            fr, bk, ft, bt = L * 0.25, L * 0.45, L * 0.05, L * 0.36
        else:  # van
            fr, bk, ft, bt = L * 0.38, L * 0.49, L * 0.22, L * 0.47
        cabin = prism(c, fw, sd, fr, bk, W / 2 * 0.95, W / 2 * 0.80, body_h, H, front_top=ft, back_top=bt)
        parts = [(cabin, True)]
    for part, has_glass in parts:
        for name, poly in part:
            if has_glass and name in ("front", "back", "left", "right"):
                faces.append((poly, col, name))
                cc = poly.mean(0)
                inset = cc + (poly - cc) * np.array([0.9 if name in ("left", "right") else 0.86, 0.9, 0.86])[None]
                faces.append((inset, glass, "glass"))
            else:
                faces.append((poly, col if name == "top" or not has_glass else col, name))
    # 바퀴
    for sx in (1, -1):
        for sy in (1, -1):
            wc = c + fw * sx * (L / 2 - 0.85) + sd * sy * (W / 2 + 0.01)
            r = 0.33
            pts = []
            for t in np.linspace(0, 2 * math.pi, 10, endpoint=False):
                p = wc + fw * math.cos(t) * r
                pts.append([p[0], p[1], 0.33 + math.sin(t) * r])
            faces.append((np.array(pts), np.array([18, 18, 18]), "wheel"))
    return faces


def tree_draw(img, cam, light, p, r, h, rng):
    trunk_top = np.array([p[0], p[1], h * 0.45])
    base = np.array([p[0], p[1], 0])
    seg = cam.project(np.array([base, trunk_top]))
    if seg is not None and len(seg) == 2:
        cv2.line(img, tuple(np.round(seg[0] * 4).astype(int)), tuple(np.round(seg[1] * 4).astype(int)),
                 tuple(shade((50, 65, 80), np.array([0, 0, 1.0]), light).tolist()),
                 max(1, int(cam.f * 0.25 / max(cam.depth(base), 1))), cv2.LINE_AA, shift=2)
    hue = np.array([rng.uniform(30, 70), rng.uniform(95, 140), rng.uniform(55, 95)])
    if rng.random() < 0.15:  # 단풍
        hue = np.array([40, 110, 190])
    for k in range(9):
        off = rng.normal(0, r * 0.35, 3)
        cc = np.array([p[0], p[1], h * 0.7]) + off
        pc = cam.to_cam(cc[None])[0]
        if pc[2] < NEAR:
            continue
        uv = cam.project_cam(pc[None])[0]
        rad = cam.f * r * rng.uniform(0.55, 0.85) / pc[2]
        nrm = np.array([off[0], off[1], off[2] + r * 0.6])
        nrm /= np.linalg.norm(nrm) + 1e-9
        colr = shade(hue * rng.uniform(0.8, 1.15), nrm, light)
        cv2.circle(img, tuple(np.round(uv * 4).astype(int)), int(rad * 4), tuple(colr.tolist()), -1, cv2.LINE_AA, shift=2)


def draw_poly(img, cam, poly3d, color):
    uv = cam.project(poly3d)
    if uv is None or len(uv) < 3:
        return
    if np.abs(uv).max() > 1e5:
        return
    cv2.fillPoly(img, [np.round(uv * 4).astype(np.int32)], tuple(float(v) for v in color), cv2.LINE_AA, shift=2)


def building_faces(b, light, rng):
    x, y, w, d, h = b["xy"][0], b["xy"][1], b["w"], b["d"], b["h"]
    P = lambda px, py, pz: np.array([px, py, pz])
    corners = [P(x, y, 0), P(x + w, y, 0), P(x + w, y + d, 0), P(x, y + d, 0)]
    faces = []
    for i in range(4):
        a, bb = corners[i], corners[(i + 1) % 4]
        poly = np.array([a, bb, bb + [0, 0, h], a + [0, 0, h]])
        faces.append((poly, b["color"], "wall", (a, bb)))
    faces.append((np.array([c + [0, 0, h] for c in corners]), np.array(b["color"]) * 0.8, "roof", None))
    return faces


def draw_building(img, cam, b, light, rng):
    faces = building_faces(b, light, rng)
    center = np.array([b["xy"][0] + b["w"] / 2, b["xy"][1] + b["d"] / 2, b["h"] / 2])
    faces.sort(key=lambda f: -cam.depth(f[0].mean(0)))
    for poly, color, name, edge in faces:
        n = face_normal(poly)
        if name == "wall":
            n = -n if np.dot(n, poly.mean(0) - center) < 0 else n
        else:
            n = np.array([0, 0, 1.0])
        if np.dot(n, cam.pos - poly.mean(0)) <= 0:
            continue
        draw_poly(img, cam, poly, shade(color, n, light))
        if name == "wall" and b["win"]:
            a, bb = edge
            length = np.linalg.norm(bb - a)
            u = (bb - a) / length
            fh = b["h"] / b["floors"]
            nwin = max(1, int(length / 3))
            wincol = shade((70, 60, 55), n, light) if rng.random() < 0.8 else shade((120, 130, 140), n, light)
            for fl in range(b["floors"]):
                for k in range(nwin):
                    x0 = a + u * (length * (k + 0.2) / nwin)
                    x1 = a + u * (length * (k + 0.8) / nwin)
                    z0, z1 = fl * fh + fh * 0.3, fl * fh + fh * 0.8
                    q = np.array([x0 + n * 0.02 + [0, 0, z0], x1 + n * 0.02 + [0, 0, z0],
                                  x1 + n * 0.02 + [0, 0, z1], x0 + n * 0.02 + [0, 0, z1]])
                    draw_poly(img, cam, q, wincol)


def draw_car(img, cam, car, light, rng):
    faces = car_faces(car, light, rng)
    center = np.array([car["c"][0], car["c"][1], car["H"] / 2])
    items = []
    for poly, color, name in faces:
        n = face_normal(poly)
        if name == "wheel":
            n = np.array([0, 0, 0.0])
            side = poly.mean(0) - center
            side[2] = 0
            if np.dot(side, cam.pos - poly.mean(0)) <= 0:
                continue
            items.append((cam.depth(poly.mean(0)) - 0.01, poly, color))
            continue
        if np.dot(n, poly.mean(0) - center) < 0:
            n = -n
        if np.dot(n, cam.pos - poly.mean(0)) <= 0:
            continue
        col = shade(color, n, light)
        if name == "glass":
            col = np.clip(col * 0.5 + light["sky"] * 0.25 * max(0, n[2] + 0.3), 0, 255)
            items.append((cam.depth(poly.mean(0)) - 0.05, poly, col))
        else:
            if name == "top":
                col = np.clip(col + light["spec"], 0, 255)
            items.append((cam.depth(poly.mean(0)), poly, col))
    items.sort(key=lambda t: -t[0])
    for _, poly, col in items:
        draw_poly(img, cam, poly, col)


def draw_pole(img, cam, p, h, light):
    base = np.array([p[0], p[1], 0.0])
    top = np.array([p[0], p[1], h])
    seg = cam.project(np.array([base, top]))
    if seg is None or len(seg) < 2:
        return
    width = max(1, int(cam.f * 0.15 / max(cam.depth(base), 1) * 4))
    cv2.line(img, tuple(np.round(seg[0] * 4).astype(int)), tuple(np.round(seg[1] * 4).astype(int)),
             tuple(shade((120, 120, 125), np.array([0.7, 0, 0.7]), light).tolist()), width, cv2.LINE_AA, shift=2)
    head = cam.project(np.array([top, top + [0.9, 0, -0.2]]))
    if head is not None and len(head) == 2:
        cv2.line(img, tuple(np.round(head[0] * 4).astype(int)), tuple(np.round(head[1] * 4).astype(int)),
                 tuple(shade((100, 100, 105), np.array([0, 0, 1.0]), light).tolist()), width * 2, cv2.LINE_AA, shift=2)


def draw_person(img, cam, p, h, color, light):
    pc = cam.to_cam(np.array([[p[0], p[1], h / 2]]))[0]
    if pc[2] < NEAR:
        return
    uv = cam.project_cam(pc[None])[0]
    hh = cam.f * h / pc[2] / 2
    ww = cam.f * 0.25 / pc[2]
    body = shade(color, np.array([0.5, 0, 0.8]), light)
    legs = shade((40, 40, 45), np.array([0.5, 0, 0.8]), light)
    c = (int(uv[0] * 4), int(uv[1] * 4))
    cv2.ellipse(img, (c[0], c[1] - int(hh * 0.2 * 4)), (int(ww * 4), int(hh * 0.45 * 4)), 0, 0, 360, tuple(body.tolist()), -1, cv2.LINE_AA, shift=2)
    cv2.ellipse(img, (c[0], c[1] + int(hh * 0.55 * 4)), (int(ww * 0.7 * 4), int(hh * 0.45 * 4)), 0, 0, 360, tuple(legs.tolist()), -1, cv2.LINE_AA, shift=2)
    cv2.circle(img, (c[0], c[1] - int(hh * 0.8 * 4)), int(ww * 0.6 * 4), tuple(shade((90, 120, 170), np.array([0, 0, 1.0]), light).tolist()), -1, cv2.LINE_AA, shift=2)


# ---------------------------------------------------------------- 조명·카메라 무작위

def random_light(rng):
    mode = rng.choice(["sunny", "overcast", "evening", "dusk"], p=[0.5, 0.3, 0.13, 0.07])
    az = rng.uniform(0, 2 * math.pi)
    el = {"sunny": rng.uniform(0.5, 1.2), "overcast": rng.uniform(0.8, 1.3),
          "evening": rng.uniform(0.2, 0.45), "dusk": rng.uniform(0.15, 0.3)}[mode]
    sun = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])
    if mode == "sunny":
        L = dict(ambient=0.62, diffuse=0.55, shadow=rng.uniform(0.4, 0.6), soft=0.05, ground_gain=rng.uniform(0.95, 1.15),
                 tint=np.zeros(3), spec=25, sky=np.array([230, 200, 170]))
    elif mode == "overcast":
        L = dict(ambient=0.85, diffuse=0.15, shadow=rng.uniform(0.1, 0.25), soft=0.6, ground_gain=rng.uniform(0.85, 1.0),
                 tint=np.array([4, 2, 0.0]), spec=10, sky=np.array([215, 210, 205]))
    elif mode == "evening":
        L = dict(ambient=0.55, diffuse=0.5, shadow=rng.uniform(0.35, 0.55), soft=0.1, ground_gain=rng.uniform(0.8, 0.95),
                 tint=np.array([-8, 2, 14.0]), spec=20, sky=np.array([170, 190, 230]))
    else:
        L = dict(ambient=0.4, diffuse=0.15, shadow=0.15, soft=0.8, ground_gain=rng.uniform(0.55, 0.7),
                 tint=np.array([10, -2, -6.0]), spec=5, sky=np.array([120, 100, 90]))
    L["sun_dir"] = sun
    L["mode"] = mode
    return L


def random_camera(rng, sc: Scene) -> Camera:
    pts = np.vstack([s.corners for s in sc.slots])
    lo, hi = pts.min(0), pts.max(0)
    center = (lo + hi) / 2
    span = np.linalg.norm(hi - lo)
    for _ in range(50):
        h = rng.uniform(5, 15)
        hfov = math.radians(rng.uniform(55, 100))
        f = (RENDER_W / 2) / math.tan(hfov / 2)
        az = rng.uniform(0, 2 * math.pi)
        dist = rng.uniform(0.15, 0.7) * span + rng.uniform(2, 10)
        pos2 = center + np.array([math.cos(az), math.sin(az)]) * dist
        target = center + rng.normal(0, span * 0.12, 2)
        d = target - pos2
        yaw = math.atan2(d[0], d[1])
        ground_dist = np.linalg.norm(d)
        pitch = math.atan2(h, ground_dist) + rng.normal(0, 0.08)
        pitch = float(np.clip(pitch, math.radians(12), math.radians(70)))
        k1 = 0.0 if rng.random() < 0.55 else rng.uniform(0.04, 0.18) * (hfov / math.radians(100))
        cam = Camera(np.array([pos2[0], pos2[1], h]), yaw, pitch, f, k1)
        vis = sum(1 for s in sc.slots if slot_visible(cam, s))
        near_car = min((np.linalg.norm(c["c"] - pos2) for c in sc.cars), default=99)
        if vis >= 4 and near_car > max(5.0, h * 0.6):
            clear_view(sc, pos2, target)
            return cam
    clear_view(sc, cam.pos[:2], center)
    return cam


def _seg_point_dist(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-9), 0, 1)
    return float(np.linalg.norm(p - (a + t * ab)))


def clear_view(sc: Scene, cam_xy, target):
    """카메라가 달린 건물만 남기고 시야를 가리는 건물·나무·사람은 뺀다."""
    keep = []
    for b in sc.buildings:
        lo = b["xy"]
        hi = lo + [b["w"], b["d"]]
        c = (lo + hi) / 2
        rad = 0.5 * math.hypot(b["w"], b["d"])
        if _seg_point_dist(c, cam_xy, target) < rad + 2 or np.linalg.norm(c - cam_xy) < rad + 12:
            continue
        keep.append(b)
    sc.buildings = keep
    sc.trees = [t for t in sc.trees if np.linalg.norm(t[0] - cam_xy) > 10 and _seg_point_dist(t[0], cam_xy, target) > t[1] + 1.5]
    sc.poles = [p for p in sc.poles if np.linalg.norm(p[0] - cam_xy) > 4]
    sc.people = [p for p in sc.people if np.linalg.norm(p[0] - cam_xy) > 6]


def slot_visible(cam, s: Slot) -> bool:
    pc = cam.to_cam(np.hstack([s.corners, np.zeros((4, 1))]))
    if (pc[:, 2] < NEAR).any():
        return False
    uv = cam.project_cam(pc)
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < RENDER_W) & (uv[:, 1] >= 0) & (uv[:, 1] < RENDER_H)
    return inside.sum() >= 3


# ---------------------------------------------------------------- 합성

def render_background(rng, cam, light):
    img = np.zeros((RENDER_H, RENDER_W, 3), np.float32)
    # 하늘 그라데이션 (수평선 위치 계산)
    horizon_v = cam.cy - cam.f * math.tan(cam.pitch)
    top = light["sky"] * rng.uniform(0.85, 1.05)
    bottom = np.clip(top * 1.08 + 15, 0, 255)
    ys = np.arange(RENDER_H, dtype=np.float32)[:, None]
    t = np.clip((ys - (horizon_v - 400)) / 400, 0, 1)
    img[:] = (top * (1 - t) + bottom * t)[:, None, :]
    # 먼 나무 줄·산
    if horizon_v > -50:
        xs = np.arange(RENDER_W)
        ridge = horizon_v - (np.abs(noise_field(rng, RENDER_W, 200)[0][:RENDER_W]) * 60 + rng.uniform(5, 40))
        far = np.array([70, 100, 85]) * rng.uniform(0.7, 1.1)
        for x in xs:
            y0 = int(max(0, ridge[x]))
            y1 = int(min(RENDER_H, horizon_v + 5))
            if y1 > y0:
                img[y0:y1, x] = far
    return img


def render(rng, idx: int):
    sc = build_scene(rng)
    light = random_light(rng)
    cam = random_camera(rng, sc)
    gmap = render_ground_map(rng, sc, light)

    img = render_background(rng, cam, light)
    H = cam.ground_homography()
    warped = cv2.warpPerspective(gmap, H, (RENDER_W, RENDER_H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT)
    # 지면이 보이는 영역(카메라 앞, 지도 안)
    ys, xs = np.mgrid[0:RENDER_H, 0:RENDER_W]
    ray_down = (ys - cam.cy) / cam.f * math.cos(cam.pitch) + math.sin(cam.pitch)
    gmask = np.ones((RENDER_H, RENDER_W), np.float32)
    gmask[ray_down <= 0.01] = 0
    inv = np.linalg.inv(H)
    pts = np.stack([xs, ys, np.ones_like(xs)], -1).reshape(-1, 3) @ inv.T
    mu, mv = pts[:, 0] / pts[:, 2], pts[:, 1] / pts[:, 2]
    size = MAP_SIZE_M * MAP_PPM
    out = ((mu < 0) | (mu >= size) | (mv < 0) | (mv >= size)).reshape(RENDER_H, RENDER_W)
    # 지도 밖 먼 지면은 지도 가장자리 색으로 이어 칠한다.
    far = out & (ray_down > 0.01)
    warped = warped.astype(np.float32)
    warped[far] = gmap[2, 2].astype(np.float32)
    gmask[far] = 1
    gmask[out & ~far] = 0
    # 먼 지면은 흐리고 대기 색으로
    dist = cam.pos[2] / np.maximum(ray_down, 1e-3)
    haze = np.clip((dist - 40) / 160, 0, 0.6)[..., None]
    ground = warped * (1 - haze) + light["sky"] * haze
    img = img * (1 - gmask[..., None]) + ground * gmask[..., None]

    # 3D 물체: 먼 것부터
    objs = []
    for b in sc.buildings:
        objs.append((cam.depth([b["xy"][0] + b["w"] / 2, b["xy"][1] + b["d"] / 2, 0]) + 5, "b", b))
    for car in sc.cars:
        objs.append((cam.depth([car["c"][0], car["c"][1], 0.7]), "c", car))
    for t in sc.trees:
        objs.append((cam.depth([t[0][0], t[0][1], t[2] * 0.6]), "t", t))
    for p in sc.poles:
        objs.append((cam.depth([p[0][0], p[0][1], 0]), "p", p))
    for p in sc.people:
        objs.append((cam.depth([p[0][0], p[0][1], 0.9]), "h", p))
    objs.sort(key=lambda o: -o[0])
    for _, kind, o in objs:
        if kind == "b":
            draw_building(img, cam, o, light, rng)
        elif kind == "c":
            draw_car(img, cam, o, light, rng)
        elif kind == "t":
            tree_draw(img, cam, light, o[0], o[1], o[2], rng)
        elif kind == "p":
            draw_pole(img, cam, o[0], o[1], light)
        else:
            draw_person(img, cam, o[0], o[1], o[2], light)

    img = np.clip(img, 0, 255).astype(np.uint8)
    if cam.k1:
        mx, my = distort_maps(cam.k1)
        img = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    # 비네팅
    yy, xx = np.mgrid[0:RENDER_H, 0:RENDER_W].astype(np.float32)
    r2 = ((xx - RENDER_W / 2) / (RENDER_W / 2)) ** 2 + ((yy - RENDER_H / 2) / (RENDER_H / 2)) ** 2
    img = np.clip(img * (1 - rng.uniform(0, 0.18) * r2)[..., None], 0, 255).astype(np.uint8)

    out = degrade_cctv(img, seed=idx)
    if out.shape[:2] != (OUT_H, OUT_W):
        out = cv2.resize(out, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)

    # 정답 칸 (보이는 칸만, 정규화 좌표)
    gt = []
    for s in sc.slots:
        pc = cam.to_cam(np.hstack([densify(s.corners, 0.5), np.zeros((len(densify(s.corners, 0.5)), 1))]))
        pc = clip_near(pc)
        if len(pc) < 3:
            continue
        uv = distort_points(cam.project_cam(pc), cam.k1)
        poly = cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2) if False else uv
        frame = np.array([[0, 0], [RENDER_W, 0], [RENDER_W, RENDER_H], [0, RENDER_H]], np.float32)
        area, inter = cv2.intersectConvexConvex(cv2.convexHull(poly.astype(np.float32)), frame)
        full = cv2.contourArea(cv2.convexHull(poly.astype(np.float32)))
        if area <= 0 or full <= 0 or area / full < 0.5:
            continue
        corners_cam = cam.to_cam(np.hstack([s.corners, np.zeros((4, 1))]))
        if (corners_cam[:, 2] < NEAR).any():
            continue
        corner_uv = distort_points(cam.project_cam(corners_cam), cam.k1)
        gt.append((corner_uv / [RENDER_W, RENDER_H]).tolist())
    meta = {"light": light["mode"], "cars": len(sc.cars), "slots_visible": len(gt),
            "camera": {"height": float(cam.pos[2]), "pitch_deg": math.degrees(cam.pitch),
                       "hfov_deg": math.degrees(2 * math.atan(RENDER_W / 2 / cam.f)), "k1": cam.k1}}
    return out, gt, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--out", type=Path, default=DATA_DIR / "synthetic_cctv")
    ap.add_argument("--gt", type=Path, default=ROOT / "outputs" / "synthetic_cctv_gt")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.gt.mkdir(parents=True, exist_ok=True)
    for i in range(args.count):
        idx = args.seed + i
        rng = np.random.default_rng(1000 + idx)
        img, gt, meta = render(rng, idx)
        name = f"synth_{idx:04d}"
        cv2.imwrite(str(args.out / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (args.gt / f"{name}.json").write_text(json.dumps({"image": f"{name}.jpg", "slots": gt, **meta}, ensure_ascii=False))
        print(f"{name}: 칸 {len(gt)}개, 차 {meta['cars']}대, {meta['light']}")


if __name__ == "__main__":
    main()

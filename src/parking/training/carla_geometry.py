"""Project CARLA world-space parking bays into a rectilinear RGB camera."""

from collections.abc import MutableMapping, Sequence
from math import isfinite, radians, tan


def project_slot(
    corners: Sequence[Sequence[float]],
    world_to_camera: Sequence[Sequence[float]],
    width: int,
    height: int,
    horizontal_fov: float,
    *,
    near_clip: float = 0.1,
    counts: MutableMapping[str, int] | None = None,
) -> list[list[float]] | None:
    """Return the four normalized corners in perimeter order, or skip the whole bay.

    Use the inverse transform of the camera for the frame being labeled. Distances
    are in metres and FOV is in degrees. Projection retains the complete footprint
    even when a vehicle covers it. Occupancy must come from the scene.
    """
    if width <= 0 or height <= 0 or not 0 < horizontal_fov < 180:
        raise ValueError("Expected positive image dimensions and horizontal FOV in (0, 180)")
    if not isfinite(near_clip) or near_clip <= 0:
        raise ValueError("Expected a positive, finite near_clip")
    if len(world_to_camera) != 4 or any(len(row) != 4 for row in world_to_camera):
        raise ValueError("Expected a 4x4 inverse camera transform")
    if len(corners) != 4 or any(len(point) != 3 for point in corners):
        raise ValueError("Expected four xyz corners in perimeter order")

    camera_points = []
    for x, y, z in corners:
        # Unreal camera axes are forward X, right Y, up Z.
        camera_points.append([
            row[0] * x + row[1] * y + row[2] * z + row[3]
            for row in world_to_camera[:3]
        ])

    points = None
    if not all(isfinite(value) for xyz in camera_points for value in xyz):
        reason = "degenerate"
    elif any(forward <= near_clip for forward, _, _ in camera_points):
        reason = "near_plane"
    else:
        focal = width / (2 * tan(radians(horizontal_fov) / 2))
        pixels = [
            (width / 2 + focal * right / forward, height / 2 - focal * up / forward)
            for forward, right, up in camera_points
        ]
        if any(not (0 <= u < width and 0 <= v < height) for u, v in pixels):
            reason = "outside_image"
        else:
            turns = []
            for i in range(4):
                a, b, c = pixels[i - 2], pixels[i - 1], pixels[i]
                turns.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
            if min(turns) > 0 or max(turns) < 0:
                points = [[u / width, v / height] for u, v in pixels]
                reason = "projected"
            else:
                reason = "degenerate"

    if counts is not None:
        counts[reason] = counts.get(reason, 0) + 1
    return points

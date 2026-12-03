"""Dress the Town10HD warehouse courtyard with physical CARLA mesh actors."""

from contextlib import contextmanager
from math import atan2, ceil, cos, degrees, dist, radians, sin


# The stock 0.9.16 mesh uses a white road-paint material. Its vertices are in
# Town04 coordinates instead of being centered on the mesh actor's origin.
PAINT = "RoadLine/Town04LaneMarkings/Town04_MarkingNode_42"
PAINT_LENGTH = 3.799
PAINT_CENTER = (-201.7831, -200.5414)
PAINT_HEADING = 161.695
PAVER = "SideWalk/St_PathWay_Block"
PAVER_SIZE = 2.389
PAVER_CENTER = (1.2082, 0.0)


def _center(cluster, index):
    x, y = cluster["first_bay"]
    yaw = cluster["yaw"]
    angle = radians(yaw)
    offset = cluster["spacing"] * index
    return x - sin(angle) * offset, y + cos(angle) * offset, yaw


def bay_centers(config):
    """Yield world x/y and heading into each bay, in configuration order."""
    for cluster in config["clusters"]:
        for index in range(cluster["count"]):
            yield _center(cluster, index)


def _bay_edges(config):
    """Generate shared side dividers once and leave each aisle end open."""
    for cluster in config["clusters"]:
        if cluster.get("native_markings"):
            continue
        angle = radians(cluster["yaw"])
        dx = cos(angle) * cluster["length"] / 2
        dy = sin(angle) * cluster["length"] / 2
        previous_back = None
        for index in range(cluster["count"] + 1):
            x, y, _ = _center(cluster, index - 0.5)
            back = x + dx, y + dy
            yield (x - dx, y - dy), back
            if previous_back is not None:
                yield previous_back, back
            previous_back = back


@contextmanager
def neighborhood_scene(client, world, config):
    """Register static set dressing for this live session, then remove only it."""
    import carla

    library = world.get_blueprint_library()
    meshes = library.find("static.prop.mesh")
    meshes.set_attribute("mass", "0")
    meshes.set_attribute("role_name", "neighborhood_set")
    ground_guess = config["ground_z"]
    surface_labels = (carla.CityObjectLabel.Ground, carla.CityObjectLabel.Roads,
                      carla.CityObjectLabel.Sidewalks, carla.CityObjectLabel.RoadLines)
    heights = {}

    def ground(x, y):
        key = round(x, 3), round(y, 3)
        if key not in heights:
            hits = world.cast_ray(carla.Location(x, y, ground_guess + 1.5),
                                  carla.Location(x, y, ground_guess - 2))
            hit = next((p for p in hits if p.label in surface_labels), None)
            if hit is None:
                raise RuntimeError(f"Courtyard has no paved surface at ({x:.2f}, {y:.2f})")
            heights[key] = hit.location.z
        return heights[key]

    commands = []

    def mesh(asset, center, yaw, scale, local_center, z):
        a = radians(yaw)
        px, py = (v * scale for v in local_center)
        x = center[0] - (cos(a) * px - sin(a) * py)
        y = center[1] - (sin(a) * px + cos(a) * py)
        path = "/Game/Carla/Static/" + asset + "." + asset.rsplit("/", 1)[-1]
        meshes.set_attribute("mesh_path", path)
        meshes.set_attribute("scale", str(scale))
        pose = carla.Transform(carla.Location(x, y, z), carla.Rotation(yaw=yaw))
        commands.append(carla.command.SpawnActor(meshes, pose))

    for first, last in _bay_edges(config):
        dx, dy = last[0] - first[0], last[1] - first[1]
        center = (first[0] + last[0]) / 2, (first[1] + last[1]) / 2
        paint_z = max(ground(*first), ground(*center), ground(*last)) + 0.012
        mesh(PAINT, center, degrees(atan2(dy, dx)) - PAINT_HEADING,
             dist(first, last) / PAINT_LENGTH, PAINT_CENTER, paint_z)

    for path in config["walkways"]:
        start, end = path["start"], path["end"]
        length = dist(start, end)
        dx, dy = (b - a for a, b in zip(start, end))
        heading = degrees(atan2(dy, dx))
        count = max(1, ceil(length / path["width"]))
        tile_size = length / count
        for i in range(count):
            t = (i + 0.5) / count
            center = start[0] + dx * t, start[1] + dy * t
            mesh(PAVER, center, heading, tile_size / PAVER_SIZE, PAVER_CENTER, ground(*center))

    for prop in config.get("props", []):
        bp = library.find(prop["blueprint"])
        if bp.has_attribute("role_name"):
            bp.set_attribute("role_name", "neighborhood_furniture")
        x, y = prop["location"]
        pose = carla.Transform(carla.Location(x, y, ground(x, y)), carla.Rotation(yaw=prop["yaw"]))
        commands.append(carla.command.SpawnActor(bp, pose))

    actors = []
    try:
        results = client.apply_batch_sync(commands, False)
        actors = [row.actor_id for row in results if not row.has_error()]
        for index, row in enumerate(results, start=1):
            if row.has_error():
                raise RuntimeError(f"Could not place courtyard scenery actor {index}: {row.error}")
        yield actors
    finally:
        if actors:
            client.apply_batch_sync([carla.command.DestroyActor(actor) for actor in actors], False)

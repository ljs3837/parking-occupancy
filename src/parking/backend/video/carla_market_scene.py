"""Open the paved Town05 market square as the northern wing of the parking lot."""

from contextlib import contextmanager


@contextmanager
def open_market_extension(world):
    import carla

    fittings = ("SM_Shop", "SM_Awning", "SM_Pergola", "SM_Container",
                "SM_GlassContainer", "SM_Kiosk", "SM_box", "SM_Bench")
    removed = []
    for obj in world.get_environment_objects(carla.CityObjectLabel.Any):
        p = obj.bounding_box.location
        if not -40.5 <= p.x <= 21:
            continue
        if -79 <= p.y <= -51 and obj.name.startswith(fittings):
            removed.append(obj.id)
        elif -50.5 <= p.y <= -49.3 and obj.name.startswith("BP_RepSpline20_12_Inst_"):
            # These railing panels separate the square from the original parking aisles.
            removed.append(obj.id)
        elif -76 <= p.y <= -52 and obj.name.startswith("BP_Lamppost_tall"):
            # The interior lamps stand in the new bays and drive aisles.
            removed.append(obj.id)
    try:
        world.enable_environment_objects(removed, False)
        yield
    finally:
        world.enable_environment_objects(removed, True)

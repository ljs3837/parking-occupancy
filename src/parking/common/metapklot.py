"""Camera-level COCO spot annotations shared by training and the editor."""

import json
from dataclasses import dataclass, field
from pathlib import Path


CNR_IMAGE_DIRS = ("cnrpark", "cnrpark_subset/cnrpark", "metapklot/cnrpark")
CNR_SOURCE = "CNRPark-EXT"


def cnr_image_location(rel: str) -> tuple[str, str] | None:
    for location in CNR_IMAGE_DIRS:
        if rel.startswith(location + "/"):
            return location, rel[len(location) + 1:]
    return None


def spots_directory(images: Path) -> Path:
    return images.parent / "annotations" / images.name


@dataclass
class SpotImage:
    width: int
    height: int
    # Keep pixel coordinates until the polygons of this image are requested.
    spots: list[tuple[int, list]] = field(default_factory=list)

    def polygons(self) -> list[dict]:
        return [
            {
                "points": [
                    [x / self.width, y / self.height]
                    for x, y in zip(coords[::2], coords[1::2])
                ],
                "status": {0: "not occupied", 1: "occupied"}[category],
                "label": "parking_space",
            }
            for category, coords in self.spots
        ]


def read_spot_index(path: Path) -> dict[str, SpotImage]:
    data = json.loads(path.read_bytes())
    by_name = {}
    by_id = {}
    for image in data["images"]:
        record = SpotImage(image["width"], image["height"])
        by_name[image["file_name"]] = record
        by_id[image["id"]] = record
    for annotation in data["annotations"]:
        record = by_id.get(annotation["image_id"])
        if record is not None:
            record.spots.append((annotation["category_id"], annotation["segmentation"][0]))
    return by_name

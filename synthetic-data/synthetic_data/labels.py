"""COCO and YOLO label formats shared by the synthetic export and the pilot groups.

Kept free of rendering imports so the pilot can use it without loading the generator.
"""

from __future__ import annotations

CATEGORY = {"id": 1, "name": "particle", "supercategory": "none"}


def coco_box(x: float, y: float, box: float) -> list[float]:
    """A ``box`` x ``box`` COCO bbox [x, y, w, h] centred on (x, y)."""
    return [round(x - box / 2, 3), round(y - box / 2, 3), box, box]


def coco_document(description: str, images: list[dict], boxes: list[list[list[float]]]) -> dict:
    """A one-category COCO document; ``boxes[k]`` holds image ``images[k]``'s bboxes."""
    annotations = []
    for image, image_boxes in zip(images, boxes, strict=True):
        for b in image_boxes:
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": image["id"],
                    "category_id": CATEGORY["id"],
                    "bbox": b,
                    "area": float(b[2] * b[3]),
                    "iscrowd": 0,
                }
            )
    return {
        "info": {"description": description},
        "licenses": [],
        "categories": [CATEGORY],
        "images": images,
        "annotations": annotations,
    }


def yolo_label_text(boxes: list[tuple[float, float, float, float]], w: int, h: int) -> str:
    """YOLO label file text for class 0; ``boxes`` are (centre x, centre y, width, height) px."""
    lines = [f"0 {cx / w:.6f} {cy / h:.6f} {bw / w:.6f} {bh / h:.6f}" for cx, cy, bw, bh in boxes]
    return "\n".join(lines) + ("\n" if lines else "")

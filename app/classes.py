from __future__ import annotations

from dataclasses import dataclass
from typing import Final


@dataclass(frozen=True, slots=True)
class ClassInfo:
    id: int
    name_en: str
    short_en: str
    name_ru: str
    short_ru: str
    color: str
    rgb: tuple[int, int, int]
    is_object: bool
    test_iou: float
    test_dice: float


CLASSES: Final[tuple[ClassInfo, ...]] = (
    ClassInfo(0, "Sky", "Sky", "Небо", "Небо", "#808080", (128, 128, 128), False, 91.37, 95.49),
    ClassInfo(1, "Building", "Building", "Здание", "Здание", "#800000", (128, 0, 0), False, 81.71, 89.93),
    ClassInfo(2, "Pole", "Pole", "Столб / опора", "Столб", "#c0c080", (192, 192, 128), True, 18.58, 31.34),
    ClassInfo(3, "Road", "Road", "Дорога", "Дорога", "#804080", (128, 64, 128), False, 94.22, 97.02),
    ClassInfo(4, "Sidewalk", "Sidewalk", "Тротуар", "Тротуар", "#0000c0", (0, 0, 192), False, 80.20, 89.01),
    ClassInfo(5, "Tree", "Tree", "Дерево / растительность", "Дерево", "#808000", (128, 128, 0), False, 76.30, 86.56),
    ClassInfo(6, "SignSymbol", "Sign", "Дорожный знак", "Знак", "#c08080", (192, 128, 128), True, 40.00, 57.14),
    ClassInfo(7, "Fence", "Fence", "Ограждение", "Ограждение", "#404080", (64, 64, 128), True, 38.08, 55.16),
    ClassInfo(8, "Car", "Car", "Автомобиль", "Автомобиль", "#400080", (64, 0, 128), True, 79.90, 88.83),
    ClassInfo(9, "Pedestrian", "Pedestrian", "Пешеход", "Пешеход", "#404000", (64, 64, 0), True, 52.38, 68.75),
    ClassInfo(10, "Bicyclist", "Bicyclist", "Велосипедист", "Велосипедист", "#0080c0", (0, 128, 192), True, 55.91, 71.72),
)

NUM_CLASSES: Final[int] = len(CLASSES)
CLASS_BY_ID: Final[dict[int, ClassInfo]] = {c.id: c for c in CLASSES}
PALETTE: Final[list[tuple[int, int, int]]] = [c.rgb for c in CLASSES]
OBJECT_CLASS_IDS: Final[frozenset[int]] = frozenset(c.id for c in CLASSES if c.is_object)

TEST_METRICS: Final[dict[str, float]] = {
    "miou": 64.42,
    "pixel_accuracy": 90.86,
    "rare_dice": 65.87,
    "sign_dice": 57.14,
    "pedestrian_dice": 68.75,
    "bicyclist_dice": 71.72,
}

SOURCES: Final[tuple[dict[str, str], ...]] = (
    {
        "title": "SegNet-Tutorial: CamVid (11-классовая разметка)",
        "url": "https://github.com/alexgkendall/SegNet-Tutorial",
    },
    {
        "title": "Brostow et al., Segmentation and Recognition Using Structure from Motion Point Clouds (CamVid)",
        "url": "https://doi.org/10.1007/978-3-540-88682-2_5",
    },
    {
        "title": "Feature Pyramid Networks for Object Detection (FPN)",
        "url": "https://arxiv.org/abs/1612.03144",
    },
    {
        "title": "ONNX Runtime: документация и поддерживаемые операторы",
        "url": "https://onnxruntime.ai/docs/",
    },
)


def classes_as_dicts() -> list[dict[str, object]]:

    return [
        {
            "id": c.id,
            "name_en": c.name_en,
            "name_ru": c.name_ru,
            "short_ru": c.short_ru,
            "color": c.color,
            "is_object": c.is_object,
            "test_iou_percent": c.test_iou,
            "test_dice_percent": c.test_dice,
        }
        for c in CLASSES
    ]

"""Conjunto de clases semánticas unificado y mapeo desde los nombres de clase de cada modelo.

Cada segmentador (SegFormer/Cityscapes, Mask2Former/ADE20K, YOLO/COCO, Grounding DINO...) usa sus
propios nombres; aquí los traducimos a un vocabulario común pensado para entorno urbano.
"""
from __future__ import annotations

import re

import numpy as np

# id, nombre, color RGB (paleta tipo Cityscapes)
CLASSES = [
    (0, "unlabeled", (0, 0, 0)),
    (1, "building", (255, 140, 0)),  # naranja: el gris Cityscapes (70,70,70) se pierde sobre piedra
    (2, "vegetation", (107, 142, 35)),
    (3, "vehicle", (0, 0, 142)),
    (4, "traffic_sign", (220, 220, 0)),
    (5, "person", (220, 20, 60)),
    (6, "ground", (128, 64, 128)),
    (7, "pole", (153, 153, 153)),
    (8, "structure", (190, 153, 153)),  # vallas, muros sueltos, bancos...
    (9, "sky", (70, 130, 180)),         # sólo 2D: un punto LiDAR nunca debería ser "cielo"
]
NUM_CLASSES = len(CLASSES)
NAMES = [c[1] for c in CLASSES]
NAME_TO_ID = {c[1]: c[0] for c in CLASSES}
PALETTE = np.array([c[2] for c in CLASSES], dtype=np.uint8)
UNLABELED = 0
SKY = NAME_TO_ID["sky"]

# Nombres exactos (en minúsculas) -> clase unificada. Cubre Cityscapes, ADE20K y COCO.
_EXACT = {
    # Cityscapes
    "road": "ground", "sidewalk": "ground", "terrain": "ground", "building": "building",
    "wall": "structure", "fence": "structure", "pole": "pole", "traffic light": "traffic_sign",
    "traffic sign": "traffic_sign", "vegetation": "vegetation", "sky": "sky", "person": "person",
    "rider": "person", "car": "vehicle", "truck": "vehicle", "bus": "vehicle", "train": "vehicle",
    "motorcycle": "vehicle", "bicycle": "vehicle",
    # COCO extra
    "motorbike": "vehicle", "stop sign": "traffic_sign", "parking meter": "pole", "bench": "structure",
    "fire hydrant": "structure", "boat": "vehicle", "airplane": "vehicle", "potted plant": "vegetation",
    # ADE20K
    "house": "building", "skyscraper": "building", "tower": "building", "edifice": "building",
    "tree": "vegetation", "grass": "vegetation", "plant": "vegetation", "palm": "vegetation",
    "flower": "vegetation", "field": "ground", "floor": "ground", "earth": "ground", "path": "ground",
    "sand": "ground", "dirt track": "ground", "runway": "ground", "van": "vehicle", "minibike": "vehicle",
    "signboard": "traffic_sign", "streetlight": "pole", "railing": "structure", "column": "building",
    "stairs": "structure", "step": "structure", "awning": "building", "roof": "building",
    "window": "building", "door": "building", "church": "building", "chapel": "building",
}

# Si el nombre no está en la tabla, búsqueda por palabras clave (en orden de prioridad).
_KEYWORDS = [
    ("traffic_sign", ["traffic sign", "traffic light", "road sign", "street sign", "signboard", "signal", "sign"]),
    ("building", ["building", "skyscraper", "house", "church", "cathedral", "college", "tower", "facade",
                  "roof", "chapel", "library", "palace", "window", "door"]),
    ("vegetation", ["vegetation", "tree", "bush", "hedge", "grass", "plant", "shrub", "foliage", "lawn"]),
    ("vehicle", ["car", "truck", "bus", "van", "vehicle", "bicycle", "bike", "motorcycle", "train", "tram"]),
    ("person", ["person", "pedestrian", "people", "rider", "man", "woman"]),
    ("pole", ["pole", "lamp post", "streetlight", "lamppost"]),
    ("ground", ["road", "sidewalk", "pavement", "ground", "terrain", "path", "street", "floor", "gravel"]),
    ("structure", ["fence", "wall", "railing", "bench", "barrier", "gate"]),
    ("sky", ["sky"]),
]


def name_to_unified(name: str) -> int:
    """Traduce el nombre de clase de un modelo al id unificado (0 si no hay correspondencia)."""
    n = name.strip().lower().replace("_", " ").replace("-", " ")
    if n in _EXACT:
        return NAME_TO_ID[_EXACT[n]]
    first = n.split(",")[0].strip()  # ADE20K usa "tree, sapling, ..."
    if first in _EXACT:
        return NAME_TO_ID[_EXACT[first]]
    for target, kws in _KEYWORDS:
        if any(re.search(rf"\b{re.escape(k)}s?\b", first) for k in kws):
            return NAME_TO_ID[target]
    return UNLABELED


def build_lut(id2label: dict) -> np.ndarray:
    """Tabla de lookup id_modelo -> id_unificado."""
    max_id = max(int(k) for k in id2label)
    lut = np.zeros(max_id + 1, dtype=np.uint8)
    for k, v in id2label.items():
        lut[int(k)] = name_to_unified(v)
    return lut


def colorize(labels: np.ndarray) -> np.ndarray:
    return PALETTE[np.clip(labels, 0, NUM_CLASSES - 1)]

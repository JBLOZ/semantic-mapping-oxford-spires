"""Segmentadores 2D basados en modelos fundacionales / preentrenados.

Todos devuelven (labels, confidence) con labels en el vocabulario unificado (labels.py) y
confidence en [0, 1], ambos de tamaño HxW de la imagen original.

Backends:
  - segformer     : segmentación semántica densa (SegFormer Cityscapes por defecto). Rápido y cubre
                    edificios, vegetación, suelo, vehículos, señales...
  - yolo          : YOLO11-seg (COCO) -> máscaras de instancia de vehículos, personas, semáforos, stop.
  - yolo_sam      : cajas de YOLO como prompt de SAM 2 -> máscaras de instancia más precisas.
  - grounded_sam  : Grounding DINO (texto libre) + SAM -> vocabulario abierto ("building. tree. car. sign.")
  - hybrid        : segformer para "stuff" (edificio, vegetación, suelo) + yolo_sam encima para "things".
"""
from __future__ import annotations

import numpy as np

from .labels import NAME_TO_ID, build_lut, name_to_unified


def _device(pref: str | None = None) -> str:
    import torch

    if pref:
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"  # GPU Apple (Metal)
    return "cpu"


class Segmenter:
    def __call__(self, image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


# ----------------------------------------------------------------------------- SegFormer / HF semantic seg
class HFSemanticSegmenter(Segmenter):
    def __init__(self, model_name="nvidia/segformer-b2-finetuned-cityscapes-1024-1024", device=None,
                 max_side=1024):
        import torch
        from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

        self.torch = torch
        self.device = _device(device)
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModelForSemanticSegmentation.from_pretrained(model_name).to(self.device).eval()
        self.lut = build_lut(self.model.config.id2label)
        self.max_side = max_side

    def __call__(self, image_rgb):
        torch = self.torch
        h, w = image_rgb.shape[:2]
        inputs = self.processor(images=image_rgb, return_tensors="pt").to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits  # (1, C, h', w')
            logits = torch.nn.functional.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
            prob = logits.softmax(1)[0]
            conf, cls = prob.max(0)
        cls = cls.cpu().numpy()
        return self.lut[np.clip(cls, 0, len(self.lut) - 1)], conf.cpu().numpy().astype(np.float32)


# ----------------------------------------------------------------------------- YOLO (+SAM)
class YoloSegmenter(Segmenter):
    """Instancias COCO con YOLO-seg. Si use_sam=True, refina cada caja con SAM 2 (ultralytics)."""

    def __init__(self, weights="yolo11x-seg.pt", conf=0.35, imgsz=1280, use_sam=False,
                 sam_weights="sam2.1_b.pt", device=None):
        from ultralytics import YOLO

        self.yolo = YOLO(weights)
        self.conf = conf
        self.imgsz = imgsz
        self.device = _device(device)
        self.sam = None
        if use_sam:
            from ultralytics import SAM

            self.sam = SAM(sam_weights)
        self.lut = {i: name_to_unified(n) for i, n in self.yolo.names.items()}

    def __call__(self, image_rgb):
        import cv2

        h, w = image_rgb.shape[:2]
        labels = np.zeros((h, w), np.uint8)
        conf_map = np.zeros((h, w), np.float32)
        bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        res = self.yolo.predict(bgr, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False,
                                retina_masks=True)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return labels, conf_map
        cls = res.boxes.cls.cpu().numpy().astype(int)
        scores = res.boxes.conf.cpu().numpy()
        boxes = res.boxes.xyxy.cpu().numpy()
        keep = np.array([self.lut.get(c, 0) != 0 for c in cls])
        if not keep.any():
            return labels, conf_map
        cls, scores, boxes = cls[keep], scores[keep], boxes[keep]
        if self.sam is not None:
            sres = self.sam(bgr, bboxes=boxes.tolist(), device=self.device, verbose=False)[0]
            masks = sres.masks.data.cpu().numpy().astype(bool)
        else:
            masks = res.masks.data.cpu().numpy().astype(bool)[keep]
        if masks.shape[1:] != (h, w):
            masks = np.stack([cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                              for m in masks])
        # pintar de menor a mayor confianza para que gane la más fiable
        for i in np.argsort(scores):
            m = masks[i]
            labels[m] = self.lut[cls[i]]
            conf_map[m] = scores[i]
        return labels, conf_map


# ----------------------------------------------------------------------------- Grounded SAM (vocabulario abierto)
DEFAULT_PROMPTS = {
    "building": "building", "tree": "vegetation", "bush": "vegetation", "grass": "vegetation",
    "car": "vehicle", "van": "vehicle", "bus": "vehicle", "bicycle": "vehicle",
    "traffic sign": "traffic_sign", "traffic light": "traffic_sign", "person": "person",
    "road": "ground", "pavement": "ground", "lamp post": "pole", "fence": "structure", "sky": "sky",
}


class GroundedSAMSegmenter(Segmenter):
    def __init__(self, prompts: dict | None = None, dino="IDEA-Research/grounding-dino-tiny",
                 sam="facebook/sam-vit-base", box_threshold=0.30, text_threshold=0.25, device=None):
        import torch
        from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor, SamModel,
                                  SamProcessor)

        self.torch = torch
        self.device = _device(device)
        self.prompts = prompts or DEFAULT_PROMPTS
        self.text = ". ".join(self.prompts.keys()) + "."
        self.dproc = AutoProcessor.from_pretrained(dino)
        self.dmodel = AutoModelForZeroShotObjectDetection.from_pretrained(dino).to(self.device).eval()
        self.sproc = SamProcessor.from_pretrained(sam)
        self.smodel = SamModel.from_pretrained(sam).to(self.device).eval()
        self.bt, self.tt = box_threshold, text_threshold

    def _phrase_to_id(self, phrase: str) -> int:
        phrase = phrase.strip().lower()
        for p, cls in self.prompts.items():
            if p in phrase:
                return NAME_TO_ID[cls]
        return name_to_unified(phrase)

    def __call__(self, image_rgb):
        from PIL import Image

        torch = self.torch
        h, w = image_rgb.shape[:2]
        labels = np.zeros((h, w), np.uint8)
        conf_map = np.zeros((h, w), np.float32)
        img = Image.fromarray(image_rgb)
        inputs = self.dproc(images=img, text=self.text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.dmodel(**inputs)
        try:  # el nombre del argumento cambió entre versiones de transformers
            det = self.dproc.post_process_grounded_object_detection(
                out, inputs.input_ids, threshold=self.bt, text_threshold=self.tt, target_sizes=[(h, w)])[0]
        except TypeError:
            det = self.dproc.post_process_grounded_object_detection(
                out, inputs.input_ids, box_threshold=self.bt, text_threshold=self.tt, target_sizes=[(h, w)])[0]
        boxes = det["boxes"].cpu().numpy()
        if len(boxes) == 0:
            return labels, conf_map
        scores = det["scores"].cpu().numpy()
        phrases = det.get("text_labels", det.get("labels"))
        ids = np.array([self._phrase_to_id(str(p)) for p in phrases])
        sin = self.sproc(img, input_boxes=[boxes.tolist()], return_tensors="pt").to(self.device)
        with torch.no_grad():
            sout = self.smodel(**sin, multimask_output=False)
        masks = self.sproc.image_processor.post_process_masks(
            sout.pred_masks.cpu(), sin["original_sizes"].cpu(), sin["reshaped_input_sizes"].cpu())[0]
        masks = masks[:, 0].numpy().astype(bool)
        # cajas grandes (edificios, cielo) primero, objetos pequeños encima
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        for i in np.argsort(-area):
            if ids[i] == 0:
                continue
            m = masks[i]
            labels[m] = ids[i]
            conf_map[m] = scores[i]
        return labels, conf_map


# ----------------------------------------------------------------------------- Híbrido
class HybridSegmenter(Segmenter):
    """SegFormer para clases de fondo + instancias YOLO(+SAM) por encima (vehículos, personas, señales)."""

    def __init__(self, semantic: Segmenter, instances: Segmenter, min_inst_conf=0.4):
        self.sem, self.inst, self.min_conf = semantic, instances, min_inst_conf

    def __call__(self, image_rgb):
        lab, conf = self.sem(image_rgb)
        ilab, iconf = self.inst(image_rgb)
        m = (ilab > 0) & (iconf >= self.min_conf)
        lab = lab.copy()
        conf = conf.copy()
        lab[m] = ilab[m]
        conf[m] = np.maximum(conf[m], iconf[m])
        return lab, conf


def build_segmenter(name: str, device=None, **kw) -> Segmenter:
    name = name.lower()
    if name == "segformer":
        return HFSemanticSegmenter(kw.get("model", "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"), device)
    if name == "yolo":
        return YoloSegmenter(kw.get("yolo_weights", "yolo11x-seg.pt"), device=device)
    if name == "yolo_sam":
        return YoloSegmenter(kw.get("yolo_weights", "yolo11x-seg.pt"), use_sam=True,
                             sam_weights=kw.get("sam_weights", "sam2.1_b.pt"), device=device)
    if name == "grounded_sam":
        return GroundedSAMSegmenter(device=device)
    if name == "hybrid":
        sem = HFSemanticSegmenter(kw.get("model", "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"), device)
        inst = YoloSegmenter(kw.get("yolo_weights", "yolo11x-seg.pt"), use_sam=kw.get("hybrid_sam", True),
                             sam_weights=kw.get("sam_weights", "sam2.1_b.pt"), device=device)
        return HybridSegmenter(sem, inst)
    raise ValueError(f"Backend desconocido: {name}")

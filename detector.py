"""YOLO с постоянным состоянием ByteTrack между кадрами."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from config import (
    BIRD_CLASS_ID, DEVICE, YOLO_CONFIDENCE, YOLO_IMAGE_SIZE,
    YOLO_IOU, YOLO_TRACKER, YOLO_WEIGHTS,
)


@dataclass(frozen=True)
class BirdDetection:
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2 в координатах кадра.
    track_id: int | None
    confidence: float


class BirdDetector:
    def __init__(self, weights: str | Path = YOLO_WEIGHTS, device: str = DEVICE) -> None:
        weights = Path(weights)
        weights.parent.mkdir(parents=True, exist_ok=True)
        # Ultralytics скачает стандартные веса, если файла ещё нет.
        self.model = YOLO(str(weights))
        if self.model.names.get(BIRD_CLASS_ID) != "bird":
            raise ValueError("Нужна COCO-модель YOLO с классом 14 'bird'")
        self.device = device

    def detect(self, frame: np.ndarray) -> list[BirdDetection]:
        results = self.model.track(
            source=frame,
            persist=True,
            classes=[BIRD_CLASS_ID],
            conf=YOLO_CONFIDENCE,
            iou=YOLO_IOU,
            imgsz=YOLO_IMAGE_SIZE,
            tracker=YOLO_TRACKER,
            device=self.device,
            verbose=False,
        )
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []
        coordinates = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().tolist()
        ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(boxes)
        return [
            BirdDetection(tuple(int(v) for v in bbox), track_id, float(confidence))
            for bbox, track_id, confidence in zip(coordinates, ids, confidences)
        ]

"""Кропы, безопасные имена файлов и CSV-журнал распознаваний."""

import csv
from datetime import datetime, timezone
import math
import os
from functools import lru_cache
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bird_names import russian_name


@lru_cache(maxsize=1)
def _label_font() -> ImageFont.FreeTypeFont:
    # Системные шрифты с кириллицей для Windows, Linux и macOS.
    fonts = (
        Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "arial.ttf",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
        "DejaVuSans.ttf",
    )
    for font in fonts:
        try:
            return ImageFont.truetype(str(font), 17)
        except OSError:
            continue
    raise RuntimeError("Не найден шрифт с кириллицей. Установите Arial или DejaVu Sans.")


@lru_cache(maxsize=512)
def _label_image(text: str, color: tuple[int, int, int]) -> np.ndarray:
    font = _label_font()
    left, top, right, bottom = font.getbbox(text)
    image = Image.new("RGB", (right - left + 8, bottom - top + 8), (25, 25, 25))
    ImageDraw.Draw(image).text((4 - left, 4 - top), text, font=font, fill=color[::-1])
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def draw_label(
    frame: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int],
) -> None:
    """Накладывает кириллическую подпись над рамкой, не конвертируя весь кадр."""
    label = _label_image(text, color)
    height, width = frame.shape[:2]
    x = max(0, min(x, width - label.shape[1]))
    y = max(0, min(y - label.shape[0], height - label.shape[0]))
    h, w = min(label.shape[0], height - y), min(label.shape[1], width - x)
    frame[y:y + h, x:x + w] = label[:h, :w]


def crop_bird(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    padding: float = 0.10,
) -> np.ndarray | None:
    """Добавляет отступ, обрезает координаты по границам кадра."""
    if padding < 0:
        raise ValueError("Отступ не может быть отрицательным")
    x1, y1, x2, y2 = bbox
    if x2 <= x1 or y2 <= y1:
        return None
    height, width = frame.shape[:2]
    dx, dy = (x2 - x1) * padding, (y2 - y1) * padding
    left, top = max(0, math.floor(x1 - dx)), max(0, math.floor(y1 - dy))
    right, bottom = min(width, math.ceil(x2 + dx)), min(height, math.ceil(y2 + dy))
    if right <= left or bottom <= top:
        return None
    return frame[top:bottom, left:right].copy()


def save_bird(
    crop: np.ndarray,
    species: str,
    track_id: int,
    output_dir: Path,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    # Unicode-имена совместимы с Windows; tofile поддерживает кириллицу в пути.
    safe_name = re.sub(r"[^\w-]+", "_", russian_name(species)).strip("_")[:120] or "unknown"
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    path = output_dir / f"{safe_name}_track_{track_id}_{timestamp}.jpg"
    success, encoded = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not success:
        raise OSError(f"Не удалось закодировать изображение: {path}")
    encoded.tofile(str(path))
    return path


def log_result(
    log_path: Path,
    track_id: int,
    species: str,
    candidate: str,
    probability: float,
    detection_confidence: float,
    bbox: tuple[int, int, int, int],
    image_path: Path,
) -> None:
    """Одна строка на классифицированный track_id; координаты локальны кадру."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not log_path.exists() or log_path.stat().st_size == 0
    with log_path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        if write_header:
            writer.writerow([
                "timestamp_utc", "track_id", "species", "best_candidate",
                "bioclip_probability", "yolo_confidence", "x1", "y1", "x2", "y2",
                "image_path", "species_ru", "best_candidate_ru",
            ])
        writer.writerow([
            datetime.now(timezone.utc).isoformat(), track_id, species, candidate,
            f"{probability:.6f}", f"{detection_confidence:.6f}", *bbox, str(image_path),
            russian_name(species), russian_name(candidate),
        ])

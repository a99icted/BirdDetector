"""Запуск: python main.py. Завершение: q в окне просмотра или Ctrl+C."""

from datetime import datetime, timezone
import logging
from time import perf_counter
from uuid import uuid4

import cv2
import torch

from bird_names import russian_name
from capture import ScreenCapture
from classifier import BirdClassifier
from config import (
    BIOCLIP_CONFIDENCE, CROP_PADDING, DEVICE, MONITOR, OUTPUT_DIR, WINDOW_NAME,
)
from detector import BirdDetector
from utils import crop_bird, draw_label, log_result, save_bird

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # Отдельная папка сеанса исключает смешивание track_id после перезапуска.
    session_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    session_dir = OUTPUT_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Устройство: %s; результаты: %s", DEVICE, session_dir)
    if DEVICE == "cuda":
        logger.info("Видеокарта: %s; CUDA: %s", torch.cuda.get_device_name(0), torch.version.cuda)
    else:
        logger.warning("CUDA недоступна в PyTorch %s: модели будут работать на CPU", torch.__version__)
    logger.info("Загрузка моделей. При первом запуске требуется интернет.")
    detector = BirdDetector()
    classifier = BirdClassifier()
    seen_ids: set[int] = set()
    # track_id -> (отображаемый вид, вероятность); даже Unknown не повторяется.
    predictions: dict[int, tuple[str, float]] = {}

    try:
        with ScreenCapture(MONITOR) as capture:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            while True:
                started = perf_counter()
                frame = capture.grab()
                detections = detector.detect(frame)
                # Сохраняем исходный кадр чистым для всех кропов текущей итерации.
                display = frame.copy()
                for detection in detections:
                    track_id = detection.track_id
                    if track_id is not None and track_id not in seen_ids:
                        crop = crop_bird(frame, detection.bbox, CROP_PADDING)
                        if crop is not None:
                            # Отмечаем до вызова модели: повторной классификации
                            # этого ID не будет даже при ошибке обработки.
                            seen_ids.add(track_id)
                            predictions[track_id] = ("Error", 0.0)
                            try:
                                candidate, probability = classifier.classify(crop)
                                species = candidate if probability >= BIOCLIP_CONFIDENCE else "Unknown"
                                predictions[track_id] = (species, probability)
                                image_path = save_bird(crop, species, track_id, session_dir)
                                log_result(
                                    session_dir / "results.csv", track_id, species,
                                    candidate, probability, detection.confidence,
                                    detection.bbox, image_path,
                                )
                                logger.info(
                                    "ID %s: %s (кандидат: %s, p=%.3f)",
                                    track_id, russian_name(species), russian_name(candidate), probability,
                                )
                            except Exception:
                                logger.exception("Ошибка обработки птицы ID %s", track_id)

                    species, probability = predictions.get(track_id, ("Tracking", 0.0))
                    x1, y1, x2, y2 = detection.bbox
                    color = (0, 200, 0) if species not in {"Unknown", "Tracking", "Error"} else (0, 180, 255)
                    cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                    id_text = str(track_id) if track_id is not None else "ожидание"
                    label = f"ID {id_text}: {russian_name(species)}"
                    if track_id in predictions:
                        label += f" {probability:.1%}"
                    draw_label(display, label, x1, y1 - 8, color)

                fps = 1.0 / max(perf_counter() - started, 1e-6)
                cv2.putText(
                    display, f"FPS: {fps:.1f} | {DEVICE} | q: quit", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA,
                )
                cv2.imshow(WINDOW_NAME, display)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
    except KeyboardInterrupt:
        logger.info("Остановка пользователем")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

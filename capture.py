"""Быстрый захват экрана. Кадры по умолчанию имеют порядок каналов BGR."""

import cv2
import mss
import numpy as np


class ScreenCapture:
    def __init__(self, monitor: int | dict[str, int] = 1) -> None:
        self._sct = mss.MSS()
        try:
            if isinstance(monitor, int):
                if not 0 <= monitor < len(self._sct.monitors):
                    raise ValueError(f"Монитор {monitor} не найден: {self._sct.monitors}")
                self.monitor = dict(self._sct.monitors[monitor])
            else:
                keys = {"left", "top", "width", "height"}
                if set(monitor) != keys or any(
                    not isinstance(value, int) for value in monitor.values()
                ):
                    raise ValueError("Область должна содержать целые left, top, width, height")
                self.monitor = dict(monitor)
            if self.monitor["width"] <= 0 or self.monitor["height"] <= 0:
                raise ValueError("Размеры области захвата должны быть положительными")
        except Exception:
            self.close()
            raise

    def grab(self, rgb: bool = False) -> np.ndarray:
        """Возвращает независимый непрерывный BGR- или RGB-массив uint8."""
        bgra = np.asarray(self._sct.grab(self.monitor))
        conversion = cv2.COLOR_BGRA2RGB if rgb else cv2.COLOR_BGRA2BGR
        return cv2.cvtColor(bgra, conversion)

    def close(self) -> None:
        self._sct.close()

    def __enter__(self) -> "ScreenCapture":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def print_monitors() -> None:
    """Показывает номера MSS и геометрию без загрузки нейросетей."""
    with mss.MSS() as sct:
        for index, monitor in enumerate(sct.monitors):
            name = "Весь рабочий стол" if index == 0 else f"Монитор MSS {index}"
            print(
                f"{index}: {name} | {monitor['width']}x{monitor['height']} | "
                f"left={monitor['left']}, top={monitor['top']}"
            )
    print("Укажите нужный номер в config.py: MONITOR = 2 (например).")
    print("Нумерация MSS может отличаться от номеров в настройках Windows.")


if __name__ == "__main__":
    print_monitors()

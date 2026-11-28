"""Zero-shot классификация BioCLIP 2 с кэшированием текстовых признаков."""

from collections.abc import Sequence

import cv2
import numpy as np
import open_clip
from PIL import Image
import torch
import torch.nn.functional as F

from config import BIOCLIP_MODEL, BIRD_SPECIES, DEVICE, MODELS_DIR, TEXT_TEMPLATE


class BirdClassifier:
    def __init__(
        self,
        labels: Sequence[str] = BIRD_SPECIES,
        device: str = DEVICE,
    ) -> None:
        self.labels = tuple(labels)
        if len(self.labels) < 2 or any(not label.strip() for label in self.labels):
            raise ValueError("Укажите минимум два непустых названия видов")
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("Названия видов не должны повторяться")
        self.device = torch.device(device)
        cache_dir = MODELS_DIR / "bioclip"
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            BIOCLIP_MODEL, device=self.device, cache_dir=str(cache_dir),
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(BIOCLIP_MODEL, cache_dir=str(cache_dir))
        # Небольшие пакеты ограничивают расход памяти для сотен видов.
        # Готовые признаки остаются в кэше на весь сеанс.
        text_features = []
        with torch.inference_mode():
            for start in range(0, len(self.labels), 32):
                tokens = self.tokenizer([
                    TEXT_TEMPLATE.format(label) for label in self.labels[start:start + 32]
                ]).to(self.device)
                features = self.model.encode_text(tokens).float()
                text_features.append(F.normalize(features, dim=-1))
            self.text_features = torch.cat(text_features, dim=0)

    @torch.inference_mode()
    def classify(self, crop_image: np.ndarray) -> tuple[str, float]:
        """Принимает BGR-кроп; возвращает лучший вид и softmax-вероятность.

        Это относительная оценка среди labels, а не калиброванная вероятность
        правильности определения или проверка наличия неизвестного вида.
        """
        if crop_image.size == 0 or crop_image.ndim != 3 or crop_image.shape[2] != 3:
            raise ValueError("Ожидается непустой BGR-кроп с тремя каналами")
        rgb = cv2.cvtColor(crop_image, cv2.COLOR_BGR2RGB)
        image = self.preprocess(Image.fromarray(rgb)).unsqueeze(0).to(self.device)
        image_features = F.normalize(self.model.encode_image(image).float(), dim=-1)
        logits = self.model.logit_scale.exp().float() * image_features @ self.text_features.T
        probabilities = logits.softmax(dim=-1)[0]
        best_index = int(probabilities.argmax().item())
        return self.labels[best_index], float(probabilities[best_index].item())

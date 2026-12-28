import io
import logging
from fastapi import Request
from functools import lru_cache

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoProcessor

logger = logging.getLogger("postcard_encoder")
MODEL_ID = "google/siglip-base-patch16-384"

def _extract_feature_tensor(output) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    return output[0]

class QueryEncoder:
    def __init__(self, model_id: str = MODEL_ID) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Loading SigLIP query encoder ({model_id}) on {self.device}...")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device)
        self.model.eval()




    @torch.inference_mode()
    def encode_text(self, query: str) -> list[float]:
        inputs = self.processor(
            text=[query],
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        features = _extract_feature_tensor(self.model.get_text_features(**inputs))
        normalized = F.normalize(features, p=2, dim=-1)
        return normalized[0].cpu().tolist()

    @torch.inference_mode()
    def encode_image(self, image_bytes: bytes) -> list[float]:
        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb_img = img.convert("RGB")
        inputs = self.processor(
            images=[rgb_img],
            return_tensors="pt",
        ).to(self.device)
        features = _extract_feature_tensor(self.model.get_text_features(**inputs))
        normalized = F.normalize(features, p=2, dim=-1)
        return normalized[0].cpu().tolist()

def get_encoder(request: Request) -> QueryEncoder:
    return request.app.state.encoder

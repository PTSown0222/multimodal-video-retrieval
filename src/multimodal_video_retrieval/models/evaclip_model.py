import torch
import open_clip
from PIL import Image
from typing import List, Union
from models.base_model import BaseModel

class EvaClipModel(BaseModel):
    """
    EVA-CLIP model wrapper using open_clip.
    Inherits from BaseModel to provide a standardized encoding interface.
    """
    
    def __init__(
        self,
        model_name: str,
        pretrained: str = "merged2b_s8B_b131k",
        device: str = None
    ):
        super().__init__(device)
        # Disable cuDNN workspace allocation failures on busy GPUs
        torch.backends.cudnn.enabled = False
        
        self.model, _, self.processor = open_clip.create_model_and_transforms(
            model_name, 
            pretrained=pretrained,
            device=self.device
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)
        
        # Bắt lỗi số chiều an toàn cho tensor rỗng
        try:
            if hasattr(self.model, "text_projection") and self.model.text_projection is not None:
                self.dim = self.model.text_projection.shape[1]
            else:
                self.dim = self.model.visual.output_dim
        except Exception:
            self.dim = 512

    @torch.no_grad()
    def encode_images(self, images: List[Image.Image]) -> torch.Tensor:
        image_tensors = torch.stack([self.processor(img) for img in images]).to(self.device)
        image_features = self.model.encode_image(image_tensors)
        return image_features / image_features.norm(p=2, dim=-1, keepdim=True)

    @torch.no_grad()
    def encode_text(self, text: Union[str, List[str]]) -> torch.Tensor:
        if isinstance(text, str):
            text = [text]
            
        text_tokens = self.tokenizer(text).to(self.device)
        text_features = self.model.encode_text(text_tokens)
        return text_features / text_features.norm(p=2, dim=-1, keepdim=True)

    @torch.no_grad()
    def encode_images_batches(self, images: List[Image.Image], batch_size: int = 64) -> torch.Tensor:
        """Encodes images in batches safely without CUDA Out Of Memory errors."""
        if not images:
            return torch.empty((0, self.dim), device=self.device)
            
        all_features = []
        for i in range(0, len(images), batch_size):
            batch_images = images[i : i + batch_size]
            batch_features = self.encode_images(batch_images)
            
            all_features.append(batch_features.cpu())
            
        return torch.cat(all_features, dim=0)

    @torch.no_grad()
    def encode_text_batches(self, text: Union[str, List[str]], batch_size: int = 256) -> torch.Tensor:
        """Encodes text queries in batches safely without CUDA Out Of Memory errors."""
        if isinstance(text, str):
            text = [text]
            
        if not text:
            return torch.empty((0, self.dim), device=self.device)
            
        all_features = []
        for i in range(0, len(text), batch_size):
            batch_texts = text[i : i + batch_size]
            batch_features = self.encode_text(batch_texts)
            
            all_features.append(batch_features.cpu())
            
        return torch.cat(all_features, dim=0)
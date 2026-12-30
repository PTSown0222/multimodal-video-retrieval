"""Self-contained CLIP wrapper (open_clip) — image AND text encoding, L2-normalized."""

import torch
import open_clip
from PIL import Image
from typing import List, Union
from models.base_model import BaseModel
from config import MainConfig 

class ClipModel(BaseModel):
    """
    OpenCLIP model wrapper for video/image retrieval tasks.
    Inherits from BaseModel to provide a standardized encoding interface.
    """
    
    def __init__(
        self,
        model_name: str,
        pretrained: str,
        device: str = None
    ):
        """
        Initializes the OpenCLIP model, image processor, and tokenizer.
        """
        super().__init__(device)
        
        torch.backends.cudnn.enabled = False
        
        self.model, _, self.processor = open_clip.create_model_and_transforms(
            model_name, 
            pretrained=pretrained,
            device=self.device
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)

    @torch.no_grad()
    def encode_images(self, images: List[Image.Image]) -> torch.Tensor:
        """
        Encodes a list of image frames into L2-normalized vector embeddings.
        
        Args:
            images (List[Image.Image]): A list of PIL Image objects to be processed.
            
        Returns:
            torch.Tensor: L2-normalized image feature tensor on the selected device.
        """
        image_tensors = torch.stack([self.processor(img) for img in images]).to(self.device)
        image_features = self.model.encode_image(image_tensors)
        
        return image_features / image_features.norm(p=2, dim=-1, keepdim=True)

    @torch.no_grad()
    def encode_text(self, text: Union[str, List[str]]) -> torch.Tensor:
        """
        Encodes input text into L2-normalized vector embeddings.
        
        Args:
            text (Union[str, List[str]]): A single text query or a list of text queries.
            
        Returns:
            torch.Tensor: L2-normalized text feature tensor on the selected device.
        """
        if isinstance(text, str):
            text = [text]
            
        text_tokens = self.tokenizer(text).to(self.device)
        text_features = self.model.encode_text(text_tokens)
        
        return text_features / text_features.norm(p=2, dim=-1, keepdim=True)
    
    @torch.no_grad()
    def encode_images_batches(self, images: List[Image.Image], batch_size: int = 64) -> torch.Tensor:
        """
        Encodes a large list of images by splitting them into batches to prevent OOM errors.
        
        Args:
            images (List[Image.Image]): Full list of PIL Image frames from the video.
            batch_size (int): Number of frames to process in a single forward pass.
            
        Returns:
            torch.Tensor: Concatenated L2-normalized image embeddings.
        """
        if not images:
            return torch.empty((0, self.model.visual.output_dim), device=self.device)
            
        all_features = []
        for i in range(0, len(images), batch_size):
            batch_images = images[i : i + batch_size]
            
            # Sử dụng lại hàm encode_images đơn lẻ cho từng cụm nhỏ đã cắt
            batch_features = self.encode_images(batch_images)
            all_features.append(batch_features)
            
        # Gộp các tensor batch theo chiều dọc (dim=0)
        return torch.cat(all_features, dim=0)

    @torch.no_grad()
    def encode_text_batches(self, text: Union[str, List[str]], batch_size: int = 256) -> torch.Tensor:
        """
        Encodes a large list of text queries or subtitles by splitting them into batches.
        
        Args:
            text (Union[str, List[str]]): A single query or a massive list of string inputs.
            batch_size (int): Number of text strings to process in a single forward pass.
            
        Returns:
            torch.Tensor: Concatenated L2-normalized text embeddings.
        """
        if isinstance(text, str):
            text = [text]
            
        if not text:
            return torch.empty((0, self.model.text_projection.shape[1]), device=self.device)
            
        all_features = []
        for i in range(0, len(text), batch_size):
            batch_texts = text[i : i + batch_size]
            
            batch_features = self.encode_text(batch_texts)
            all_features.append(batch_features)
            
        return torch.cat(all_features, dim=0)


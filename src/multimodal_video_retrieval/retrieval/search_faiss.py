"""
uv run python -m retrieve.search_faiss --model-type siglip2 --query "a person riding a motorcycle"
uv run python -m retrieve.search_faiss --model-type mobile_clip --query "a person riding a motorcycle"
uv run python -m retrieve.search_faiss --model-type clip --query "a person riding a motorcycle"
"""
import argparse
import logging
import os
from pathlib import Path
import faiss
import numpy as np
import torch
#from langdetect import detect

from config import MainConfig
from models.clip_model import ClipModel
from models.mobile_clip_model import MobileCLIP
from models.siglip2_model import Siglip2Model

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

MODEL_DIMS = {
    "clip": 512,
    "mobile_clip": 512,
    "siglip2": 768,
}

_MODEL_PRETRAINED = {
    "clip": "outputs/models/clip/models--laion--CLIP-ViT-B-32-laion2B-s34B-b79K/snapshots/1a25a446712ba5ee05982a381eed697ef9b435cf/open_clip_model.safetensors",
    "mobile_clip": "outputs/models/mobile_clip/models--timm--MobileCLIP2-S0-OpenCLIP/snapshots/095906d28bf54d7584dc411e8ffe448f34289e05/open_clip_model.safetensors",
    "siglip2": "outputs/models/siglip2/models--timm--ViT-B-16-SigLIP2-256/snapshots/fb14461786ff5cd7b18210817522546f28c7143a/open_clip_model.safetensors",
}

class FaissProcess:
    def __init__(
        self,
        model_type: str = "siglip2",
        bin_file: str = None,
        npz_dir: str = None,
        device: str = "mps",
        translater=None,
    ):
        self.device = device
        self.translater = translater
        self.model_type = model_type.lower()
        self.cfg = MainConfig()
        self.expected_dim = MODEL_DIMS.get(self.model_type)

        # 1. Khởi tạo Vision Model
        logger.info(f"Đang khởi tạo model [{self.model_type}] (Dim chuẩn: {self.expected_dim}) trên device [{self.device}]...")
        if self.model_type == "clip":
            clip_cfg = self.cfg.get_model("clip")
            self.model = ClipModel(
                model_name=clip_cfg.model_name,
                pretrained=_MODEL_PRETRAINED["clip"],
                device=self.device,
            )
        elif self.model_type in ["mobile_clip", "mobileclip"]:
            mobile_cfg = self.cfg.get_model("mobile_clip")
            self.model = MobileCLIP(
                model_name=mobile_cfg.model_name,
                pretrained=_MODEL_PRETRAINED["mobile_clip"],
                device=self.device,
            )
        elif self.model_type in ["siglip2", "siglip"]:
            self.model = Siglip2Model(
                model_name="ViT-B-16-SigLIP2-256",
                pretrained=_MODEL_PRETRAINED["siglip2"],
                device=self.device,
            )
        else:
            raise ValueError(f"Không hỗ trợ mô hình: {self.model_type}")

        # 2. Khởi tạo FAISS Index (Tự động fallback thư mục npz theo model_type nếu không truyền vào)
        if bin_file and Path(bin_file).exists():
            logger.info(f"Đang đọc index FAISS từ file nhị phân: {bin_file}")
            self.index = self.load_bin_file(bin_file)
        else:
            if not npz_dir:
                npz_dir = f"outputs/img_embddings/index_shards_{self.model_type}"
            if not Path(npz_dir).exists():
                raise FileNotFoundError(f"Không tìm thấy file bin hoặc thư mục shard: {npz_dir}")
            logger.info(f"Đang build index FAISS từ thư mục NPZ: {npz_dir}")
            self.index = self.build_index_from_npz(npz_dir)

        # 3. Kiểm tra tính khớp số chiều (Dimension Assertion)
        if self.index.d != self.expected_dim:
            raise ValueError(
                f"LỆCH SỐ CHIỀU: FAISS Index đang có dim={self.index.d}, "
                f"nhưng model '{self.model_type}' yêu cầu dim={self.expected_dim}! "
                f"Hãy kiểm tra lại thư mục NPZ/Bin truyền vào."
            )

        logger.info(f"FaissProcess hoàn tất kiểm tra. Dim={self.index.d} | Tổng vectors={self.index.ntotal}")

    def load_bin_file(self, bin_file: str):
        try:
            index = faiss.read_index(bin_file)
            if self.device == "cuda" and hasattr(faiss, "StandardGpuResources"):
                try:
                    res = faiss.StandardGpuResources()
                    index = faiss.index_cpu_to_gpu(res, 0, index)
                except Exception as e:
                    logger.warning(f"Không thể chuyển index sang GPU: {e}")
            return index
        except Exception as e:
            logger.error(f"Lỗi khi đọc file FAISS: {e}")
            raise

    def build_index_from_npz(self, npz_dir: str):
        vectors = []
        for npz_path in sorted(Path(npz_dir).glob("*.npz")):
            data = np.load(npz_path)
            embs = data["embeddings"].astype(np.float32)
            vectors.append(embs)

        if not vectors:
            raise RuntimeError(f"Không tìm thấy file .npz nào trong {npz_dir}")

        matrix = np.vstack(vectors).astype(np.float32)
        faiss.normalize_L2(matrix)

        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        return index

    def normalize(self, x: np.ndarray):
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        norm[norm == 0] = 1e-12
        return x / norm

    def image_search(self, id_query: int, k: int = 10):
        query_feats = self.index.reconstruct(int(id_query)).reshape(1, -1).astype(np.float32)
        query_feats = self.normalize(query_feats)

        scores, idx_image = self.index.search(query_feats, k=k)
        return scores.flatten(), idx_image.flatten()

    def text_search(self, text: str, k: int = 10):
        if self.translater:
            try:
                if detect(text) == "vi":
                    text = self.translater(text)
            except Exception:
                pass

        with torch.no_grad():
            text_features = self.model.encode_text(text)
            if hasattr(text_features, "cpu"):
                text_features = text_features.cpu().numpy()

        text_features = text_features.astype(np.float32).reshape(1, -1)
        text_features = self.normalize(text_features)

        # Kiểm tra an toàn trước khi search
        if text_features.shape[1] != self.index.d:
            raise ValueError(
                f"Shape mismatch: Query vector ({text_features.shape[1]}) != FAISS index ({self.index.d})"
            )

        scores, idx_image = self.index.search(text_features, k=k)
        return scores.flatten(), idx_image.flatten()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FAISS Retrieval CLI")
    parser.add_argument("--model-type", default="siglip2", choices=["siglip2", "clip", "mobile_clip"])
    parser.add_argument("--bin", default=None, help="Đường dẫn file .bin (tùy chọn)")
    parser.add_argument("--npz-dir", default=None, help="Thư mục chứa shard npz")
    parser.add_argument("--device", default="mps", choices=["mps", "cuda", "cpu"])
    parser.add_argument("--query", default="a person riding a motorcycle")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    # Xác định ưu tiên: Nếu người dùng truyền --bin, dùng nó. Nếu không, check file mặc định trong thư mục dict/
    target_bin = args.bin if args.bin else f"dict/{args.model_type}_cosine.bin"
    target_npz = args.npz_dir or f"outputs/img_embddings/index_shards_{args.model_type}"

    bin_to_use = target_bin if Path(target_bin).exists() else None
    npz_to_use = target_npz if not bin_to_use else None

    engine = FaissProcess(
        model_type=args.model_type,
        bin_file=bin_to_use,
        npz_dir=npz_to_use,
        device=args.device,
    )

    scores, ids = engine.text_search(args.query, k=args.top_k)

    print("\n" + "=" * 50)
    print(f"KẾT QUẢ TÌM KIẾM [{args.model_type.upper()}] CHO: '{args.query}'")
    print("=" * 50)
    for rank, (s, idx) in enumerate(zip(scores, ids), start=1):
        print(f"Top {rank} | Score: {s:.4f} | Index ID: {idx}")
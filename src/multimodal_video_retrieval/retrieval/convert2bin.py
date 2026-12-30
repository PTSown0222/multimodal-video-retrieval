import os
import glob
import json
import faiss
import numpy as np
from tqdm import tqdm
from pathlib import Path

MODELS_CONFIG = {
    "clip": {
        "dir": "outputs/img_embddings/index_shards_clip", 
        "dim": 512, 
        "bin_output": "dict/clip_cosine.bin",
        "map_output": "dict/clip_map.json"
    },
    "mobile_clip": {
        "dir": "outputs/img_embddings/index_shards_mobile_clip", 
        "dim": 512, 
        "bin_output": "dict/mobile_clip_cosine.bin",
        "map_output": "dict/mobile_clip_map.json"
    },
    "siglip2": {
        "dir": "outputs/img_embddings/index_shards_siglip2", 
        "dim": 768, 
        "bin_output": "dict/siglip2_cosine.bin",
        "map_output": "dict/siglip2_map.json"
    }
}

def convert_features_to_bin():
    os.makedirs("dict", exist_ok=True)
    for model_name, config in MODELS_CONFIG.items():
        features_dir = config["dir"]
        feature_shape = config["dim"]
        output_bin = config["bin_output"]
        output_map = config["map_output"]

        if not os.path.exists(features_dir):
            print(f"Bỏ qua [{model_name}]: Không tìm thấy thư mục {features_dir}")
            continue

        print(f"\nBắt đầu build FAISS Index cho mô hình: [{model_name}] (Dim: {feature_shape})...")
        
        index = faiss.IndexFlatIP(feature_shape)
        mapping_list = []  # Danh sách mapping: ID FAISS -> metadata của frame
        total_added = 0
        
        npz_files = sorted(glob.glob(os.path.join(features_dir, '**', '*.npz'), recursive=True))
        
        if not npz_files:
            print(f"Cảnh báo: Không tìm thấy file .npz nào trong {features_dir}")
            continue

        for feature_path in tqdm(npz_files, desc=f"Processing {model_name}"):
            try:
                data = np.load(feature_path, allow_pickle=True)
                if "embeddings" not in data:
                    continue
                
                feats = data["embeddings"].astype(np.float32)
                if len(feats.shape) == 1:
                    feats = feats.reshape(1, -1)
                
                # Chuẩn hóa L2 để tìm kiếm Cosine Similarity
                faiss.normalize_L2(feats)
                index.add(feats)

                # Lấy thêm thông tin video_id, timestamp và frame_ids
                video_id = Path(feature_path).stem
                ts_ms = data["ts_ms"] if "ts_ms" in data else [0] * len(feats)
                frame_ids = data["frame_ids"] if "frame_ids" in data else [f"k_{i+1:05d}" for i in range(len(feats))]

                # Lưu map index tương ứng 1-1 với thứ tự add vào FAISS
                for f_id, ts in zip(frame_ids, ts_ms):
                    mapping_list.append({
                        "faiss_id": total_added,
                        "video_id": video_id,
                        "frame_id": str(f_id),
                        "ts_ms": int(ts)
                    })
                    total_added += 1

            except Exception as e:
                print(f"Lỗi khi đọc file {feature_path}: {e}")

        if total_added > 0:
            # 1. Lưu FAISS Vector Bin
            faiss.write_index(index, output_bin)
            
            # 2. Lưu Mapping JSON đi kèm
            with open(output_map, "w", encoding="utf-8") as f:
                json.dump(mapping_list, f, ensure_ascii=False)
                
            print(f"Thành công! Đã lưu {total_added} vectors vào: {output_bin}")
            print(f"Đã lưu file ID Mapping vào: {output_map}")
        else:
            print(f"Cảnh báo: Không có vector nào được thêm cho mô hình {model_name}.")

if __name__ == "__main__":
    convert_features_to_bin()
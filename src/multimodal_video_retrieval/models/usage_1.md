# How to download and run model hub

## Model Hub to experiments
```python
_MODEL_HUB = [
    {"model_name": "MobileCLIP2-S4", "pretrained": "datacomp"},
    {"model_name": "google/siglip2-base-patch16-224", "pretrained": "webli"},
    {"model_name": "ViT-B-32", "pretrained": "laion2b_s34b_b79k"},
    {"model_name": "EVA02-CLIP-B-16", "pretrained": "merged2b_s8B_b131k"}
]
```

## Run
```shell
# test local with small model
uv run python models/run.py --model mobile_clip
or
uv run python models/run.py --model mobile_clip --name MobileCLIP2-S0 --pretrained dfndr2b
or
bash scripts/run_model.sh mobile_clip MobileCLIP2-S0 dfndr2b
```
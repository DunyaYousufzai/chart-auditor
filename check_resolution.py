from transformers import AutoProcessor
from PIL import Image

p = AutoProcessor.from_pretrained("./chart-auditor-model")
img = Image.open("arxiv_datikz_00005_054572.png").convert("RGB")
print("original size:", img.size)

out = p.image_processor(images=img, return_tensors="pt")
t, h, w = out["image_grid_thw"][0].tolist()
patch = p.image_processor.patch_size
merge = p.image_processor.merge_size
print("size the model really sees:", w * patch, "x", h * patch)
print("image tokens:", h * w // (merge ** 2))
print("settings:", p.image_processor.size)
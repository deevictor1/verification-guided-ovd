
"""
CONSOLIDATED RECOVERY + BLOCK 24e RERUN AT N=200

Rebuilds live kernel state from a fresh Kaggle session (Swin-B),
then reruns Block 24e at N=200 per cell (N=2400 total) instead
of the N=50 per cell (N=600 total) version already completed,
to match the statistical power of the original tiny-era result
before treating the sign reversal as dissertation-ready.

Every block below is copied verbatim from cratt-rq1-new.ipynb.
Only the final Block 24e cell has N_EVAL and CHECKPOINT_DIR
changed (50 -> 200, new checkpoint folder so it doesn't collide
with or silently reuse the existing N=50 checkpoints).
"""

# ====================================================================
# BLOCK 1: Environment Setup
# ====================================================================
# ============================================================
# BLOCK 1: Environment Setup
# CRATTT Clean Implementation
# ============================================================

# --- 1.1 Install Required Libraries ---
!pip install imagecorruptions -q
!pip install wandb -q
!pip install pycocotools -q
!pip install ultralytics -q

# --- 1.2 Core Imports ---
import os
import sys
import random
import json
import glob
import numpy as np
import torch
import skimage
import skimage.filters
import imagecorruptions.corruptions as cor_mod
import imagecorruptions
import wandb
from kaggle_secrets import UserSecretsClient
from huggingface_hub import login

# --- 1.3 Reproducibility: Fix All Seeds ---
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
print(f"✅ Seeds fixed: {SEED}")

# --- 1.4 Surgical Patch: NumPy 2.0 + scikit-image compatibility ---
# imagecorruptions uses the deprecated 'multichannel' kwarg removed in
# scikit-image 0.19+. This patch redirects it to the new 'channel_axis'.
if not hasattr(skimage.filters.gaussian, '_is_patched'):
    _real_gaussian = skimage.filters.gaussian

    def _patched_gaussian(*args, **kwargs):
        if 'multichannel' in kwargs:
            val = kwargs.pop('multichannel')
            kwargs['channel_axis'] = -1 if val else None
        return _real_gaussian(*args, **kwargs)

    _patched_gaussian._is_patched = True
    skimage.filters.gaussian = _patched_gaussian
    cor_mod.gaussian = _patched_gaussian
    print("✅ scikit-image patch applied")
else:
    print("✅ scikit-image patch already active")

# --- 1.5 Log Library Versions for Reproducibility ---
print("\n--- Library Versions ---")
print(f"Python:            {sys.version.split()[0]}")
print(f"PyTorch:           {torch.__version__}")
print(f"NumPy:             {np.__version__}")
print(f"scikit-image:      {skimage.__version__}")

import importlib.metadata
try:
    ic_version = importlib.metadata.version("imagecorruptions")
except importlib.metadata.PackageNotFoundError:
    ic_version = "installed (version unknown)"
print(f"imagecorruptions:  {ic_version}")

# --- 1.6 Device ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n✅ Device: {device}")
if device.type == "cuda":
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# --- 1.7 Secure API Connections ---
user_secrets = UserSecretsClient()
print("\n--- API Connections ---")

try:
    wb_key = user_secrets.get_secret("WANDB_API_KEY")
    wandb.login(key=wb_key, relogin=True)
    print("✅ W&B: Connected")
except Exception as e:
    print(f"⚠️  W&B: Not connected — {e}")

try:
    hf_token = user_secrets.get_secret("HF_TOKEN")
    login(token=hf_token)
    print("✅ HuggingFace: Connected")
except Exception as e:
    print(f"❌ HuggingFace: Failed — {e}")

# --- 1.8 Create Output Directories ---
DIRS = {
    "results":  "/kaggle/working/results",
    "figures":  "/kaggle/working/figures",
    "checkpoints": "/kaggle/working/checkpoints",
    "tables":   "/kaggle/working/tables"
}
for name, path in DIRS.items():
    os.makedirs(path, exist_ok=True)

print(f"\n✅ Output directories created:")
for name, path in DIRS.items():
    print(f"   {name}: {path}")

print("\n" + "="*50)
print("BLOCK 1 COMPLETE — Environment ready")
print("="*50)

# ====================================================================
# BLOCK 1b: NumPy 2.0 Patch
# ====================================================================
# ============================================================
# BLOCK 1b: NumPy 2.0 Patch for imagecorruptions fog/frost
# np.float_ was removed in NumPy 2.0 — patch it back in
# ============================================================

import numpy as np

if not hasattr(np, 'float_'):
    np.float_ = np.float64
    print("✅ np.float_ patch applied")
else:
    print("✅ np.float_ already exists — no patch needed")

# Verify fog now works on a test image
from imagecorruptions import corrupt
test = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
try:
    _ = corrupt(test, corruption_name='fog', severity=1)
    print("✅ Fog corruption verified working")
except Exception as e:
    print(f"❌ Fog still failing: {e}")

# ====================================================================
# BLOCK 2: Model Loading
# ====================================================================
# ============================================================
# BLOCK 2: Model Loading
# Loads GroundingDINO, YOLO-World, and CLIP Oracle once.
# Never reload models in subsequent blocks.
# ============================================================

import torch
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from transformers import CLIPProcessor, CLIPModel
from ultralytics import YOLOWorld

print("Loading models to device:", device)
print("="*50)

# --- 2.1 GroundingDINO ---
print("\n[1/3] Loading GroundingDINO-base (Swin-B)...")
DINO_MODEL_ID = "IDEA-Research/grounding-dino-base"

dino_processor = AutoProcessor.from_pretrained(
    DINO_MODEL_ID, token=hf_token
)
dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(
    DINO_MODEL_ID, token=hf_token
).to(device)
dino_model.eval()

dino_params = sum(p.numel() for p in dino_model.parameters())
print(f"✅ GroundingDINO-base (Swin-B) loaded")
print(f"   Parameters: {dino_params:,}")
print(f"   VRAM used so far: "
      f"{torch.cuda.memory_allocated() / 1e9:.2f} GB")

# --- 2.2 YOLO-World ---
print("\n[2/3] Loading YOLO-World-large...")

# CPU handoff pattern: set classes on CPU to avoid CUDA text-encoding bug
yolo_model = YOLOWorld('yolov8l-world.pt')
yolo_model.to('cpu')

# We will set the full class list in Block 3 once COCO_MAP is defined
# For now just verify it loads
print(f"✅ YOLO-World-large loaded")
print(f"   VRAM used so far: "
      f"{torch.cuda.memory_allocated() / 1e9:.2f} GB")

# --- 2.3 CLIP Oracle ---
print("\n[3/3] Loading CLIP Oracle (ViT-B/32)...")
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"

clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
clip_model = CLIPModel.from_pretrained(CLIP_MODEL_ID).to(device)
clip_model.eval()

clip_params = sum(p.numel() for p in clip_model.parameters())
print(f"✅ CLIP Oracle loaded")
print(f"   Parameters: {clip_params:,}")
print(f"   VRAM used so far: "
      f"{torch.cuda.memory_allocated() / 1e9:.2f} GB")

# --- 2.4 VRAM Summary ---
vram_allocated = torch.cuda.memory_allocated() / 1e9
vram_total = torch.cuda.get_device_properties(0).total_memory / 1e9
vram_free = vram_total - vram_allocated

print("\n--- VRAM Summary ---")
print(f"Allocated: {vram_allocated:.2f} GB")
print(f"Free:      {vram_free:.2f} GB")
print(f"Total:     {vram_total:.2f} GB")

if vram_free < 4.0:
    print("⚠️  WARNING: Less than 4GB free. "
          "Consider reducing NUM_IMAGES in Block 4.")
else:
    print("✅ VRAM headroom is sufficient for inference.")

print("\n" + "="*50)
print("BLOCK 2 COMPLETE — All models loaded")
print("="*50)

# ====================================================================
# BLOCK 3: Global Constants
# ====================================================================
# ============================================================
# BLOCK 3: Global Constants
# Single source of truth for all experimental parameters.
# Never hardcode these values in subsequent blocks.
# ============================================================

import torch
import torch.nn.functional as F

# --- 3.1 COCO Category Mapping ---
# Verified against official COCO 2017 annotation file
COCO_MAP = {
    'person': 1, 'bicycle': 2, 'car': 3, 'motorcycle': 4,
    'airplane': 5, 'bus': 6, 'train': 7, 'truck': 8, 'boat': 9,
    'traffic light': 10, 'fire hydrant': 11, 'stop sign': 13,
    'parking meter': 14, 'bench': 15, 'bird': 16, 'cat': 17,
    'dog': 18, 'horse': 19, 'sheep': 20, 'cow': 21,
    'elephant': 22, 'bear': 23, 'zebra': 24, 'giraffe': 25,
    'backpack': 27, 'umbrella': 28, 'handbag': 31, 'tie': 32,
    'suitcase': 33, 'frisbee': 34, 'skis': 35, 'snowboard': 36,
    'sports ball': 37, 'kite': 38, 'baseball bat': 39,
    'baseball glove': 40, 'skateboard': 41, 'surfboard': 42,
    'tennis racket': 43, 'bottle': 44, 'wine glass': 46,
    'cup': 47, 'fork': 48, 'knife': 49, 'spoon': 50, 'bowl': 51,
    'banana': 52, 'apple': 53, 'sandwich': 54, 'orange': 55,
    'broccoli': 56, 'carrot': 57, 'hot dog': 58, 'pizza': 59,
    'donut': 60, 'cake': 61, 'chair': 62, 'couch': 63,
    'potted plant': 64, 'bed': 65, 'dining table': 67,
    'toilet': 70, 'tv': 72, 'laptop': 73, 'mouse': 74,
    'remote': 75, 'keyboard': 76, 'cell phone': 77,
    'microwave': 78, 'oven': 79, 'toaster': 80, 'sink': 81,
    'refrigerator': 82, 'book': 84, 'clock': 85, 'vase': 86,
    'scissors': 87, 'teddy bear': 88, 'hair drier': 89,
    'toothbrush': 90
}

COCO_CLASSES = list(COCO_MAP.keys())  # 80 classes
print(f"✅ COCO_MAP loaded: {len(COCO_MAP)} categories")

# --- 3.2 Verify COCO_MAP Against Ground Truth ---
# This catches any ID mismatches before they silently corrupt mAP scores
from pycocotools.coco import COCO

ANN_PATH = ("/kaggle/input/datasets/awsaf49/"
            "coco-2017-dataset/coco2017/annotations/"
            "instances_val2017.json")
IMAGE_DIR = ("/kaggle/input/datasets/awsaf49/"
             "coco-2017-dataset/coco2017/val2017")

coco_gt = COCO(ANN_PATH)
official_cats = {
    cat['name']: cat['id']
    for cat in coco_gt.loadCats(coco_gt.getCatIds())
}

mismatches = []
for name, our_id in COCO_MAP.items():
    official_id = official_cats.get(name)
    if official_id is None:
        mismatches.append(f"  NOT FOUND in COCO: '{name}'")
    elif official_id != our_id:
        mismatches.append(
            f"  MISMATCH: '{name}' → ours={our_id}, "
            f"official={official_id}"
        )

if mismatches:
    print("⚠️  COCO_MAP mismatches detected:")
    for m in mismatches:
        print(m)
else:
    print("✅ COCO_MAP verified: all 80 IDs match official annotations")

# --- 3.3 Text Prompts ---
# GroundingDINO expects dot-separated class names
DINO_TEXT_PROMPT = " . ".join(COCO_CLASSES) + " ."

# YOLO-World expects plain class names
# Set classes here using the CPU handoff pattern
yolo_model.to('cpu')
yolo_model.set_classes(COCO_CLASSES)
yolo_model.to(device)
print("✅ YOLO-World classes set: 80 COCO categories")


# --- 3.4 CLIP Per-Class Text Embeddings ---
print("\nGenerating per-class CLIP text embeddings...")

with torch.no_grad():
    embeddings = []
    
    for class_name in COCO_CLASSES:
        inputs = clip_processor(
            text=[class_name],
            return_tensors="pt",
            padding=True
        ).to(device)
        
        # Bypass get_text_features entirely
        # Call text_model directly, extract last hidden state,
        # then apply projection manually
        text_out = clip_model.text_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"]
        )
        
        # Pooled output is the [EOS] token representation
        # Shape: [1, hidden_dim] = [1, 512]
        pooled = text_out.pooler_output
        
        # Apply the learned projection to get final embedding
        projected = clip_model.text_projection(pooled)
        embeddings.append(projected)
    
    clip_text_features = torch.cat(embeddings, dim=0)
    clip_text_features = F.normalize(clip_text_features, p=2, dim=-1)

print(f"✅ CLIP text embeddings: {clip_text_features.shape}")
print(f"   Expected: torch.Size([80, 512])")

person_idx = COCO_CLASSES.index('person')
car_idx    = COCO_CLASSES.index('car')
chair_idx  = COCO_CLASSES.index('chair')
dog_idx    = COCO_CLASSES.index('dog')

sim_person_car  = (clip_text_features[person_idx] @ clip_text_features[car_idx]).item()
sim_person_dog  = (clip_text_features[person_idx] @ clip_text_features[dog_idx]).item()
sim_car_chair   = (clip_text_features[car_idx] @ clip_text_features[chair_idx]).item()

print(f"\n   Similarity checks (all must be < 0.98):")
print(f"   person vs car:   {sim_person_car:.4f}")
print(f"   person vs dog:   {sim_person_dog:.4f}")
print(f"   car vs chair:    {sim_car_chair:.4f}")

all_distinct = all(
    s < 0.98 for s in [sim_person_car, sim_person_dog, sim_car_chair]
)
print(f"\n   {'✅ All embeddings are distinct' if all_distinct else '❌ Still identical — check CLIP model'}")


# --- 3.5 ImageNet-C Corruption Protocol ---
CORRUPTION_CATEGORIES = {
    "Noise":   ["gaussian_noise", "shot_noise", "impulse_noise"],
    "Blur":    ["defocus_blur", "glass_blur", "motion_blur", "zoom_blur"],
    "Weather": ["snow", "frost", "fog", "brightness"],
    "Digital": ["contrast", "elastic_transform",
                "pixelate", "jpeg_compression"]
}
ALL_CORRUPTIONS = [c for cats in CORRUPTION_CATEGORIES.values()
                   for c in cats]
SEVERITIES = [1, 2, 3, 4, 5]

print(f"\n✅ ImageNet-C protocol:")
print(f"   Categories: {list(CORRUPTION_CATEGORIES.keys())}")
print(f"   Total corruptions: {len(ALL_CORRUPTIONS)}")
print(f"   Severities: {SEVERITIES}")

# --- 3.6 CRATTT Hyperparameters ---
# Fixed values from Chapter 3 pilot analysis
# Do not change these for primary results
# Use ablation blocks for sensitivity analysis
CRATTT_PARAMS = {
    "alpha":          0.4,   # DINO weight in Rjoint
    "beta":           0.6,   # Oracle weight in Rjoint
    "tau":            0.25,  # Fixed verification threshold
    "dino_text_thr":  0.12,  # GroundingDINO text threshold (permissive)
    "yolo_conf":      0.12,  # YOLO confidence (matched to DINO)
    "max_regions":    15,    # BARON max region crops
    "region_size":    (224, 224),  # CLIP input size
}
print(f"\n✅ CRATTT hyperparameters locked:")
for k, v in CRATTT_PARAMS.items():
    print(f"   {k}: {v}")

# --- 3.7 Evaluation Settings ---
EVAL_PARAMS = {
    "num_images":   20,
    "num_pilot":    5,
    "save_dir":     DIRS["results"],
    "fig_dir":      DIRS["figures"],
    "table_dir":    DIRS["tables"],
    "ckpt_dir":     DIRS["checkpoints"],
}
print(f"\n✅ Evaluation parameters:")
for k, v in EVAL_PARAMS.items():
    print(f"   {k}: {v}")

print("\n" + "="*50)
print("BLOCK 3 COMPLETE — Constants defined")
print("="*50)

# ====================================================================
# BLOCK 4: Data Loading & COCO Setup
# ====================================================================
# ============================================================
# BLOCK 4: Data Loading & COCO Setup
# Loads 20 COCO validation images into memory once.
# Verifies ground truth annotations are accessible.
# ============================================================

import os
import glob
import numpy as np
from PIL import Image
from tqdm.notebook import tqdm

# --- 4.1 Load Image File Paths ---
image_files = sorted(glob.glob(os.path.join(IMAGE_DIR, "*.jpg")))

assert len(image_files) > 0, \
    f"No images found at {IMAGE_DIR} — check dataset path"

# Take the first NUM_IMAGES for evaluation
image_files = image_files[:EVAL_PARAMS["num_images"]]
print(f"✅ Found {len(image_files)} images for evaluation")

# --- 4.2 Build Image ID Map ---
# COCO image IDs are encoded in the filename e.g. 000000000139.jpg → 139
img_id_map = {
    os.path.basename(f): int(os.path.basename(f).split('.')[0])
    for f in image_files
}
coco_img_ids = list(img_id_map.values())
print(f"✅ Image ID map built: {len(img_id_map)} entries")
print(f"   First 3 IDs: {coco_img_ids[:3]}")

# --- 4.3 Pre-load Images Into Memory ---
# Avoids repeated disk reads during the benchmark loops
print(f"\nPre-loading {len(image_files)} images into memory...")
loaded_images = {}

for img_path in tqdm(image_files, desc="Loading"):
    img_array = np.array(Image.open(img_path).convert("RGB"))
    loaded_images[img_path] = img_array

# Memory estimate
sample_shape = next(iter(loaded_images.values())).shape
total_mb = sum(
    img.nbytes for img in loaded_images.values()
) / 1e6

print(f"✅ All images loaded")
print(f"   Sample shape: {sample_shape}")
print(f"   Total memory: {total_mb:.1f} MB")

# --- 4.4 Verify COCO Annotations ---
# Check that ground truth boxes exist for our image IDs
print(f"\nVerifying COCO annotations...")
missing_annotations = []

for img_id in coco_img_ids:
    ann_ids = coco_gt.getAnnIds(imgIds=img_id)
    if len(ann_ids) == 0:
        missing_annotations.append(img_id)

if missing_annotations:
    print(f"⚠️  {len(missing_annotations)} images have no annotations: "
          f"{missing_annotations}")
else:
    print(f"✅ All {len(coco_img_ids)} images have ground truth annotations")

# --- 4.5 Annotation Statistics ---
# Useful context for interpreting mAP results
total_gt_boxes = 0
category_counts = {}

for img_id in coco_img_ids:
    ann_ids = coco_gt.getAnnIds(imgIds=img_id)
    anns = coco_gt.loadAnns(ann_ids)
    total_gt_boxes += len(anns)
    
    for ann in anns:
        cat_name = coco_gt.loadCats(ann['category_id'])[0]['name']
        category_counts[cat_name] = category_counts.get(cat_name, 0) + 1

# Top 10 most frequent categories in our evaluation set
top_cats = sorted(category_counts.items(), 
                  key=lambda x: x[1], reverse=True)[:10]

print(f"\n--- Ground Truth Statistics ---")
print(f"Total GT boxes across {len(image_files)} images: {total_gt_boxes}")
print(f"Mean GT boxes per image: {total_gt_boxes/len(image_files):.1f}")
print(f"\nTop 10 categories in evaluation set:")
for cat, count in top_cats:
    print(f"   {cat:<20} {count:>4} instances")

# --- 4.6 Save Dataset Manifest ---
import json

manifest = {
    "num_images": len(image_files),
    "image_ids": coco_img_ids,
    "total_gt_boxes": total_gt_boxes,
    "mean_gt_per_image": round(total_gt_boxes / len(image_files), 2),
    "top_categories": dict(top_cats)
}

manifest_path = os.path.join(EVAL_PARAMS["save_dir"], "dataset_manifest.json")
with open(manifest_path, "w") as f:
    json.dump(manifest, f, indent=2)

print(f"\n✅ Dataset manifest saved: {manifest_path}")

print("\n" + "="*50)
print("BLOCK 4 COMPLETE — Data loaded and verified")
print("="*50)

# ====================================================================
# BLOCK 5: Clean Baseline mAP
# ====================================================================
# ============================================================
# BLOCK 5: Clean Baseline mAP
# Evaluates GroundingDINO and YOLO-World on uncorrupted images.
# This is the anchor point for all mCE calculations.
# ============================================================

import torch
import numpy as np
import json
import os
from tqdm.notebook import tqdm
from pycocotools.cocoeval import COCOeval

# --- 5.1 COCO Format Conversion Helpers ---
def dino_to_coco_format(results, img_id):
    """
    Converts GroundingDINO output to COCO evaluation format.
    Returns list of dicts with image_id, category_id, bbox, score.
    """
    coco_preds = []
    labels = results.get("text_labels", results.get("labels", []))

    for box, score, label in zip(
        results["boxes"], results["scores"], labels
    ):
        if not isinstance(label, str):
            continue

        clean_label = label.lower().replace(".", "").strip()
        category_id = COCO_MAP.get(clean_label)

        if category_id is None:
            continue

        box = box.tolist()
        coco_preds.append({
            "image_id":   img_id,
            "category_id": category_id,
            "bbox": [
                box[0],
                box[1],
                box[2] - box[0],  # width
                box[3] - box[1]   # height
            ],
            "score": float(score)
        })

    return coco_preds


def yolo_to_coco_format(results, img_id):
    """
    Converts YOLO-World output to COCO evaluation format.
    """
    coco_preds = []
    names = yolo_model.names

    for box in results.boxes:
        raw_name  = names[int(box.cls[0])]
        clean_name = raw_name.lower().replace("_", " ").strip()
        category_id = COCO_MAP.get(clean_name)

        if category_id is None:
            continue

        b = box.xyxy[0].tolist()
        coco_preds.append({
            "image_id":    img_id,
            "category_id": category_id,
            "bbox": [
                b[0],
                b[1],
                b[2] - b[0],
                b[3] - b[1]
            ],
            "score": float(box.conf)
        })

    return coco_preds


def compute_map(predictions, coco_gt_obj, img_ids):
    """
    Computes mAP@0.50:0.95 using pycocotools.
    Returns (mAP, status_string).
    """
    if not predictions:
        return 0.0, "no_predictions"

    try:
        import sys
        old_stdout = sys.stdout
        sys.stdout = open(os.devnull, 'w')

        dt  = coco_gt_obj.loadRes(predictions)
        ev  = COCOeval(coco_gt_obj, dt, 'bbox')
        ev.params.imgIds = img_ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()

        sys.stdout.close()
        sys.stdout = old_stdout

        return ev.stats[0], "ok"

    except Exception as e:
        # Always restore stdout even on failure
        try:
            sys.stdout.close()
        except:
            pass
        sys.stdout = old_stdout
        return 0.0, f"error: {e}"


# --- 5.2 Run Clean Baseline Inference ---
print("⚓ Running clean baseline inference...")
print(f"   Images: {len(image_files)}")
print(f"   DINO text threshold: {CRATTT_PARAMS['dino_text_thr']}")
print(f"   YOLO conf threshold: {CRATTT_PARAMS['yolo_conf']}")

dino_clean_preds = []
yolo_clean_preds = []

for img_path in tqdm(image_files, desc="Clean baseline"):
    img_id  = img_id_map[os.path.basename(img_path)]
    raw_img = loaded_images[img_path]

    # GroundingDINO inference
    inputs = dino_processor(
        images=raw_img,
        text=DINO_TEXT_PROMPT,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = dino_model(**inputs)

    res = dino_processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        target_sizes=[raw_img.shape[:2]],
        text_threshold=CRATTT_PARAMS["dino_text_thr"]
    )[0]

    dino_clean_preds.extend(dino_to_coco_format(res, img_id))

    # YOLO-World inference
    y_res = yolo_model.predict(
        raw_img,
        conf=CRATTT_PARAMS["yolo_conf"],
        verbose=False
    )[0]

    yolo_clean_preds.extend(yolo_to_coco_format(y_res, img_id))

print(f"\n   DINO raw predictions:  {len(dino_clean_preds)}")
print(f"   YOLO raw predictions:  {len(yolo_clean_preds)}")

# --- 5.3 Compute Clean mAP ---
print("\nComputing mAP@0.50:0.95...")

map_clean_dino, status_dino = compute_map(
    dino_clean_preds, coco_gt, coco_img_ids
)
map_clean_yolo, status_yolo = compute_map(
    yolo_clean_preds, coco_gt, coco_img_ids
)

print(f"\n{'='*40}")
print(f"CLEAN BASELINE RESULTS")
print(f"{'='*40}")
print(f"GroundingDINO mAP@50:95 : {map_clean_dino:.4f}  [{status_dino}]")
print(f"YOLO-World    mAP@50:95 : {map_clean_yolo:.4f}  [{status_yolo}]")
print(f"{'='*40}")

if status_dino != "ok" or status_yolo != "ok":
    print("⚠️  One or more evaluations failed — check status strings above")

# --- 5.4 Persist Clean Baseline ---
clean_baseline = {
    "map_clean_dino":    float(map_clean_dino),
    "map_clean_yolo":    float(map_clean_yolo),
    "status_dino":       status_dino,
    "status_yolo":       status_yolo,
    "n_images":          len(image_files),
    "dino_text_thr":     CRATTT_PARAMS["dino_text_thr"],
    "yolo_conf":         CRATTT_PARAMS["yolo_conf"],
    "dino_n_preds":      len(dino_clean_preds),
    "yolo_n_preds":      len(yolo_clean_preds)
}

baseline_path = os.path.join(
    EVAL_PARAMS["save_dir"], "clean_baseline.json"
)
with open(baseline_path, "w") as f:
    json.dump(clean_baseline, f, indent=2)

print(f"\n✅ Clean baseline saved: {baseline_path}")
print("\n" + "="*50)
print("BLOCK 5 COMPLETE — Clean baseline established")
print("="*50)

# ====================================================================
# BLOCK 8: BARON Region Extractor
# ====================================================================
# ============================================================
# BLOCK 8: BARON Region Extractor
# Implements and validates the region crop extraction component.
# Tests on a single image before integration into CRATTT.
# ============================================================

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# --- 8.1 BARON Extractor Class ---
class BARONExtractor:
    """
    Bag-of-Regions Object-level Network (BARON) extractor.
    Crops detected regions from the image tensor and resizes
    them to a fixed size for CLIP Oracle evaluation.
    """
    def __init__(self, max_regions=15, output_size=(224, 224)):
        self.max_regions  = max_regions
        self.output_size  = output_size

    def extract(self, image_np, boxes, scores, threshold=0.1):
        """
        Args:
            image_np : np.ndarray [H, W, 3] uint8
            boxes    : torch.Tensor [N, 4] in xyxy pixel coords
            scores   : torch.Tensor [N]
            threshold: minimum score to include a region

        Returns:
            crops_pil : list of PIL.Image — one per kept region
            kept_boxes: torch.Tensor [M, 4] — coordinates of kept regions
            kept_idx  : list[int] — original indices of kept detections
        """
        keep_mask = scores > threshold
        kept_boxes  = boxes[keep_mask]
        kept_scores = scores[keep_mask]
        kept_idx    = keep_mask.nonzero(as_tuple=True)[0].tolist()

        # If more than max_regions, keep the highest scoring ones
        if len(kept_boxes) > self.max_regions:
            topk_vals, topk_idx = torch.topk(
                kept_scores, self.max_regions
            )
            kept_boxes  = kept_boxes[topk_idx]
            kept_idx    = [kept_idx[i] for i in topk_idx.tolist()]

        crops_pil = []
        valid_boxes = []

        h, w = image_np.shape[:2]

        for box in kept_boxes:
            x1 = max(0, int(box[0].item()))
            y1 = max(0, int(box[1].item()))
            x2 = min(w, int(box[2].item()))
            y2 = min(h, int(box[3].item()))

            # Skip degenerate boxes
            if x2 <= x1 or y2 <= y1:
                continue

            crop = image_np[y1:y2, x1:x2]

            # Skip empty crops
            if crop.size == 0:
                continue

            crop_pil = Image.fromarray(crop).resize(
                self.output_size, Image.BILINEAR
            )
            crops_pil.append(crop_pil)
            valid_boxes.append(box)

        if valid_boxes:
            valid_boxes = torch.stack(valid_boxes)
        else:
            valid_boxes = torch.zeros((0, 4))

        return crops_pil, valid_boxes, kept_idx


# --- 8.2 Instantiate ---
baron = BARONExtractor(
    max_regions=CRATTT_PARAMS["max_regions"],
    output_size=CRATTT_PARAMS["region_size"]
)
print("✅ BARON Extractor instantiated")
print(f"   Max regions : {baron.max_regions}")
print(f"   Output size : {baron.output_size}")

# --- 8.3 Visual Validation on Clean Image ---
print("\nValidating BARON on clean test image...")

test_img_path = image_files[0]
test_img_np   = loaded_images[test_img_path]

# Run GroundingDINO to get proposals
inputs = dino_processor(
    images=test_img_np,
    text=DINO_TEXT_PROMPT,
    return_tensors="pt"
).to(device)

with torch.no_grad():
    outputs = dino_model(**inputs)

res = dino_processor.post_process_grounded_object_detection(
    outputs,
    inputs.input_ids,
    target_sizes=[test_img_np.shape[:2]],
    text_threshold=CRATTT_PARAMS["dino_text_thr"]
)[0]

boxes  = res["boxes"]
scores = res["scores"]
labels = res.get("text_labels", res.get("labels", []))

print(f"   DINO proposals: {len(boxes)}")

# Extract regions
crops, valid_boxes, kept_idx = baron.extract(
    test_img_np, boxes, scores,
    threshold=CRATTT_PARAMS["dino_text_thr"]
)

print(f"   BARON regions extracted: {len(crops)}")

# --- 8.4 Visualise Crops ---
if len(crops) > 0:
    n_show = min(6, len(crops))
    fig, axes = plt.subplots(1, n_show + 1, 
                              figsize=(3 * (n_show + 1), 4))

    # Show original with boxes
    axes[0].imshow(test_img_np)
    axes[0].set_title("Original + BARON regions", fontsize=9)
    for box in valid_boxes:
        b = box.tolist()
        axes[0].add_patch(patches.Rectangle(
            (b[0], b[1]), b[2]-b[0], b[3]-b[1],
            linewidth=2, edgecolor='lime', facecolor='none'
        ))
    axes[0].axis('off')

    # Show individual crops
    for j in range(n_show):
        axes[j+1].imshow(crops[j])
        idx = kept_idx[j]
        lbl = labels[idx] if idx < len(labels) else "?"
        scr = scores[idx].item() if idx < len(scores) else 0
        axes[j+1].set_title(f"{lbl}\n{scr:.2f}", fontsize=8)
        axes[j+1].axis('off')

    plt.suptitle("BARON Region Extraction Validation", 
                 fontweight='bold')
    plt.tight_layout()

    fig_path = os.path.join(
        EVAL_PARAMS["fig_dir"], "figure_baron_validation.pdf"
    )
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"✅ Validation figure saved: {fig_path}")
else:
    print("⚠️  No crops extracted — check threshold")

# --- 8.5 Shape Contract Verification ---
print("\n--- Shape Contract ---")
print(f"Input image : {test_img_np.shape}")
if crops:
    sample = np.array(crops[0])
    print(f"Output crop : {sample.shape}")
    assert sample.shape == (224, 224, 3), \
        f"Unexpected crop shape: {sample.shape}"
    print("✅ Shape contract verified: all crops are (224, 224, 3)")

print("\n" + "="*50)
print("BLOCK 8 COMPLETE — BARON extractor validated")
print("="*50)

# ====================================================================
# BLOCK 9: CLIP Oracle
# ====================================================================
# ============================================================
# BLOCK 9: CLIP Oracle — compute_soracle
# Implements semantic verification of BARON region crops.
# Tests on a single image before integration into CRATTT.
# ============================================================

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# --- 9.1 compute_soracle Function ---
def compute_soracle(crop_pil, proposed_label, top_k=3):
    """
    Computes the CLIP semantic similarity score (Soracle) for a
    single region crop against a proposed class label.

    Uses the pre-computed clip_text_features from Block 3.
    
    Args:
        crop_pil       : PIL.Image — region crop from BARON
        proposed_label : str — class label proposed by DINO
        top_k          : int — for diagnostic output only

    Returns:
        soracle : float in [0, 1] — cosine similarity between
                  crop and proposed label in CLIP space
        top_matches : list of (label, score) — top_k matches
                      for diagnostic purposes
    """
    # Encode the crop image
    with torch.no_grad():
        img_inputs = clip_processor(
            images=crop_pil,
            return_tensors="pt"
        ).to(device)

        # Use vision model directly to avoid Ultralytics interference
        vision_out = clip_model.vision_model(**img_inputs)
        pooled = vision_out.pooler_output
        img_feat = clip_model.visual_projection(pooled)
        img_feat = F.normalize(img_feat, p=2, dim=-1)

    # Cosine similarity against all 80 class embeddings
    # clip_text_features shape: [80, 512]
    # img_feat shape: [1, 512]
    similarities = (img_feat @ clip_text_features.T).squeeze(0)
    # Shape: [80]

    # Score for the proposed label specifically
    if proposed_label in COCO_CLASSES:
        label_idx = COCO_CLASSES.index(proposed_label)
        soracle = similarities[label_idx].item()
    else:
        # If label not in COCO_CLASSES, use max similarity
        soracle = similarities.max().item()

    # Top-k matches for diagnostics
    topk_vals, topk_idx = torch.topk(similarities, top_k)
    top_matches = [
        (COCO_CLASSES[i], round(v.item(), 4))
        for i, v in zip(topk_idx.tolist(), topk_vals)
    ]

    return soracle, top_matches


# --- 9.2 Validate on Test Image ---
print("Validating CLIP Oracle on BARON crops...")
print(f"Using pre-computed text embeddings: {clip_text_features.shape}")
print()

test_img_np = loaded_images[image_files[0]]
labels      = res.get("text_labels", res.get("labels", []))

# Re-use crops from Block 8 (same image)
# If Block 8 ran successfully, crops and kept_idx are in memory
n_validate = min(5, len(crops))

oracle_scores = []

for j in range(n_validate):
    crop_pil = crops[j]
    idx      = kept_idx[j]
    proposed = labels[idx] if idx < len(labels) else "unknown"
    
    # Clean label for COCO_CLASSES lookup
    if isinstance(proposed, str):
        clean_proposed = proposed.lower().replace(".", "").strip()
    else:
        clean_proposed = COCO_CLASSES[proposed] if isinstance(
            proposed, int) else "unknown"

    soracle, top_matches = compute_soracle(crop_pil, clean_proposed)
    oracle_scores.append(soracle)

    dino_score = scores[idx].item()
    print(f"Region {j+1}:")
    print(f"   DINO label  : {proposed}")
    print(f"   DINO score  : {dino_score:.4f}")
    print(f"   Soracle     : {soracle:.4f}")
    print(f"   Top CLIP matches: {top_matches}")
    print()

# --- 9.3 Soracle Distribution Plot ---
if oracle_scores:
    plt.figure(figsize=(8, 4))
    plt.bar(range(len(oracle_scores)), oracle_scores,
            color='steelblue', alpha=0.8)
    plt.axhline(y=CRATTT_PARAMS["tau"], color='red',
                linestyle='--', label=f"τ={CRATTT_PARAMS['tau']}")
    plt.xlabel("Region Index")
    plt.ylabel("Soracle Score")
    plt.title("CLIP Oracle Scores for BARON Regions\n"
              "(Red line = TTRV verification threshold τ)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    fig_path = os.path.join(
        EVAL_PARAMS["fig_dir"], "figure_soracle_validation.pdf"
    )
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"✅ Soracle validation figure saved: {fig_path}")

# --- 9.4 Shape and Range Checks ---
print("\n--- Validation Checks ---")
print(f"Soracle scores computed: {len(oracle_scores)}")
if oracle_scores:
    print(f"Score range : [{min(oracle_scores):.4f}, "
          f"{max(oracle_scores):.4f}]")
    print(f"Score mean  : {np.mean(oracle_scores):.4f}")
    all_in_range = all(-1 <= s <= 1 for s in oracle_scores)
    print(f"All scores in [-1, 1]: "
          f"{'✅ Yes' if all_in_range else '❌ No'}")

print("\n" + "="*50)
print("BLOCK 9 COMPLETE — CLIP Oracle validated")
print("="*50)

# ====================================================================
# BLOCK 10: Canonical CRATTT Inference Function
# ====================================================================
# ============================================================
# BLOCK 10: Canonical CRATTT Inference Function
# Implements the full TTRV pipeline with harmonic product
# Joint Reward. This is the single canonical implementation
# used for all subsequent experiments.
# ============================================================

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image

# --- 10.1 The Canonical run_crattt_inference ---
def run_crattt_inference(
    image_np,
    alpha=None,
    beta=None,
    tau=None
):
    """
    Full CRATTT inference with BARON + CLIP Oracle TTRV gate.

    Stage 1: GroundingDINO generates proposals at low threshold
    Stage 2: BARON extracts region crops for each proposal
    Stage 3: CLIP Oracle computes Soracle per region
    Stage 4: Harmonic product Joint Reward gates each detection

    Args:
        image_np : np.ndarray [H, W, 3] uint8
        alpha    : float — DINO exponent in Rjoint (default from CRATTT_PARAMS)
        beta     : float — Oracle exponent in Rjoint (default from CRATTT_PARAMS)
        tau      : float — verification threshold (default from CRATTT_PARAMS)

    Returns:
        verified : list of dicts with keys:
                   image_id, category_id, bbox, score,
                   label, dino_score, soracle, rjoint
        stats    : dict with diagnostic counts
    """
    # Use global defaults unless overridden
    alpha = alpha if alpha is not None else CRATTT_PARAMS["alpha"]
    beta  = beta  if beta  is not None else CRATTT_PARAMS["beta"]
    tau   = tau   if tau   is not None else CRATTT_PARAMS["tau"]

    # --- Stage 1: GroundingDINO Proposals ---
    inputs = dino_processor(
        images=image_np,
        text=DINO_TEXT_PROMPT,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = dino_model(**inputs)

    res = dino_processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        target_sizes=[image_np.shape[:2]],
        text_threshold=CRATTT_PARAMS["dino_text_thr"]
    )[0]

    boxes  = res["boxes"]
    scores = res["scores"]
    labels = res.get("text_labels", res.get("labels", []))

    if len(boxes) == 0:
        return [], {
            "n_proposals": 0,
            "n_verified": 0,
            "n_rejected": 0
        }

    # --- Stage 2: BARON Region Extraction ---
    crops, valid_boxes, kept_idx = baron.extract(
        image_np, boxes, scores,
        threshold=CRATTT_PARAMS["dino_text_thr"]
    )

    if len(crops) == 0:
        return [], {
            "n_proposals": len(boxes),
            "n_verified": 0,
            "n_rejected": len(boxes)
        }

    # --- Stage 3 & 4: Oracle Verification + Rjoint Gate ---
    verified  = []
    n_rejected = 0

    for j, (crop_pil, box) in enumerate(
        zip(crops, valid_boxes)
    ):
        orig_idx = kept_idx[j]

        # Get DINO score and label for this region
        dino_score = scores[orig_idx].item()

        if orig_idx < len(labels):
            label = labels[orig_idx]
        else:
            continue

        # Clean label for COCO lookup
        if isinstance(label, str):
            clean_label = label.lower().replace(".", "").strip()
        elif isinstance(label, int):
            clean_label = COCO_CLASSES[label] \
                if label < len(COCO_CLASSES) else None
        else:
            continue

        if clean_label is None:
            continue

        category_id = COCO_MAP.get(clean_label)
        if category_id is None:
            n_rejected += 1
            continue

        # Compute Soracle
        soracle, _ = compute_soracle(crop_pil, clean_label)

        # Harmonic Product Joint Reward
        # Both scores must be positive for Rjoint to be non-zero
        if dino_score > 0 and soracle > 0:
            rjoint = (dino_score ** alpha) * (soracle ** beta)
        else:
            rjoint = 0.0

        # TTRV Verification Gate
        if rjoint >= tau:
            b = box.tolist()
            verified.append({
                "image_id":   0,       # placeholder; set by caller
                "category_id": category_id,
                "bbox": [
                    b[0], b[1],
                    b[2] - b[0],       # width
                    b[3] - b[1]        # height
                ],
                "score":      rjoint,
                "label":      clean_label,
                "dino_score": dino_score,
                "soracle":    soracle,
                "rjoint":     rjoint
            })
        else:
            n_rejected += 1

    stats = {
        "n_proposals": len(boxes),
        "n_regions":   len(crops),
        "n_verified":  len(verified),
        "n_rejected":  n_rejected
    }

    return verified, stats


# --- 10.2 Single Image Validation ---
print("Validating canonical CRATTT on clean test image...")
print(f"Alpha={CRATTT_PARAMS['alpha']}, "
      f"Beta={CRATTT_PARAMS['beta']}, "
      f"Tau={CRATTT_PARAMS['tau']}")
print()

test_img = loaded_images[image_files[0]]
verified, stats = run_crattt_inference(test_img)

print(f"--- Inference Stats ---")
print(f"DINO proposals : {stats['n_proposals']}")
print(f"BARON regions  : {stats['n_regions']}")
print(f"Verified (pass): {stats['n_verified']}")
print(f"Rejected (fail): {stats['n_rejected']}")
print()

if verified:
    print(f"--- Verified Detections ---")
    for v in verified[:5]:
        print(f"  {v['label']:<20} "
              f"DINO={v['dino_score']:.3f}  "
              f"Soracle={v['soracle']:.3f}  "
              f"Rjoint={v['rjoint']:.4f}")

# --- 10.3 Corrupted Image Validation ---
print(f"\nValidating on severity-5 snow corruption...")
from imagecorruptions import corrupt as ic_corrupt

corrupted = ic_corrupt(test_img, corruption_name='snow', severity=5)
verified_c, stats_c = run_crattt_inference(corrupted)

print(f"--- Corrupted Inference Stats ---")
print(f"DINO proposals : {stats_c['n_proposals']}")
print(f"BARON regions  : {stats_c['n_regions']}")
print(f"Verified (pass): {stats_c['n_verified']}")
print(f"Rejected (fail): {stats_c['n_rejected']}")

# --- 10.4 Clean vs Corrupted Comparison ---
print(f"\n--- Clean vs Corrupted ---")
print(f"Verified clean    : {stats['n_verified']}")
print(f"Verified corrupted: {stats_c['n_verified']}")
delta = stats_c['n_verified'] - stats['n_verified']
print(f"Delta             : {delta:+d}")
print(f"('Negative delta under corruption is expected')")

# --- 10.5 Rjoint Distribution Check ---
if verified:
    rjoints = [v['rjoint'] for v in verified]
    print(f"\n--- Rjoint Distribution (clean) ---")
    print(f"Min : {min(rjoints):.4f}")
    print(f"Max : {max(rjoints):.4f}")
    print(f"Mean: {np.mean(rjoints):.4f}")

print("\n" + "="*50)
print("BLOCK 10 COMPLETE — Canonical CRATTT function ready")
print("="*50)

# ====================================================================
# BLOCK 10c: Empirically Calibrated Tau
# ====================================================================
# ============================================================
# BLOCK 10c: Empirically Calibrated Tau
# Tau updated based on Rjoint distribution analysis
# from Block 10b. This is the empirically justified threshold
# reported in Chapter 3 Section 3.9 pilot analysis.
#
# RECALIBRATED FOR SWIN-B: the values below are this run's
# actual Block 10b output, not tiny's. Mean separation
# (0.3263 - 0.3158 = 0.0105) is much smaller than tiny's
# 0.0303 -- Swin-B's CLIP-Oracle Rjoint scores barely
# distinguish clean from corrupted, consistent with its
# lower mCE measured in Block 7.
# ============================================================
import numpy as np
# Empirical values from Block 10b calibration (Swin-B, this run)
rjoint_clean_mean   = 0.3263
rjoint_corrupt_mean = 0.3158

# Calibrated tau: midpoint between clean and corrupt means
# Justified by pilot analysis in Section 3.9
TAU_CALIBRATED = round(
    (rjoint_clean_mean + rjoint_corrupt_mean) / 2, 3
)

# Update global CRATTT_PARAMS
CRATTT_PARAMS["tau"] = TAU_CALIBRATED

# Also define fixed tau for ablation comparison
TAU_ORIGINAL = 0.25
TAU_STRICT   = 0.380  # NOTE: this is now just below clean P75 (0.3881),
                       # not above it as originally designed for tiny --
                       # still usable as the "strict" ablation point, just
                       # flagging that the "above P75" framing no longer
                       # holds exactly for Swin-B.

print("="*50)
print("TTRV THRESHOLD CALIBRATION COMPLETE")
print("="*50)
print(f"Original tau (Chapter 3 pilot): {TAU_ORIGINAL}")
print(f"Calibrated tau (empirical):     {TAU_CALIBRATED}")
print(f"Strict tau (ablation):          {TAU_STRICT}")
print()
print(f"Clean Rjoint mean:    {rjoint_clean_mean:.4f}")
print(f"Corrupted Rjoint mean:{rjoint_corrupt_mean:.4f}")
print(f"Mean separation:      {rjoint_clean_mean - rjoint_corrupt_mean:.4f}")
print()
print(f"✅ CRATTT_PARAMS['tau'] updated to {TAU_CALIBRATED}")
print()

# Expected pass rates at calibrated tau (Swin-B, this run)
clean_p50   = 0.3136
corrupt_p25 = 0.2637
corrupt_p50 = 0.2925

print(f"--- Expected Pass Rates at τ={TAU_CALIBRATED} ---")
print(f"Clean images  : ~50% of detections pass")
print(f"Corrupted (S5): ~25% of detections pass")
print(f"This gives the selective filtering behaviour")
print(f"described in Chapter 3 Section 3.9")

# Document for dissertation
calibration_record = {
    "tau_original":        TAU_ORIGINAL,
    "tau_calibrated":      TAU_CALIBRATED,
    "tau_strict":          TAU_STRICT,
    "rjoint_clean_mean":   rjoint_clean_mean,
    "rjoint_corrupt_mean": rjoint_corrupt_mean,
    "mean_separation":     round(rjoint_clean_mean - rjoint_corrupt_mean, 4),
    "clean_n":             35,
    "corrupt_n":           31,
    "corruption_used":     "snow",
    "severity_used":       5,
    "n_images_calibration": 5
}

import json, os
calib_path = os.path.join(
    EVAL_PARAMS["save_dir"], "tau_calibration.json"
)
with open(calib_path, "w") as f:
    json.dump(calibration_record, f, indent=2)

print(f"\n✅ Calibration record saved: {calib_path}")
print("\n" + "="*50)
print("BLOCK 10c COMPLETE — Proceed to Block 11")
print("="*50)

# ====================================================================
# BLOCK 14: LoRA Adapter Injection -- RANK 4
# ====================================================================
# ============================================================
# BLOCK 14: LoRA Adapter Injection -- RANK 4 (primary)
# Injects trainable LoRA matrices into GroundingDINO's
# cross-modal neck (encoder + decoder query/value projections).
# All backbone weights remain frozen.
# Only LoRA matrices A and B are trainable.
# Reference: Hu et al. (2021) "LoRA: Low-Rank Adaptation"
# ============================================================
#
# NOTE ON RANK: this is the rank=4 configuration used for every
# primary result in Chapter 4 (Tables 4.6-4.11), including the
# formally powered N=2400 statistical test (Block 24e, Table 4.10).
# A separate rank=16 capacity-ablation pass (Table 4.11's last two
# rows) is run later, after Block 24f, by reloading the base model
# and re-injecting at rank=16 -- see "Block 14 (capacity ablation)"
# below. This cell stays at rank=4 throughout the main run.
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import json
import os

# --- 14.1 LoRA Linear Layer ---
class LoRALinear(nn.Module):
    """
    Replaces a Linear layer with a LoRA-augmented version.

    Weight update: W' = W + (B @ A) * scale
    Where:
        A : [rank, in_features]  -- down-projection (Kaiming init)
        B : [out_features, rank] -- up-projection   (zero init)
        scale = lora_alpha / rank

    B=0 at initialisation ensures no change to model output
    at the start of TTT. Only A and B are trainable.
    """
    def __init__(self, linear_layer, rank=4, lora_alpha=8):
        super().__init__()

        self.in_features  = linear_layer.in_features
        self.out_features = linear_layer.out_features
        self.rank         = rank
        self.scale        = lora_alpha / rank

        # Frozen original weights
        self.weight = nn.Parameter(
            linear_layer.weight.data.clone(),
            requires_grad=False
        )
        self.bias = nn.Parameter(
            linear_layer.bias.data.clone(),
            requires_grad=False
        ) if linear_layer.bias is not None else None

        # Trainable LoRA matrices
        self.lora_A = nn.Parameter(
            torch.zeros(rank, self.in_features)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(self.out_features, rank)
        )

        # Kaiming init for A, zeros for B
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        base  = nn.functional.linear(x, self.weight, self.bias)
        delta = (x @ self.lora_A.T @ self.lora_B.T) * self.scale
        return base + delta

    def extra_repr(self):
        return (f"in={self.in_features}, out={self.out_features}, "
                f"rank={self.rank}, scale={self.scale:.2f}")


# --- 14.2 LoRA Injection for GroundingDINO ---
def inject_lora_grounding_dino(model, rank=4, lora_alpha=8):
    """
    Injects LoRA into query and value projections of
    GroundingDINO's cross-modal neck only.

    Targeted components:
      - model.encoder: text enhancer + fusion attention layers
      - model.decoder: self_attn + encoder_attn_text layers

    Skipped components (frozen throughout):
      - model.backbone (vision encoder)
      - model.text_backbone (BERT text encoder)
    """
    n_injected = 0

    for name, module in list(model.named_modules()):

        if not (name.startswith('model.encoder') or
                name.startswith('model.decoder')):
            continue

        if not (name.endswith('.query') or
                name.endswith('.value')):
            continue

        if not isinstance(module, nn.Linear):
            continue

        parts  = name.split('.')
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part)

        lora_layer = LoRALinear(
            module, rank=rank, lora_alpha=lora_alpha
        ).to(device)
        setattr(parent, parts[-1], lora_layer)
        n_injected += 1

    for param in model.parameters():
        param.requires_grad = False

    lora_params = []
    for name, param in model.named_parameters():
        if 'lora_A' in name or 'lora_B' in name:
            param.requires_grad = True
            lora_params.append((name, param))

    return n_injected, lora_params


# --- 14.3 Inject ---
LORA_RANK  = 4
LORA_ALPHA = 8

print("Injecting LoRA adapters into GroundingDINO...")
print(f"Rank      : {LORA_RANK}")
print(f"Alpha     : {LORA_ALPHA}")
print(f"Scale     : {LORA_ALPHA / LORA_RANK:.2f}")
print(f"Targets   : query, value (encoder + decoder only)")
print()

n_injected, lora_params = inject_lora_grounding_dino(
    dino_model, rank=LORA_RANK, lora_alpha=LORA_ALPHA
)

print(f"✅ LoRA layers injected : {n_injected}")
print(f"✅ Trainable LoRA params: {len(lora_params)}")

# --- 14.4 Parameter Audit ---
total_params     = sum(p.numel() for p in dino_model.parameters())
trainable_params = sum(
    p.numel() for p in dino_model.parameters()
    if p.requires_grad
)
frozen_params = total_params - trainable_params

print(f"\n--- Parameter Audit ---")
print(f"Total parameters    : {total_params:,}")
print(f"Trainable (LoRA)    : {trainable_params:,}")
print(f"Frozen (backbone)   : {frozen_params:,}")
print(f"Trainable ratio     : "
      f"{100 * trainable_params / total_params:.4f}%")

assert trainable_params > 0, \
    "No trainable parameters -- injection failed"
assert trainable_params < total_params * 0.05, \
    "Too many trainable params -- check injection scope"
print(f"✅ Parameter audit passed")

# --- 14.5 Forward Pass Verification ---
print(f"\nVerifying forward pass after LoRA injection...")
test_img = loaded_images[image_files[0]]

inputs = dino_processor(
    images=test_img,
    text=DINO_TEXT_PROMPT,
    return_tensors="pt"
).to(device)

with torch.no_grad():
    outputs = dino_model(**inputs)

test_res = dino_processor\
    .post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        target_sizes=[test_img.shape[:2]],
        text_threshold=CRATTT_PARAMS["dino_text_thr"]
    )[0]

print(f"✅ Forward pass OK -- {len(test_res['boxes'])} detections")
print(f"   (B=0 init: output identical to pre-LoRA)")

# --- 14.6 VRAM Check ---
vram_used  = torch.cuda.memory_allocated() / 1e9
vram_total = torch.cuda.get_device_properties(0).total_memory / 1e9
vram_free  = vram_total - vram_used

print(f"\n--- VRAM After LoRA Injection ---")
print(f"Used  : {vram_used:.2f} GB")
print(f"Free  : {vram_free:.2f} GB")
print(f"Total : {vram_total:.2f} GB")

if vram_free < 3.0:
    print("⚠️  Less than 3GB free -- monitor carefully during backprop")
else:
    print("✅ Sufficient VRAM for TTT backpropagation")

# --- 14.7 Save LoRA Configuration ---
lora_config = {
    "rank":             LORA_RANK,
    "alpha":            LORA_ALPHA,
    "scale":            LORA_ALPHA / LORA_RANK,
    "target_modules":   ["query", "value"],
    "target_scope":     "model.encoder + model.decoder only",
    "n_injected":       n_injected,
    "n_lora_params":    len(lora_params),
    "trainable_params": trainable_params,
    "total_params":     total_params,
    "trainable_ratio":  round(
        100 * trainable_params / total_params, 6
    ),
    "reference":        "Hu et al. (2021) LoRA"
}

lora_path = os.path.join(
    EVAL_PARAMS["save_dir"], "lora_config.json"
)
with open(lora_path, "w") as f:
    json.dump(lora_config, f, indent=2)

print(f"\n✅ LoRA config saved: {lora_path}")
print("\n" + "="*50)
print("BLOCK 14 COMPLETE -- LoRA rank=4 injection verified")
print("="*50)

# ====================================================================
# Re-enable LoRA gradients before Block 24
# ====================================================================
# ============================================================
# Re-enable LoRA gradients before Block 24
# Block 23.1 froze ALL of dino_model's parameters, including
# the lora_A/lora_B tensors injected back in Block 22. The
# layers themselves are untouched (still rank=4, 36 of them),
# only their requires_grad flag was turned off. Re-enabling it
# here, not re-injecting, since re-injection on an already-
# wrapped model would silently match 0 layers (the same bug
# pattern from 16c/17/18/20/21/22).
# ============================================================
n_lora_reenabled = 0
for name, param in dino_model.named_parameters():
    if 'lora_A' in name or 'lora_B' in name:
        param.requires_grad = True
        n_lora_reenabled += 1

trainable = sum(p.numel() for p in dino_model.parameters() if p.requires_grad)
print(f"✅ Re-enabled grad on {n_lora_reenabled} LoRA tensors")
print(f"   Trainable params: {trainable:,} (should be 73,728)")
assert trainable == 73_728, f"Expected 73,728, got {trainable:,} — check for leftover state from another block"

# ====================================================================
# Restore CRATTT_PARAMS['tau']
# ====================================================================
# ============================================================
# Restore CRATTT_PARAMS['tau'] — confirmed Swin-B calibration values
# (Block 10c original run: rjoint_clean_mean=0.3263, rjoint_corrupt_mean=0.3158)
# ============================================================
rjoint_clean_mean   = 0.3263
rjoint_corrupt_mean = 0.3158

TAU_CALIBRATED = round((rjoint_clean_mean + rjoint_corrupt_mean) / 2, 3)
CRATTT_PARAMS["tau"] = TAU_CALIBRATED

print(f"✅ CRATTT_PARAMS['tau'] restored to {TAU_CALIBRATED}")

# ====================================================================
# BLOCK 24 PRE-FLIGHT CHECK
# ====================================================================
# ============================================================
# BLOCK 24 — PRE-FLIGHT CHECK
# Run this immediately before Block 24.
# Block 24 does NOT need CLIP, compute_soracle,
# find_consistent_boxes, get_pseudo_gt, or map_clean_dino.
# It defines all its own helper functions internally.
# ============================================================

import torch

def _exists(name):
    """True if the variable exists in the global namespace."""
    import builtins
    return name in globals() or name in vars(builtins)

def _get(name, default=None):
    return globals().get(name, default)

# ── Required variables ────────────────────────────────────────
checks = {
    # Core model objects
    "dino_model":
        _exists("dino_model"),
    "dino_processor":
        _exists("dino_processor"),

    # LoRA injection: 36 layers, exactly 73,728 trainable params
    "lora_injected":
        _exists("dino_model") and
        sum(p.numel() for p in _get("dino_model").parameters()
            if p.requires_grad) == 73_728,

    # CRATTT config with correct tau
    "CRATTT_PARAMS":
        _exists("CRATTT_PARAMS") and
        isinstance(_get("CRATTT_PARAMS"), dict),
    "tau_is_0.321":
        _exists("CRATTT_PARAMS") and
        _get("CRATTT_PARAMS", {}).get("tau") == 0.321,
    "dino_text_thr_set":
        _exists("CRATTT_PARAMS") and
        "dino_text_thr" in _get("CRATTT_PARAMS", {}),

    # Text prompt
    "DINO_TEXT_PROMPT":
        _exists("DINO_TEXT_PROMPT") and
        isinstance(_get("DINO_TEXT_PROMPT"), str) and
        len(_get("DINO_TEXT_PROMPT", "")) > 0,

    # COCO class map (dict str → int)
    "COCO_MAP":
        _exists("COCO_MAP") and
        isinstance(_get("COCO_MAP"), dict) and
        len(_get("COCO_MAP", {})) > 0,

    # Image data
    "image_files_loaded":
        _exists("image_files") and
        len(_get("image_files", [])) >= 20,
    "loaded_images_dict":
        _exists("loaded_images") and
        len(_get("loaded_images", {})) >= 20,
    "img_id_map":
        _exists("img_id_map") and
        len(_get("img_id_map", {})) >= 20,

    # COCO ground truth + evaluation
    "coco_gt":
        _exists("coco_gt"),
    "compute_map":
        _exists("compute_map") and
        callable(_get("compute_map")),
}

# ── VRAM ──────────────────────────────────────────────────────
vram_total = torch.cuda.get_device_properties(0).total_memory
vram_used  = torch.cuda.memory_allocated()
vram_free  = (vram_total - vram_used) / 1e9
vram_ok    = vram_free > 8.0

# ── Print results ─────────────────────────────────────────────
print("=" * 55)
print("BLOCK 24 PRE-FLIGHT CHECK")
print("=" * 55)

MAX_LEN  = max(len(k) for k in checks)
all_ok   = True
failures = []

for name, status in checks.items():
    icon = "✅" if status else "❌"
    print(f"  {icon}  {name:<{MAX_LEN}}")
    if not status:
        all_ok = False
        failures.append(name)

print()
vram_icon = "✅" if vram_ok else "❌"
print(f"  {vram_icon}  {'VRAM free':<{MAX_LEN}}  {vram_free:.2f} GB "
      f"({'≥ 8 GB required' if vram_ok else '< 8 GB — clear memory first'})")
print()

# ── Final verdict ─────────────────────────────────────────────
if all_ok and vram_ok:
    print("✅  All checks passed — safe to run Block 24.")
else:
    print("❌  Pre-flight failed. Fix the items below before proceeding:\n")
    if not vram_ok:
        print("  • VRAM: run  torch.cuda.empty_cache()  or restart the session.")
    for f in failures:
        guide = {
            "dino_model":           "Re-run the GroundingDINO model-loading block.",
            "dino_processor":       "Re-run the GroundingDINO model-loading block.",
            "lora_injected":        "Re-run the LoRA injection block (should print '36 layers, 73,728 params').",
            "CRATTT_PARAMS":        "Re-run the CRATTT configuration / params block.",
            "tau_is_0.335":         "Re-run the CRATTT params block and verify tau=0.335.",
            "dino_text_thr_set":    "Re-run the CRATTT params block; ensure 'dino_text_thr' key exists.",
            "DINO_TEXT_PROMPT":     "Re-run the CRATTT params block; ensure DINO_TEXT_PROMPT is defined.",
            "COCO_MAP":             "Re-run the COCO class mapping block (defines str→int category dict).",
            "image_files_loaded":   "Re-run the image loading block; need ≥ 20 entries in image_files.",
            "loaded_images_dict":   "Re-run the image loading block; need ≥ 20 entries in loaded_images.",
            "img_id_map":           "Re-run the image loading block; need ≥ 20 entries in img_id_map.",
            "coco_gt":              "Re-run the COCO ground-truth loading block.",
            "compute_map":          "Re-run the evaluation utilities block (defines compute_map function).",
        }.get(f, "Re-run the relevant setup block.")
        print(f"  • {f}: {guide}")

print()
print("=" * 55)

# ====================================================================
# BLOCK 24: INTERNAL TTRV -- Score-SNR Gated TTT (defines b24_run_dino, unpatched)
# ====================================================================
# ============================================================
# BLOCK 24: INTERNAL TTRV — Score-SNR Gated TTT
# Dada Victor Damilare | MRES7015 | University of Greater Manchester
# ============================================================
#
# FIXES APPLIED (this version):
# 1. dino_model.eval() forced in two places to guarantee
#    deterministic behaviour regardless of what mode a prior
#    block left the model in (top-level guard + inside
#    b24_run_dino() itself, the single choke point all other
#    helpers route through).
# 2. LoRA gradient re-enable: Block 23's adapter-head experiments
#    froze ALL of dino_model's parameters (including lora_A/
#    lora_B injected back in Block 22), so requires_grad would
#    be False on everything without this fix — opt_b24 would be
#    built from an empty parameter list and TTT would silently
#    do nothing.
# 3. LoRA B zeroed BEFORE calibration (24.5) and the gate
#    diagnostic (24.8), not just before the main loop (24.9).
#    Without this, lora_B still carries leftover weights from
#    Block 22's last-trained corruption (contrast) — meaning the
#    clean-image SNR_BASELINE and TAU_INTERNAL calibration, and
#    the gate diagnostic, would be computed against a model
#    silently contaminated by an unrelated experiment, not the
#    intended clean rank=4-but-untrained baseline.
# ============================================================
#
# SCIENTIFIC MOTIVATION
# ─────────────────────
# Blocks 15–23c established a definitive architectural constraint:
# the frozen external CLIP Oracle (Soracle) is DECOUPLED from
# LoRA updates inside GroundingDINO. When LoRA adapts DINO's
# encoder, the Oracle cannot see the change — the gate stays shut.
# This is the Representational Asymmetry Problem (Section 5.5).
#
# BLOCK 24 SOLUTION — INTERNAL TTRV:
# Replace the external CLIP Oracle with GroundingDINO's own
# multi-view Score Signal-to-Noise Ratio (Score-SNR).
#
#   S_snr = mean(score across k views) / (std(score) + ε)
#
# Internal Gate:
#   Rjoint_int = IoU_consensus^α × S_snr_norm^β ≥ τ_internal
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import json
import os
import random as _rnd

from PIL import Image as PILImage
from imagecorruptions import corrupt as ic_corrupt
from torchvision.ops import box_iou
from tqdm.notebook import tqdm
from IPython.display import display

print("=" * 65)
print("BLOCK 24: INTERNAL TTRV — Score-SNR Gated TTT")
print("=" * 65)
print()

# ─────────────────────────────────────────────────────────────
# 24.0  FORCE EVAL MODE + RE-ENABLE LORA GRADIENTS + ZERO LORA B
# ─────────────────────────────────────────────────────────────
was_training = dino_model.training
dino_model.eval()
print(f"  Model mode before fix : {'TRAIN' if was_training else 'eval'}")
print(f"  Model mode now        : eval (forced)")
if was_training:
    print("  ⚠️  Model was left in TRAIN mode by a prior block.")
    print("     This would have caused irreproducible SNR statistics.")
print()

# FIX 2: re-enable gradients on the existing LoRA tensors.
# Block 23.1 froze ALL of dino_model's parameters. The LoRA
# layers themselves are untouched (still rank=4, 36 of them,
# from Block 22's injection) — only requires_grad was turned
# off. Re-enabling it, not re-injecting: re-injection on an
# already-wrapped model would silently match 0 layers (the same
# bug pattern hit repeatedly in Blocks 16c/17/18/20/21/22).
n_lora_reenabled = 0
for name, param in dino_model.named_parameters():
    if 'lora_A' in name or 'lora_B' in name:
        param.requires_grad = True
        n_lora_reenabled += 1

trainable_check = sum(
    p.numel() for p in dino_model.parameters() if p.requires_grad
)
print(f"  ✅ Re-enabled grad on {n_lora_reenabled} LoRA tensors")
print(f"     Trainable params: {trainable_check:,} (should be 73,728)")
assert trainable_check == 73_728, (
    f"Expected 73,728 trainable params, got {trainable_check:,} — "
    f"check for leftover state from another block before continuing"
)

# FIX 3: zero lora_B NOW, before calibration/diagnostic run.
# Block 22's training left lora_B carrying weights from its last
# corruption (contrast). Block 23 only froze gradients, never
# zeroed or retrained these tensors — so without this, 24.5's
# calibration and 24.8's diagnostic would both run against a
# contaminated model, not a clean rank=4-but-untrained baseline.
n_zeroed = 0
for name, param in dino_model.named_parameters():
    if 'lora_B' in name:
        param.data.zero_()
        n_zeroed += 1
print(f"  ✅ Zeroed {n_zeroed} lora_B tensors "
      f"(clearing leftover weights from Block 22)")
print()

# ─────────────────────────────────────────────────────────────
# 24.1  CONFIGURATION
# ─────────────────────────────────────────────────────────────
B24 = {
    "n_views":         5,
    "iou_thr":         0.40,
    "consistency_thr": 2,

    "snr_eps":   1e-4,
    "alpha":     0.40,
    "beta":      0.60,

    "ttt_steps": 5,
    "ttt_lr":    1e-4,
    "max_norm":  1.0,

    "n_images":  20,
    "corruptions": [
        ("Noise",   "gaussian_noise", 5),
        ("Blur",    "motion_blur",    5),
        ("Weather", "snow",           5),
        ("Digital", "contrast",       5),
    ],

    "n_calib": 10,
}

print("Configuration loaded:")
for k, v in B24.items():
    if k != "corruptions":
        print(f"  {k:20s}: {v}")
print()


# ─────────────────────────────────────────────────────────────
# 24.2  AUGMENTATION (photometric only — boxes stay valid)
# ─────────────────────────────────────────────────────────────
import torchvision.transforms.functional as TF
import torchvision.transforms as T


def b24_augment(image_np: np.ndarray, seed: int) -> np.ndarray:
    _rnd.seed(seed * 31 + 7)
    img = PILImage.fromarray(image_np.astype(np.uint8))

    brightness = 0.85 + _rnd.random() * 0.30
    contrast   = 0.85 + _rnd.random() * 0.30
    img = TF.adjust_brightness(img, brightness)
    img = TF.adjust_contrast(img, contrast)

    if seed % 3 == 0:
        img = TF.adjust_saturation(img, 0.80 + _rnd.random() * 0.40)
    elif seed % 3 == 1:
        img = T.GaussianBlur(kernel_size=3, sigma=(0.1, 0.4))(img)
    else:
        img = TF.adjust_hue(img, (-0.05 + _rnd.random() * 0.10))

    return np.array(img)


# ─────────────────────────────────────────────────────────────
# 24.3  SINGLE DINO INFERENCE (no gradient)
# ─────────────────────────────────────────────────────────────
def b24_run_dino(image_np: np.ndarray):
    """
    Runs GroundingDINO inference without gradients.
    Forces eval() mode before every forward pass, regardless of
    what mode the model was in beforehand. This is the single
    choke point all other helpers route through, so fixing it
    here also fixes b24_compute_snr, the calibration pass, and
    the TTT loop's post-update re-inference.
    """
    dino_model.eval()
    with torch.no_grad():
        inputs = dino_processor(
            images=image_np,
            text=DINO_TEXT_PROMPT,
            return_tensors="pt"
        ).to(device)
        outputs = dino_model(**inputs)
        results = dino_processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids,
            target_sizes=[image_np.shape[:2]],
            text_threshold=CRATTT_PARAMS["dino_text_thr"]
        )[0]

    label_key = "text_labels" if "text_labels" in results else "labels"
    raw_labels = results[label_key]
    labels = [str(l).lower().replace(".", "").strip() for l in raw_labels]

    return results["boxes"], results["scores"], labels


# ─────────────────────────────────────────────────────────────
# 24.4  MULTI-VIEW SCORE-SNR COMPUTATION
# ─────────────────────────────────────────────────────────────
def b24_compute_snr(image_np: np.ndarray) -> list:
    ref_boxes, ref_scores, ref_labels = b24_run_dino(image_np)

    if len(ref_boxes) == 0:
        return []

    view_outputs = []
    for v in range(1, B24["n_views"]):
        aug = b24_augment(image_np, seed=v)
        vb, vs, vl = b24_run_dino(aug)
        view_outputs.append((vb, vs, vl))

    detections = []
    for ref_box, ref_score, ref_label in zip(ref_boxes, ref_scores, ref_labels):
        clean_label = ref_label
        if clean_label not in COCO_MAP:
            continue

        scores_seen = [ref_score.item()]
        match_count = 1

        rb_exp = ref_box.unsqueeze(0)

        for (vb, vs, _) in view_outputs:
            if len(vb) == 0:
                continue
            ious = box_iou(rb_exp, vb)
            max_iou, best_j = ious[0].max(0)
            if max_iou.item() >= B24["iou_thr"]:
                scores_seen.append(vs[best_j].item())
                match_count += 1

        arr        = np.array(scores_seen)
        score_mean = float(arr.mean())
        score_std  = float(arr.std())
        s_snr      = score_mean / (score_std + B24["snr_eps"])
        iou_cons   = match_count / B24["n_views"]

        detections.append({
            "box":           ref_box,
            "label":         clean_label,
            "score_mean":    score_mean,
            "score_std":     score_std,
            "s_snr":         s_snr,
            "iou_consensus": iou_cons,
            "match_count":   match_count,
        })

    return detections


# ─────────────────────────────────────────────────────────────
# 24.5  CLEAN BASELINE CALIBRATION
# ─────────────────────────────────────────────────────────────
print("─" * 50)
print("24.5  Calibrating Internal Gate on Clean Images")
print("─" * 50)
print(f"  Model mode entering calibration: "
      f"{'TRAIN ⚠️' if dino_model.training else 'eval ✅'}")
print(f"  lora_B state entering calibration: zeroed (see 24.0)")

calib_snr    = []
calib_rjoint = []
min_cons     = B24["consistency_thr"] / B24["n_views"]

for img_path in image_files[: B24["n_calib"]]:
    raw = loaded_images[img_path]
    dets = b24_compute_snr(raw)
    for d in dets:
        if d["iou_consensus"] >= min_cons:
            calib_snr.append(d["s_snr"])
            rj = (d["iou_consensus"] ** B24["alpha"] *
                  d["s_snr"]         ** B24["beta"])
            calib_rjoint.append(rj)

if len(calib_rjoint) < 5:
    print("⚠️  Fewer than 5 calibration detections — using fallback values")
    SNR_BASELINE = 3.0
    TAU_INTERNAL = 0.45
else:
    SNR_BASELINE = float(np.percentile(calib_snr, 25))
    TAU_INTERNAL = float(np.percentile(calib_rjoint, 25))

    print(f"  Calib detections     : {len(calib_rjoint)}")
    print(f"  SNR mean (clean)     : {np.mean(calib_snr):.3f}")
    print(f"  SNR median (clean)   : {np.median(calib_snr):.3f}")
    print(f"  SNR p25  (baseline)  : {SNR_BASELINE:.3f}")
    print(f"  Rjoint mean (clean)  : {np.mean(calib_rjoint):.4f}")
    print(f"  τ_internal (p25)     : {TAU_INTERNAL:.4f}")

B24["snr_baseline"] = SNR_BASELINE
B24["tau_internal"] = TAU_INTERNAL
print()


# ─────────────────────────────────────────────────────────────
# 24.6  INTERNAL TTRV GATE APPLICATION
# ─────────────────────────────────────────────────────────────
def b24_apply_gate(detections: list):
    v_boxes, v_labels, v_rjoints = [], [], []

    for d in detections:
        snr_norm = min(d["s_snr"] / max(B24["snr_baseline"], 1e-6), 2.0)
        rjoint   = (d["iou_consensus"] ** B24["alpha"] *
                    snr_norm           ** B24["beta"])

        if rjoint >= B24["tau_internal"]:
            v_boxes.append(d["box"])
            v_labels.append(d["label"])
            v_rjoints.append(rjoint)

    return v_boxes, v_labels, v_rjoints


# ─────────────────────────────────────────────────────────────
# 24.7  TTT LOSS — COUPLED CONFIDENCE MAXIMISATION
# ─────────────────────────────────────────────────────────────
def b24_confidence_loss(image_np: np.ndarray,
                         verified_boxes: list,
                         device: torch.device):
    if len(verified_boxes) == 0:
        return None

    inputs = dino_processor(
        images=image_np,
        text=DINO_TEXT_PROMPT,
        return_tensors="pt"
    ).to(device)

    outputs = dino_model(**inputs)

    scores_raw = outputs.logits.sigmoid().max(dim=-1).values[0]

    img_h, img_w = image_np.shape[:2]
    pred_cxcywh  = outputs.pred_boxes[0]
    cx = pred_cxcywh[:, 0] * img_w
    cy = pred_cxcywh[:, 1] * img_h
    pw = pred_cxcywh[:, 2] * img_w
    ph = pred_cxcywh[:, 3] * img_h
    pred_xyxy = torch.stack(
        [cx - pw / 2, cy - ph / 2, cx + pw / 2, cy + ph / 2], dim=-1
    )

    vb_tensor = torch.stack(verified_boxes).to(device)

    with torch.no_grad():
        iou_mat = box_iou(vb_tensor, pred_xyxy.detach())

    best_iou_vals, best_q_ids = iou_mat.max(dim=1)
    valid_mask = best_iou_vals > 0.25

    if valid_mask.sum() == 0:
        return None

    matched_ids    = best_q_ids[valid_mask]
    scores_matched = scores_raw[matched_ids]

    loss = -scores_matched.mean()
    return loss


# ─────────────────────────────────────────────────────────────
# 24.8  DIAGNOSTIC — Verify gate fires on corrupted image
# ─────────────────────────────────────────────────────────────
print("─" * 50)
print("24.8  Gate Diagnostic on Sample Corrupted Image")
print("─" * 50)

_test_raw   = loaded_images[image_files[0]]
_test_c_img = ic_corrupt(_test_raw, corruption_name="gaussian_noise", severity=5)
_test_dets  = b24_compute_snr(_test_c_img)
_vb, _vl, _vr = b24_apply_gate(_test_dets)

print(f"  DINO proposals (corrupted) : {len(_test_dets)}")
print(f"  Gate passed (verified)     : {len(_vb)}")
if len(_test_dets) > 0:
    _snr_vals = [d["s_snr"] for d in _test_dets]
    print(f"  SNR range (corrupted)      : [{min(_snr_vals):.2f}, {max(_snr_vals):.2f}]")
    print(f"  SNR mean  (corrupted)      : {np.mean(_snr_vals):.2f}  (clean baseline: {SNR_BASELINE:.2f})")

if len(_vb) == 0:
    print()
    print("  ⚠️  Gate yielded zero verified detections.")
    print(f"  → Current tau_internal = {TAU_INTERNAL:.4f}")
    print("  → Try: B24['tau_internal'] *= 0.7  then re-run 24.8")
else:
    print(f"  ✅ Gate is active — {len(_vb)} detections verified")
print()


# ─────────────────────────────────────────────────────────────
# 24.9  RESET LORA + INITIALISE OPTIMISER
# (lora_B already zeroed in 24.0; re-zeroed here too, harmless
#  and keeps this section self-contained as a clean reset point
#  immediately before the main loop)
# ─────────────────────────────────────────────────────────────
print("─" * 50)
print("24.9  Resetting LoRA B matrices to zero")
print("─" * 50)

for name, param in dino_model.named_parameters():
    if "lora_B" in name:
        param.data.zero_()

n_trainable = sum(p.numel() for p in dino_model.parameters()
                  if p.requires_grad)
print(f"  ✅ LoRA reset — trainable params: {n_trainable:,}")
assert n_trainable == 73_728, (
    f"Expected 73,728 trainable params, got {n_trainable:,}"
)

opt_b24 = torch.optim.AdamW(
    [p for p in dino_model.parameters() if p.requires_grad],
    lr=B24["ttt_lr"],
    weight_decay=1e-4,
)
print(f"  ✅ AdamW initialised (lr={B24['ttt_lr']})")
print()


# ─────────────────────────────────────────────────────────────
# 24.10  MAIN EVALUATION LOOP
# ─────────────────────────────────────────────────────────────
print("─" * 50)
print("24.10  Main Evaluation")
print("─" * 50)
print()

all_rows = []

for (cat, corruption, severity) in B24["corruptions"]:

    for name, param in dino_model.named_parameters():
        if "lora_B" in name:
            param.data.zero_()

    cat_rows   = []
    weight_log = []

    for img_path in tqdm(image_files[: B24["n_images"]],
                          desc=f"{corruption} sev{severity}"):

        img_id  = img_id_map[os.path.basename(img_path)]
        raw_img = loaded_images[img_path]
        c_img   = ic_corrupt(raw_img,
                              corruption_name=corruption,
                              severity=severity)

        dino_model.eval()
        boxes_b, scores_b, labels_b = b24_run_dino(c_img)

        preds_baseline = [
            {
                "image_id":    img_id,
                "category_id": COCO_MAP[l],
                "bbox": [b[0].item(), b[1].item(),
                         (b[2] - b[0]).item(), (b[3] - b[1]).item()],
                "score": s.item(),
            }
            for b, s, l in zip(boxes_b, scores_b, labels_b)
            if l in COCO_MAP
        ]
        mAP_base, _ = compute_map(preds_baseline, coco_gt, [img_id])

        dets = b24_compute_snr(c_img)
        v_boxes, v_labels, v_rjoints = b24_apply_gate(dets)

        preds_crattt = [
            {
                "image_id":    img_id,
                "category_id": COCO_MAP[l],
                "bbox": [b[0].item(), b[1].item(),
                         (b[2] - b[0]).item(), (b[3] - b[1]).item()],
                "score": rj,
            }
            for b, l, rj in zip(v_boxes, v_labels, v_rjoints)
            if l in COCO_MAP
        ]
        mAP_crattt, _ = compute_map(preds_crattt, coco_gt, [img_id])

        mAP_ttt    = mAP_crattt
        ttt_fired  = False
        pre_loss_v = None

        if len(v_boxes) > 0:
            dino_model.train()

            for step in range(B24["ttt_steps"]):
                opt_b24.zero_grad()
                loss = b24_confidence_loss(c_img, v_boxes, device)

                if loss is not None and loss.requires_grad:
                    if pre_loss_v is None:
                        pre_loss_v = round(loss.item(), 5)
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        [p for p in dino_model.parameters()
                         if p.requires_grad],
                        max_norm=B24["max_norm"]
                    )
                    opt_b24.step()
                    ttt_fired = True

            dino_model.eval()

            if ttt_fired:
                boxes_t, scores_t, labels_t = b24_run_dino(c_img)
                preds_ttt = [
                    {
                        "image_id":    img_id,
                        "category_id": COCO_MAP[l],
                        "bbox": [b[0].item(), b[1].item(),
                                 (b[2] - b[0]).item(),
                                 (b[3] - b[1]).item()],
                        "score": s.item(),
                    }
                    for b, s, l in zip(boxes_t, scores_t, labels_t)
                    if l in COCO_MAP
                ]
                mAP_ttt, _ = compute_map(preds_ttt, coco_gt, [img_id])

                lora_delta = max(
                    p.data.abs().max().item()
                    for n, p in dino_model.named_parameters()
                    if "lora_B" in n
                )
                weight_log.append(lora_delta)

        cat_rows.append({
            "category":     cat,
            "corruption":   corruption,
            "img_id":       img_id,
            "mAP_baseline": round(float(mAP_base),   4),
            "mAP_crattt":   round(float(mAP_crattt), 4),
            "mAP_ttt":      round(float(mAP_ttt),    4),
            "TTT_gain":     round(float(mAP_ttt - mAP_crattt), 4),
            "n_verified":   len(v_boxes),
            "ttt_fired":    ttt_fired,
            "pre_loss":     pre_loss_v,
        })

    all_rows.extend(cat_rows)

    df_cat    = pd.DataFrame(cat_rows)
    mean_gain = df_cat["TTT_gain"].mean()
    pos_imgs  = int((df_cat["TTT_gain"] > 0).sum())
    fired_n   = int(df_cat["ttt_fired"].sum())
    mean_ver  = df_cat["n_verified"].mean()
    mean_wt   = float(np.mean(weight_log)) if weight_log else 0.0

    print(f"[{cat:7s} | {corruption:15s} | sev{severity}]  "
          f"TTT gain: {mean_gain:+.4f}  |  "
          f"+ve: {pos_imgs}/{B24['n_images']}  |  "
          f"Fired: {fired_n}/{B24['n_images']}  |  "
          f"VerifiedAvg: {mean_ver:.1f}  |  "
          f"LoRA Δ: {mean_wt:.5f}")


# ─────────────────────────────────────────────────────────────
# 24.11  RESULTS SUMMARY
# ─────────────────────────────────────────────────────────────
df_b24 = pd.DataFrame(all_rows)

summary = (
    df_b24
    .groupby("corruption")
    .agg(
        Baseline   = ("mAP_baseline", "mean"),
        CRATTT_Int = ("mAP_crattt",   "mean"),
        CRATTT_TTT = ("mAP_ttt",      "mean"),
        TTT_gain   = ("TTT_gain",     "mean"),
        Verified   = ("n_verified",   "mean"),
        Fired      = ("ttt_fired",    "sum"),
    )
    .round(4)
)

print()
print("=" * 65)
print("BLOCK 24 RESULTS — INTERNAL TTRV + COUPLED CONFIDENCE TTT")
print("=" * 65)
display(summary)

overall_gain = float(df_b24["TTT_gain"].mean())
pos_total    = int((df_b24["TTT_gain"] > 0).sum())
total        = len(df_b24)
mean_ver     = df_b24["n_verified"].mean()

print(f"\nOverall TTT gain         : {overall_gain:+.4f}")
print(f"Images with TTT gain > 0 : {pos_total}/{total}")
print(f"Mean verified / image    : {mean_ver:.2f}")
print(f"τ_internal used          : {TAU_INTERNAL:.4f}")
print(f"SNR baseline used        : {SNR_BASELINE:.3f}")

os.makedirs("/kaggle/working/tables", exist_ok=True)
os.makedirs("/kaggle/working/results", exist_ok=True)
csv_out = "/kaggle/working/tables/table_block24_internal_ttrv.csv"
df_b24.to_csv(csv_out, index=False)

with open("/kaggle/working/results/block24_summary.json", "w") as f:
    json.dump({
        "block":          "24",
        "method":         "Internal_TTRV_Score_SNR",
        "model_mode_fix_applied": True,
        "was_training_before_fix": was_training,
        "lora_grad_reenabled": n_lora_reenabled,
        "lora_b_zeroed_pre_calibration": n_zeroed,
        "n_images":       B24["n_images"],
        "n_views":        B24["n_views"],
        "tau_internal":   round(TAU_INTERNAL, 4),
        "snr_baseline":   round(SNR_BASELINE, 3),
        "overall_gain":   round(overall_gain, 4),
        "positive_images": pos_total,
        "total_images":   total,
        "mean_verified":  round(float(mean_ver), 2),
    }, f, indent=2)

print(f"\n✅ Saved: {csv_out}")
print()
print("=" * 65)
print("BLOCK 24 COMPLETE")
print("=" * 65)

# ====================================================================
# PREREQUISITE for PATCHED b24_run_dino (Section C)
# ====================================================================
# ============================================================
# PREREQUISITE for PATCHED b24_run_dino — pulled forward from
# Phase 5 Section C, since the patch needs these three objects
# and Phase 5 doesn't otherwise run until after Block 24f.
# Safe to leave Phase 5's own Section C running later too, it
# just redefines the same things identically (idempotent).
# ============================================================
category_order = list(COCO_MAP.keys())
tokenizer = dino_processor.tokenizer
tok_with_offsets = tokenizer(
    DINO_TEXT_PROMPT, return_offsets_mapping=True,
    add_special_tokens=True, return_tensors=None,
)
offsets       = tok_with_offsets["offset_mapping"]
token_ids_ref = tok_with_offsets["input_ids"]

_sanity_inputs = dino_processor(
    images=loaded_images[image_files[0]], text=DINO_TEXT_PROMPT, return_tensors="pt"
).to(device)
actual_input_ids = _sanity_inputs.input_ids[0].cpu().tolist()
if token_ids_ref != actual_input_ids:
    raise RuntimeError(
        "Tokenization mismatch between offset mapping and model inputs -- "
        "category span mapping would be WRONG. Stop and investigate."
    )

def build_category_token_spans(text_prompt, category_names, offsets):
    spans = {}
    search_start = 0
    for cat in category_names:
        idx = text_prompt.find(cat, search_start)
        if idx == -1:
            idx = text_prompt.lower().find(cat.lower(), search_start)
        if idx == -1:
            spans[cat] = []
            continue
        start_char, end_char = idx, idx + len(cat)
        search_start = end_char
        token_ids = [i for i, (s, e) in enumerate(offsets)
                     if not (s == 0 and e == 0) and s < end_char and e > start_char]
        spans[cat] = token_ids
    return spans

category_token_spans = build_category_token_spans(DINO_TEXT_PROMPT, category_order, offsets)
n_mapped = sum(1 for c in category_order if category_token_spans[c])
print(f"✅ Prerequisite: category token spans built -- {n_mapped}/{len(category_order)} categories mapped")

def get_category_distribution(outputs, category_token_spans, category_order):
    logits = outputs.logits[0]
    scores_sigmoid = logits.sigmoid()
    cat_score_cols = []
    for cat in category_order:
        tids = category_token_spans.get(cat, [])
        if len(tids) == 0:
            cat_score_cols.append(torch.zeros(scores_sigmoid.shape[0], device=scores_sigmoid.device))
        else:
            cat_score_cols.append(scores_sigmoid[:, tids].max(dim=-1).values)
    cat_scores_raw = torch.stack(cat_score_cols, dim=-1)
    cat_dist = torch.softmax(cat_scores_raw, dim=-1)
    return cat_scores_raw, cat_dist

# ====================================================================
# PATCHED b24_run_dino
# ====================================================================
# ============================================================
# PATCHED b24_run_dino — fixes composite-phrase silent-drop bug
# Replaces the library's post_process_grounded_object_detection
# (which merges adjacent categories into composite phrases like
# "chair couch") with clean per-category argmax extraction.
# Same signature as before, so every downstream block that calls
# b24_run_dino inherits the fix automatically.
#
# CONFIRMED IMPACT (N=100, Swin-B): mean mAP 0.6120 -> 0.6711
# (+0.0591, Wilcoxon p=0.000004), 28/100 images improved, 0 worse.
# ============================================================

BOX_THRESHOLD = 0.25  # confirmed correct box-confidence gate

def b24_run_dino(image_np: np.ndarray):
    dino_model.eval()
    with torch.no_grad():
        inputs = dino_processor(images=image_np, text=DINO_TEXT_PROMPT, return_tensors="pt").to(device)
        outputs = dino_model(**inputs)

    cat_scores_raw, _ = get_category_distribution(outputs, category_token_spans, category_order)
    max_raw_scores, max_cat_idx = cat_scores_raw.max(dim=-1)
    keep_mask = max_raw_scores >= BOX_THRESHOLD
    keep_indices = keep_mask.nonzero(as_tuple=True)[0]

    if len(keep_indices) == 0:
        return torch.empty((0, 4)), torch.empty((0,)), []

    img_h, img_w = image_np.shape[:2]
    pred_cxcywh = outputs.pred_boxes[0]
    cx = pred_cxcywh[:, 0] * img_w
    cy = pred_cxcywh[:, 1] * img_h
    pw = pred_cxcywh[:, 2] * img_w
    ph = pred_cxcywh[:, 3] * img_h
    pred_xyxy = torch.stack([cx - pw/2, cy - ph/2, cx + pw/2, cy + ph/2], dim=-1)

    boxes  = pred_xyxy[keep_indices]
    scores = max_raw_scores[keep_indices]
    labels = [category_order[i] for i in max_cat_idx[keep_indices].tolist()]

    return boxes, scores, labels

print("✅ b24_run_dino patched -- clean argmax extraction, box_threshold=0.25")
print("   Every downstream block (Block 5, 24-24f, b24_compute_snr/b24_apply_gate)")
print("   now inherits the fix automatically.")

# ====================================================================
# Patch verification
# ====================================================================
import inspect
src = inspect.getsource(b24_run_dino)
if "post_process_grounded_object_detection" in src:
    print("❌ WARNING: still unpatched")
elif "BOX_THRESHOLD" in src:
    print("✅ Confirmed: patched version active")

# ====================================================================
# BLOCK 24b: Fixed Two-Pass Calibration
# ====================================================================

# ============================================================
# BLOCK 24b: INTERNAL TTRV — Fixed Two-Pass Calibration
# + PER-IMAGE EPISODIC RESET FIX
# Dada Victor Damilare | MRES7015 | University of Greater Manchester
# ============================================================
#
# WHY THIS BLOCK EXISTS
# ─────────────────────
# Block 24 had a calibration bug (raw vs normalised Rjoint scale
# mismatch) — fixed in 24b.2 below via two-pass calibration.
#
# SECOND BUG FOUND AND FIXED HERE (24b.5):
# LoRA's B matrices were only reset once per corruption TYPE,
# not once per IMAGE. This meant image i's TTT update could
# leak into image i+1's "Baseline" measurement within the same
# corruption loop, since the model was never returned to its
# frozen state between images. This made Baseline, CRATTT_Int,
# and CRATTT_TTT all path-dependent on the order and outcome of
# every prior image — violating standard episodic TTT, where
# each test instance must adapt from the same fixed starting
# point. Fixed by resetting LoRA + reinitialising the optimiser
# before every single image.
# ============================================================

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import json
import os

from imagecorruptions import corrupt as ic_corrupt
from tqdm.notebook import tqdm
from IPython.display import display

print("=" * 65)
print("BLOCK 24b: INTERNAL TTRV — Fixed Calibration + Episodic Reset")
print("=" * 65)
print()

# ─────────────────────────────────────────────────────────────
# 24b.1  VERIFY BLOCK 24 FUNCTIONS EXIST
# ─────────────────────────────────────────────────────────────
required = [
    "b24_augment", "b24_run_dino", "b24_compute_snr",
    "b24_apply_gate", "b24_confidence_loss", "B24",
]
missing = [f for f in required if f not in globals()]
if missing:
    raise RuntimeError(
        f"These functions from Block 24 are missing: {missing}\n"
        "Re-run Block 24 first (the full block, not just 24b)."
    )
print("✅ All Block 24 helper functions present")
print()

# ─────────────────────────────────────────────────────────────
# 24b.2  FIXED TWO-PASS CALIBRATION (unchanged from before)
# ─────────────────────────────────────────────────────────────
print("─" * 50)
print("24b.2  Fixed Two-Pass Calibration")
print("─" * 50)

min_cons = B24["consistency_thr"] / B24["n_views"]

raw_snr_vals  = []
raw_det_cache = []

for img_path in image_files[: B24["n_calib"]]:
    raw_img = loaded_images[img_path]
    dets    = b24_compute_snr(raw_img)
    raw_det_cache.append(dets)
    for d in dets:
        if d["iou_consensus"] >= min_cons:
            raw_snr_vals.append(d["s_snr"])

if len(raw_snr_vals) < 5:
    SNR_BASELINE_24b = 3.0
    print("⚠️  Fewer than 5 calibration points — using fallback SNR_BASELINE = 3.0")
else:
    SNR_BASELINE_24b = float(np.percentile(raw_snr_vals, 25))

print(f"  Pass 1 — SNR values collected : {len(raw_snr_vals)}")
print(f"  SNR mean  (clean)             : {np.mean(raw_snr_vals):.2f}")
print(f"  SNR median (clean)            : {np.median(raw_snr_vals):.2f}")
print(f"  SNR p25 → SNR_BASELINE        : {SNR_BASELINE_24b:.3f}")

norm_rjoint_vals = []
for dets in raw_det_cache:
    for d in dets:
        if d["iou_consensus"] >= min_cons:
            snr_norm = min(d["s_snr"] / max(SNR_BASELINE_24b, 1e-6), 2.0)
            rj = (d["iou_consensus"] ** B24["alpha"] *
                  snr_norm           ** B24["beta"])
            norm_rjoint_vals.append(rj)

if len(norm_rjoint_vals) < 5:
    TAU_INTERNAL_24b = 0.30
    print("⚠️  Fewer than 5 normalised Rjoint values — using fallback τ = 0.30")
else:
    TAU_INTERNAL_24b = float(np.percentile(norm_rjoint_vals, 25))

print()
print(f"  Pass 2 — Normalised Rjoint values : {len(norm_rjoint_vals)}")
print(f"  Rjoint mean                       : {np.mean(norm_rjoint_vals):.4f}")
print(f"  Rjoint median                     : {np.median(norm_rjoint_vals):.4f}")
print(f"  τ_internal (p25) → TAU_INTERNAL   : {TAU_INTERNAL_24b:.4f}")
print()

B24["snr_baseline"] = SNR_BASELINE_24b
B24["tau_internal"] = TAU_INTERNAL_24b

# ─────────────────────────────────────────────────────────────
# 24b.3  GATE DIAGNOSTIC (unchanged)
# ─────────────────────────────────────────────────────────────
print("─" * 50)
print("24b.3  Gate Diagnostic — Corrupted Sample Image")
print("─" * 50)

_test_raw   = loaded_images[image_files[0]]
_test_c_img = ic_corrupt(_test_raw, corruption_name="gaussian_noise", severity=5)
_test_dets  = b24_compute_snr(_test_c_img)
_vb, _vl, _vr = b24_apply_gate(_test_dets)

print(f"  DINO proposals (corrupted)   : {len(_test_dets)}")
print(f"  Gate passed (verified)       : {len(_vb)}")
if _test_dets:
    _snr = [d["s_snr"] for d in _test_dets]
    _snr_norm = [min(s / max(SNR_BASELINE_24b, 1e-6), 2.0) for s in _snr]
    _iou      = [d["iou_consensus"] for d in _test_dets]
    _rj       = [ic**B24["alpha"] * sn**B24["beta"]
                 for ic, sn in zip(_iou, _snr_norm)]
    print(f"  Rjoint range                 : [{min(_rj):.3f}, {max(_rj):.3f}]")
    print(f"  τ_internal                   : {TAU_INTERNAL_24b:.4f}")

if len(_vb) == 0:
    print()
    print("  ⚠️  Still zero verified detections after calibration fix.")
    print("  Applying emergency tau reduction: τ × 0.6")
    B24["tau_internal"] = round(TAU_INTERNAL_24b * 0.6, 4)
    TAU_INTERNAL_24b    = B24["tau_internal"]
    _vb, _vl, _vr       = b24_apply_gate(_test_dets)
    print(f"  New τ_internal: {TAU_INTERNAL_24b:.4f}")
    print(f"  Gate passed after reduction: {len(_vb)}")
else:
    print(f"  ✅ Gate is active — {len(_vb)} verified on sample corrupted image")
print()

# ─────────────────────────────────────────────────────────────
# 24b.4  INITIAL LORA RESET (kept for a clean starting state;
# the real per-episode reset now happens inside 24b.5)
# ─────────────────────────────────────────────────────────────
print("─" * 50)
print("24b.4  Initial LoRA Reset")
print("─" * 50)

def reset_lora_b():
    for name, param in dino_model.named_parameters():
        if "lora_B" in name:
            param.data.zero_()

reset_lora_b()
n_trainable = sum(p.numel() for p in dino_model.parameters()
                  if p.requires_grad)
print(f"  ✅ LoRA reset — trainable params: {n_trainable:,}")
print()

# ─────────────────────────────────────────────────────────────
# 24b.5  MAIN EVALUATION LOOP — FIXED: per-image episodic reset
# ─────────────────────────────────────────────────────────────
print("─" * 50)
print("24b.5  Main Evaluation (per-image episodic reset)")
print("─" * 50)
print()

all_rows_24b = []

for (cat, corruption, severity) in B24["corruptions"]:

    cat_rows   = []
    weight_log = []

    for img_path in tqdm(image_files[: B24["n_images"]],
                          desc=f"{corruption} sev{severity}"):

        # ── FIX: fresh LoRA state + fresh optimiser, every image ──
        reset_lora_b()
        opt_img = torch.optim.AdamW(
            [p for p in dino_model.parameters() if p.requires_grad],
            lr=B24["ttt_lr"],
            weight_decay=1e-4,
        )

        img_id  = img_id_map[os.path.basename(img_path)]
        raw_img = loaded_images[img_path]
        c_img   = ic_corrupt(raw_img,
                              corruption_name=corruption,
                              severity=severity)

        # ── A: Baseline (guaranteed frozen — model just reset) ──
        dino_model.eval()
        boxes_b, scores_b, labels_b = b24_run_dino(c_img)

        preds_baseline = [
            {
                "image_id":    img_id,
                "category_id": COCO_MAP[l],
                "bbox": [b[0].item(), b[1].item(),
                         (b[2]-b[0]).item(), (b[3]-b[1]).item()],
                "score": s.item(),
            }
            for b, s, l in zip(boxes_b, scores_b, labels_b)
            if l in COCO_MAP
        ]
        mAP_base, _ = compute_map(preds_baseline, coco_gt, [img_id])

        # ── B: Internal TTRV (no TTT) ─────────────────────────
        dets = b24_compute_snr(c_img)
        v_boxes, v_labels, v_rjoints = b24_apply_gate(dets)

        preds_crattt = [
            {
                "image_id":    img_id,
                "category_id": COCO_MAP[l],
                "bbox": [b[0].item(), b[1].item(),
                         (b[2]-b[0]).item(), (b[3]-b[1]).item()],
                "score": rj,
            }
            for b, l, rj in zip(v_boxes, v_labels, v_rjoints)
            if l in COCO_MAP
        ]
        mAP_crattt, _ = compute_map(preds_crattt, coco_gt, [img_id])

        # ── C: TTT — starts from the same frozen state every time ──
        mAP_ttt   = mAP_crattt
        ttt_fired = False

        if len(v_boxes) > 0:
            dino_model.train()

            for _ in range(B24["ttt_steps"]):
                opt_img.zero_grad()
                loss = b24_confidence_loss(c_img, v_boxes, device)
                if loss is not None and loss.requires_grad:
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        [p for p in dino_model.parameters()
                         if p.requires_grad],
                        max_norm=B24["max_norm"],
                    )
                    opt_img.step()
                    ttt_fired = True

            dino_model.eval()

            if ttt_fired:
                boxes_t, scores_t, labels_t = b24_run_dino(c_img)
                preds_ttt = [
                    {
                        "image_id":    img_id,
                        "category_id": COCO_MAP[l],
                        "bbox": [b[0].item(), b[1].item(),
                                 (b[2]-b[0]).item(), (b[3]-b[1]).item()],
                        "score": s.item(),
                    }
                    for b, s, l in zip(boxes_t, scores_t, labels_t)
                    if l in COCO_MAP
                ]
                mAP_ttt, _ = compute_map(preds_ttt, coco_gt, [img_id])

                lora_delta = max(
                    p.data.abs().max().item()
                    for n, p in dino_model.named_parameters()
                    if "lora_B" in n
                )
                weight_log.append(lora_delta)

        cat_rows.append({
            "category":     cat,
            "corruption":   corruption,
            "img_id":       img_id,
            "mAP_baseline": round(float(mAP_base),   4),
            "mAP_crattt":   round(float(mAP_crattt), 4),
            "mAP_ttt":      round(float(mAP_ttt),    4),
            "TTT_gain":     round(float(mAP_ttt - mAP_crattt), 4),
            "n_verified":   len(v_boxes),
            "ttt_fired":    ttt_fired,
        })

    all_rows_24b.extend(cat_rows)

    df_cat     = pd.DataFrame(cat_rows)
    mean_gain  = df_cat["TTT_gain"].mean()
    pos_imgs   = int((df_cat["TTT_gain"] > 0).sum())
    fired_n    = int(df_cat["ttt_fired"].sum())
    mean_ver   = df_cat["n_verified"].mean()
    mean_wt    = float(np.mean(weight_log)) if weight_log else 0.0

    print(f"[{cat:7s} | {corruption:15s} | sev{severity}]  "
          f"gain: {mean_gain:+.4f}  |  "
          f"+ve: {pos_imgs}/{B24['n_images']}  |  "
          f"Fired: {fired_n}/{B24['n_images']}  |  "
          f"VerifiedAvg: {mean_ver:.1f}  |  "
          f"LoRA Δ: {mean_wt:.5f}")

# ─────────────────────────────────────────────────────────────
# 24b.6  RESULTS SUMMARY (unchanged)
# ─────────────────────────────────────────────────────────────
df_24b = pd.DataFrame(all_rows_24b)

summary_24b = (
    df_24b
    .groupby("corruption")
    .agg(
        Baseline   = ("mAP_baseline", "mean"),
        CRATTT_Int = ("mAP_crattt",   "mean"),
        CRATTT_TTT = ("mAP_ttt",      "mean"),
        TTT_gain   = ("TTT_gain",     "mean"),
        Verified   = ("n_verified",   "mean"),
        Fired      = ("ttt_fired",    "sum"),
    )
    .round(4)
)

overall_gain = float(df_24b["TTT_gain"].mean())
pos_total    = int((df_24b["TTT_gain"] > 0).sum())
total        = len(df_24b)
mean_ver     = df_24b["n_verified"].mean()

print()
print("=" * 65)
print("BLOCK 24b RESULTS — INTERNAL TTRV (FIXED CALIB + EPISODIC RESET)")
print("=" * 65)
display(summary_24b)

print(f"\nOverall TTT gain         : {overall_gain:+.4f}")
print(f"Images with TTT gain > 0 : {pos_total}/{total}")
print(f"Mean verified / image    : {mean_ver:.2f}")
print(f"τ_internal used          : {TAU_INTERNAL_24b:.4f}")
print(f"SNR baseline used        : {SNR_BASELINE_24b:.3f}")

os.makedirs("/kaggle/working/tables",  exist_ok=True)
os.makedirs("/kaggle/working/results", exist_ok=True)

df_24b.to_csv(
    "/kaggle/working/tables/table_block24b_episodic_fixed.csv",
    index=False,
)
with open("/kaggle/working/results/block24b_summary.json", "w") as f:
    json.dump({
        "block":            "24b",
        "method":           "Internal_TTRV_Score_SNR_FixedCalib_EpisodicReset",
        "tau_internal":     round(TAU_INTERNAL_24b, 4),
        "snr_baseline":     round(SNR_BASELINE_24b, 3),
        "overall_gain":     round(overall_gain, 4),
        "positive_images":  pos_total,
        "total_images":     total,
        "mean_verified":    round(float(mean_ver), 2),
    }, f, indent=2)

print(f"\n✅ Saved: table_block24b_episodic_fixed.csv")
print()
print("=" * 65)
print("BLOCK 24b COMPLETE")
print("=" * 65)

# ====================================================================
# BLOCK 24c: Fixed Calibration + Episodic Reset (defines reset_lora_b, apply_corruption_deterministic, finalises B24)
# ====================================================================
# ============================================================
# BLOCK 24c: INTERNAL TTRV — Fixed Calibration + Episodic Reset
#            + DETERMINISTIC CORRUPTION SEEDING
# Dada Victor Damilare | MRES7015 | University of Greater Manchester
# ============================================================
#
# WHY THIS BLOCK EXISTS
# ─────────────────────
# This replaces the earlier Block 24c (which tested ONLINE/
# CONTINUAL domain accumulation across a 50-image sequence —
# a different, secondary research question). That version is
# set aside for now; this slot is repurposed for the block that
# actually produces your primary, reproducible N=20 result.
#
# Three issues found and fixed across this and earlier sessions:
#
#   FIX 1 — Episodic reset:
#   LoRA's B matrices were only reset once per corruption TYPE,
#   not once per IMAGE — so adaptation from image i leaked into
#   image i+1's "Baseline" measurement. Fixed by resetting LoRA
#   + reinitialising the optimiser before every single image.
#
#   FIX 2 — Deterministic corruption seeding:
#   imagecorruptions.corrupt() draws from the global NumPy/Python
#   RNG with no seed control. Most corruption types involve
#   internal random sampling, so the SAME image/corruption/severity
#   produced a DIFFERENT corrupted image every run. Confirmed by
#   comparing Baseline mAP across runs: 'contrast' (deterministic
#   pixel rescale) matched exactly; 'gaussian_noise', 'motion_blur',
#   'snow' (all internally randomised) did not. Fixed by seeding
#   both RNGs from (img_id, corruption, severity) immediately
#   before every ic_corrupt() call.
#
#   FIX 3 — Reset-before-calibration ordering:
#   The LoRA reset previously ran AFTER calibration. If a prior
#   run left LoRA's weights non-zero (because TTT fired on the
#   last image processed), the NEXT run's calibration would be
#   computed against that contaminated state — making "run it
#   twice and compare" an invalid test. Fixed by moving the reset
#   to the very top of the block, before anything else runs.
#
#   FIX 4 — TTT_vs_baseline diagnostic (NEW, this version):
#   Block 24b's headline "TTT_gain" is mAP_ttt - mAP_crattt,
#   measured against the GATE-FILTERED subset, not the untouched
#   model. Since mAP_ttt is computed on the full, unfiltered
#   detection set (same as Baseline), and the LoRA weight delta
#   in 24b was nearly identical across all 4 very different
#   corruptions (~0.0005 every time — the signature of gradient
#   clipping dominating the update, not real signal), there's a
#   real risk "TTT_gain" was mostly just "full detections vs
#   gate-filtered subset", not genuine evidence TTT improved
#   anything. TTT_vs_baseline = mAP_ttt - mAP_baseline isolates
#   the real question: does TTT beat doing nothing at all?
# ============================================================

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import json
import os
import random as _py_random

from imagecorruptions import corrupt as ic_corrupt
from tqdm.notebook import tqdm
from IPython.display import display

print("=" * 65)
print("BLOCK 24c: INTERNAL TTRV — Episodic Reset + Deterministic Corruption Seeding")
print("=" * 65)
print()

# ─────────────────────────────────────────────────────────────
# 24c.0  DETERMINISTIC SEEDING HELPER
#
# Built from plain integer arithmetic, NOT Python's hash() —
# hash() on strings is randomised per-session by default
# (PYTHONHASHSEED), which would silently reintroduce the exact
# non-determinism we're trying to eliminate.
# ─────────────────────────────────────────────────────────────
CORRUPTION_SEED_OFFSET = {
    "gaussian_noise": 1_000,
    "motion_blur":    2_000,
    "snow":           3_000,
    "contrast":       4_000,
}

def seed_for_corruption(img_id: int, corruption: str, severity: int) -> int:
    offset = CORRUPTION_SEED_OFFSET.get(corruption, 9_000)
    return (img_id * 100 + offset + severity) % (2**31)

def apply_corruption_deterministic(raw_img, img_id, corruption, severity):
    seed_val = seed_for_corruption(img_id, corruption, severity)
    np.random.seed(seed_val)
    _py_random.seed(seed_val)
    return ic_corrupt(raw_img, corruption_name=corruption, severity=severity)

print("✅ Deterministic corruption seeding helper defined")
print()

# ─────────────────────────────────────────────────────────────
# 24c.1  VERIFY BLOCK 24 FUNCTIONS EXIST
# ─────────────────────────────────────────────────────────────
required = [
    "b24_augment", "b24_run_dino", "b24_compute_snr",
    "b24_apply_gate", "b24_confidence_loss", "B24",
]
missing = [f for f in required if f not in globals()]
if missing:
    raise RuntimeError(
        f"These functions from Block 24 are missing: {missing}\n"
        "Re-run Block 24 first."
    )
print("✅ All Block 24 helper functions present")
print()

# ─────────────────────────────────────────────────────────────
# 24c.2  RESET LORA — MOVED TO THE TOP (FIX 3)
# Runs BEFORE calibration so every run of this block, including
# back-to-back re-runs without restarting the kernel, starts
# from an identical, known-clean state.
# ─────────────────────────────────────────────────────────────
print("─" * 50)
print("24c.2  Reset LoRA (runs first, before calibration)")
print("─" * 50)

def reset_lora_b():
    for name, param in dino_model.named_parameters():
        if "lora_B" in name:
            param.data.zero_()

reset_lora_b()
n_trainable = sum(p.numel() for p in dino_model.parameters()
                  if p.requires_grad)
print(f"✅ LoRA reset — trainable params: {n_trainable:,}")
print()

# ─────────────────────────────────────────────────────────────
# 24c.3  FIXED TWO-PASS CALIBRATION
# (Calibration runs on CLEAN images, no corruption involved,
# so it was never affected by the seeding bug — but it WAS
# affected by the reset-ordering bug, now fixed above.)
# ─────────────────────────────────────────────────────────────
print("─" * 50)
print("24c.3  Fixed Two-Pass Calibration")
print("─" * 50)

min_cons = B24["consistency_thr"] / B24["n_views"]

raw_snr_vals  = []
raw_det_cache = []

for img_path in image_files[: B24["n_calib"]]:
    raw_img = loaded_images[img_path]
    dets    = b24_compute_snr(raw_img)
    raw_det_cache.append(dets)
    for d in dets:
        if d["iou_consensus"] >= min_cons:
            raw_snr_vals.append(d["s_snr"])

if len(raw_snr_vals) < 5:
    SNR_BASELINE_24c = 3.0
    print("⚠️  Fewer than 5 calibration points — using fallback SNR_BASELINE = 3.0")
else:
    SNR_BASELINE_24c = float(np.percentile(raw_snr_vals, 25))

print(f"  Pass 1 — SNR values collected : {len(raw_snr_vals)}")
print(f"  SNR mean  (clean)             : {np.mean(raw_snr_vals):.2f}")
print(f"  SNR median (clean)            : {np.median(raw_snr_vals):.2f}")
print(f"  SNR p25 → SNR_BASELINE        : {SNR_BASELINE_24c:.3f}")

norm_rjoint_vals = []
for dets in raw_det_cache:
    for d in dets:
        if d["iou_consensus"] >= min_cons:
            snr_norm = min(d["s_snr"] / max(SNR_BASELINE_24c, 1e-6), 2.0)
            rj = (d["iou_consensus"] ** B24["alpha"] *
                  snr_norm           ** B24["beta"])
            norm_rjoint_vals.append(rj)

if len(norm_rjoint_vals) < 5:
    TAU_INTERNAL_24c = 0.30
    print("⚠️  Fewer than 5 normalised Rjoint values — using fallback τ = 0.30")
else:
    TAU_INTERNAL_24c = float(np.percentile(norm_rjoint_vals, 25))

print()
print(f"  Pass 2 — Normalised Rjoint values : {len(norm_rjoint_vals)}")
print(f"  Rjoint mean                       : {np.mean(norm_rjoint_vals):.4f}")
print(f"  Rjoint median                     : {np.median(norm_rjoint_vals):.4f}")
print(f"  τ_internal (p25) → TAU_INTERNAL   : {TAU_INTERNAL_24c:.4f}")
print()

B24["snr_baseline"] = SNR_BASELINE_24c
B24["tau_internal"] = TAU_INTERNAL_24c

# ─────────────────────────────────────────────────────────────
# 24c.4  GATE DIAGNOSTIC (now using deterministic corruption)
# ─────────────────────────────────────────────────────────────
print("─" * 50)
print("24c.4  Gate Diagnostic — Corrupted Sample Image")
print("─" * 50)

_test_img_path = image_files[0]
_test_img_id   = img_id_map[os.path.basename(_test_img_path)]
_test_raw      = loaded_images[_test_img_path]
_test_c_img    = apply_corruption_deterministic(
    _test_raw, _test_img_id, "gaussian_noise", 5
)
_test_dets  = b24_compute_snr(_test_c_img)
_vb, _vl, _vr = b24_apply_gate(_test_dets)

print(f"  DINO proposals (corrupted)   : {len(_test_dets)}")
print(f"  Gate passed (verified)       : {len(_vb)}")
if _test_dets:
    _snr = [d["s_snr"] for d in _test_dets]
    print(f"  SNR range (corrupted)        : [{min(_snr):.1f}, {max(_snr):.1f}]")

if len(_vb) == 0:
    print()
    print("  ⚠️  Still zero verified detections after calibration fix.")
    print("  Applying emergency tau reduction: τ × 0.6")
    B24["tau_internal"] = round(TAU_INTERNAL_24c * 0.6, 4)
    TAU_INTERNAL_24c    = B24["tau_internal"]
    _vb, _vl, _vr       = b24_apply_gate(_test_dets)
    print(f"  New τ_internal: {TAU_INTERNAL_24c:.4f}")
    print(f"  Gate passed after reduction: {len(_vb)}")
else:
    print(f"  ✅ Gate is active — {len(_vb)} verified on sample corrupted image")
print()

# ─────────────────────────────────────────────────────────────
# 24c.5  MAIN EVALUATION LOOP
# Per-image episodic reset + deterministic corruption seeding
# ─────────────────────────────────────────────────────────────
print("─" * 50)
print("24c.5  Main Evaluation (episodic reset + seeded corruption)")
print("─" * 50)
print()

all_rows_24c = []

for (cat, corruption, severity) in B24["corruptions"]:

    cat_rows   = []
    weight_log = []

    for img_path in tqdm(image_files[: B24["n_images"]],
                          desc=f"{corruption} sev{severity}"):

        reset_lora_b()
        opt_img = torch.optim.AdamW(
            [p for p in dino_model.parameters() if p.requires_grad],
            lr=B24["ttt_lr"],
            weight_decay=1e-4,
        )

        img_id  = img_id_map[os.path.basename(img_path)]
        raw_img = loaded_images[img_path]
        c_img   = apply_corruption_deterministic(
            raw_img, img_id, corruption, severity
        )

        # ── A: Baseline ───────────────────────────────────────
        dino_model.eval()
        boxes_b, scores_b, labels_b = b24_run_dino(c_img)
        preds_baseline = [
            {
                "image_id":    img_id,
                "category_id": COCO_MAP[l],
                "bbox": [b[0].item(), b[1].item(),
                         (b[2]-b[0]).item(), (b[3]-b[1]).item()],
                "score": s.item(),
            }
            for b, s, l in zip(boxes_b, scores_b, labels_b)
            if l in COCO_MAP
        ]
        mAP_base, _ = compute_map(preds_baseline, coco_gt, [img_id])

        # ── B: Internal TTRV (no TTT) ───────────────────────────
        dets = b24_compute_snr(c_img)
        v_boxes, v_labels, v_rjoints = b24_apply_gate(dets)
        preds_crattt = [
            {
                "image_id":    img_id,
                "category_id": COCO_MAP[l],
                "bbox": [b[0].item(), b[1].item(),
                         (b[2]-b[0]).item(), (b[3]-b[1]).item()],
                "score": rj,
            }
            for b, l, rj in zip(v_boxes, v_labels, v_rjoints)
            if l in COCO_MAP
        ]
        mAP_crattt, _ = compute_map(preds_crattt, coco_gt, [img_id])

        # ── C: TTT ───────────────────────────────────────────
        mAP_ttt   = mAP_crattt
        ttt_fired = False

        if len(v_boxes) > 0:
            dino_model.train()
            for _ in range(B24["ttt_steps"]):
                opt_img.zero_grad()
                loss = b24_confidence_loss(c_img, v_boxes, device)
                if loss is not None and loss.requires_grad:
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        [p for p in dino_model.parameters()
                         if p.requires_grad],
                        max_norm=B24["max_norm"],
                    )
                    opt_img.step()
                    ttt_fired = True
            dino_model.eval()

            if ttt_fired:
                boxes_t, scores_t, labels_t = b24_run_dino(c_img)
                preds_ttt = [
                    {
                        "image_id":    img_id,
                        "category_id": COCO_MAP[l],
                        "bbox": [b[0].item(), b[1].item(),
                                 (b[2]-b[0]).item(), (b[3]-b[1]).item()],
                        "score": s.item(),
                    }
                    for b, s, l in zip(boxes_t, scores_t, labels_t)
                    if l in COCO_MAP
                ]
                mAP_ttt, _ = compute_map(preds_ttt, coco_gt, [img_id])

                lora_delta = max(
                    p.data.abs().max().item()
                    for n, p in dino_model.named_parameters()
                    if "lora_B" in n
                )
                weight_log.append(lora_delta)

        cat_rows.append({
            "category":        cat,
            "corruption":      corruption,
            "img_id":          img_id,
            "mAP_baseline":    round(float(mAP_base),   4),
            "mAP_crattt":      round(float(mAP_crattt), 4),
            "mAP_ttt":         round(float(mAP_ttt),    4),
            "TTT_gain":        round(float(mAP_ttt - mAP_crattt), 4),
            # FIX 4: the real test — does TTT beat the untouched
            # model, not just the gate-filtered subset?
            "TTT_vs_baseline": round(float(mAP_ttt - mAP_base), 4),
            "n_verified":      len(v_boxes),
            "ttt_fired":       ttt_fired,
        })

    all_rows_24c.extend(cat_rows)

    df_cat     = pd.DataFrame(cat_rows)
    mean_gain  = df_cat["TTT_gain"].mean()
    mean_vbase = df_cat["TTT_vs_baseline"].mean()
    pos_imgs   = int((df_cat["TTT_gain"] > 0).sum())
    fired_n    = int(df_cat["ttt_fired"].sum())
    mean_ver   = df_cat["n_verified"].mean()
    mean_wt    = float(np.mean(weight_log)) if weight_log else 0.0

    print(f"[{cat:7s} | {corruption:15s} | sev{severity}]  "
          f"gain(vs gate): {mean_gain:+.4f}  |  "
          f"gain(vs base): {mean_vbase:+.4f}  |  "
          f"+ve: {pos_imgs}/{B24['n_images']}  |  "
          f"Fired: {fired_n}/{B24['n_images']}  |  "
          f"VerifiedAvg: {mean_ver:.1f}  |  "
          f"LoRA Δ: {mean_wt:.5f}")

# ─────────────────────────────────────────────────────────────
# 24c.6  RESULTS SUMMARY
# ─────────────────────────────────────────────────────────────
df_24c = pd.DataFrame(all_rows_24c)

summary_24c = (
    df_24c
    .groupby("corruption")
    .agg(
        Baseline        = ("mAP_baseline",    "mean"),
        CRATTT_Int      = ("mAP_crattt",       "mean"),
        CRATTT_TTT      = ("mAP_ttt",          "mean"),
        TTT_gain        = ("TTT_gain",         "mean"),
        TTT_vs_Baseline = ("TTT_vs_baseline",  "mean"),
        Verified        = ("n_verified",       "mean"),
        Fired           = ("ttt_fired",        "sum"),
    )
    .round(4)
)

overall_gain    = float(df_24c["TTT_gain"].mean())
overall_vbase   = float(df_24c["TTT_vs_baseline"].mean())
pos_total       = int((df_24c["TTT_gain"] > 0).sum())
pos_vbase_total = int((df_24c["TTT_vs_baseline"] > 0).sum())
total           = len(df_24c)
mean_ver        = df_24c["n_verified"].mean()

print()
print("=" * 65)
print("BLOCK 24c RESULTS — EPISODIC RESET + SEEDED CORRUPTION")
print("=" * 65)
display(summary_24c)

print(f"\nOverall TTT gain (vs gate-filtered) : {overall_gain:+.4f}")
print(f"Images with gain(vs gate) > 0       : {pos_total}/{total}")
print()
print(f"Overall TTT gain (vs UNTOUCHED BASELINE) : {overall_vbase:+.4f}")
print(f"  ↑ This is the real test: does TTT beat doing nothing at all?")
print(f"Images with gain(vs baseline) > 0        : {pos_vbase_total}/{total}")
print()
print(f"Mean verified / image    : {mean_ver:.2f}")
print(f"τ_internal used          : {TAU_INTERNAL_24c:.4f}")
print(f"SNR baseline used        : {SNR_BASELINE_24c:.3f}")

if abs(overall_vbase) < 0.005:
    print()
    print("⚠️  TTT_vs_baseline is near zero — this suggests the headline")
    print("   'TTT_gain' figure above is mostly recovering mAP lost to")
    print("   gate filtering, not evidence that TTT-adapted weights")
    print("   genuinely improve detection quality over the untouched")
    print("   model. Worth reporting TTT_vs_baseline as the primary")
    print("   number, not TTT_gain, if writing this up as a finding.")

os.makedirs("/kaggle/working/tables",  exist_ok=True)
os.makedirs("/kaggle/working/results", exist_ok=True)

df_24c.to_csv(
    "/kaggle/working/tables/table_block24c_seeded.csv",
    index=False,
)
with open("/kaggle/working/results/block24c_summary.json", "w") as f:
    json.dump({
        "block":              "24c",
        "method":             "Internal_TTRV_EpisodicReset_SeededCorruption",
        "tau_internal":       round(TAU_INTERNAL_24c, 4),
        "snr_baseline":       round(SNR_BASELINE_24c, 3),
        "overall_gain_vs_gate":     round(overall_gain, 4),
        "overall_gain_vs_baseline": round(overall_vbase, 4),
        "positive_images_vs_gate":     pos_total,
        "positive_images_vs_baseline": pos_vbase_total,
        "total_images":       total,
        "mean_verified":      round(float(mean_ver), 2),
    }, f, indent=2)

print(f"\n✅ Saved: table_block24c_seeded.csv")
print()
print("=" * 65)
print("BLOCK 24c COMPLETE")
print("=" * 65)

# ====================================================================
# Expand image pool to N=200 (verbatim from notebook)
# ====================================================================
# Expand image pool to N=200
TARGET_N = 200
print(f"Current image pool size: {len(image_files)}")

if len(image_files) < TARGET_N:
    IMAGE_DIR_CURRENT = os.path.dirname(image_files[0])
    all_candidates = sorted(
        f for f in os.listdir(IMAGE_DIR_CURRENT) if f.lower().endswith(".jpg")
    )
    existing_basenames = {os.path.basename(p) for p in image_files}
    added = 0
    for fname in all_candidates:
        if len(image_files) >= TARGET_N:
            break
        if fname in existing_basenames:
            continue
        full_path = os.path.join(IMAGE_DIR_CURRENT, fname)
        try:
            candidate_img_id = int(os.path.splitext(fname)[0])
        except ValueError:
            continue
        if len(coco_gt.getAnnIds(imgIds=[candidate_img_id])) == 0:
            continue
        img_arr = np.array(PILImage.open(full_path).convert("RGB"))
        loaded_images[full_path] = img_arr
        img_id_map[fname] = candidate_img_id
        image_files.append(full_path)
        added += 1
    print(f"✅ Added {added} images — pool now at {len(image_files)}")
else:
    print("✅ Already have enough images")

# ====================================================================
# BLOCK 24e -- MODIFIED: N_EVAL 50 -> 200, new checkpoint dir
# ====================================================================
# ============================================================
# BLOCK 24e: Statistical Validation — N=200, Severities 1/3/5
# (rerun at full original power; N=50 version already completed separately)
# Checkpointed + resumable
# ============================================================
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import json
import os
import gc
from scipy import stats
from tqdm.notebook import tqdm

print("=" * 65)
print("BLOCK 24e: Statistical Validation (N=200, sev 1/3/5, checkpointed)")
print("=" * 65)
print()

required = ["b24_compute_snr", "b24_apply_gate", "b24_confidence_loss",
            "b24_run_dino", "B24", "reset_lora_b", "apply_corruption_deterministic"]
missing = [f for f in required if f not in globals()]
if missing:
    raise RuntimeError(f"Missing: {missing}\nRun the restart sequence above first.")

n_images = len(image_files)
if n_images < 200:
    raise RuntimeError(f"Only {n_images} images — expand the pool first.")

reset_lora_b()
print(f"✅ Dependencies present | N images: {n_images}")
print()

SEVERITIES_TO_TEST = [1, 3, 5]
CORRUPTIONS_E = [
    ("Noise", "gaussian_noise"), ("Blur", "motion_blur"),
    ("Weather", "snow"), ("Digital", "contrast"),
]
TTT_STEPS_E = 5
TTT_LR_E    = 1e-4
N_EVAL      = 200
CLEANUP_EVERY = 20

CHECKPOINT_DIR = "/kaggle/working/results/24e_checkpoints_n200"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

def checkpoint_path(severity, corruption):
    return os.path.join(CHECKPOINT_DIR, f"sev{severity}_{corruption}.csv")

print(f"N images      : {N_EVAL}")
print(f"Total runs    : {N_EVAL * len(CORRUPTIONS_E) * len(SEVERITIES_TO_TEST)}")
print()

all_rows_24e = []

for severity in SEVERITIES_TO_TEST:
    print(f"{'='*55}")
    print(f"SEVERITY {severity}")
    print(f"{'='*55}")

    for (cat, corruption) in CORRUPTIONS_E:
        ckpt_path = checkpoint_path(severity, corruption)

        if os.path.exists(ckpt_path):
            df_ckpt = pd.read_csv(ckpt_path)
            all_rows_24e.extend(df_ckpt.to_dict("records"))
            print(f"  ⏭️  {corruption} sev{severity} — checkpoint found, skipping.")
            continue

        cat_rows = []
        for idx, img_path in enumerate(tqdm(image_files[:N_EVAL], desc=f"  {corruption} sev{severity}", leave=False)):
            reset_lora_b()
            opt_24e = torch.optim.AdamW(
                [p for p in dino_model.parameters() if p.requires_grad],
                lr=TTT_LR_E, weight_decay=1e-4)

            img_id  = img_id_map[os.path.basename(img_path)]
            raw_img = loaded_images[img_path]
            c_img   = apply_corruption_deterministic(raw_img, img_id, corruption, severity)

            dino_model.eval()
            boxes_b, scores_b, labels_b = b24_run_dino(c_img)
            preds_base = [
                {"image_id": img_id, "category_id": COCO_MAP[l],
                 "bbox": [b[0].item(), b[1].item(), (b[2]-b[0]).item(), (b[3]-b[1]).item()],
                 "score": s.item()}
                for b, s, l in zip(boxes_b, scores_b, labels_b) if l in COCO_MAP
            ]
            mAP_base, _ = compute_map(preds_base, coco_gt, [img_id])

            dets = b24_compute_snr(c_img)
            v_boxes, v_labels, v_rjoints = b24_apply_gate(dets)

            mAP_ttt   = mAP_base
            ttt_fired = False

            if len(v_boxes) > 0:
                dino_model.train()
                for _ in range(TTT_STEPS_E):
                    opt_24e.zero_grad()
                    loss = b24_confidence_loss(c_img, v_boxes, device)
                    if loss is not None and loss.requires_grad:
                        loss.backward()
                        nn.utils.clip_grad_norm_(
                            [p for p in dino_model.parameters() if p.requires_grad],
                            max_norm=B24["max_norm"])
                        opt_24e.step()
                        ttt_fired = True
                dino_model.eval()

                if ttt_fired:
                    boxes_t, scores_t, labels_t = b24_run_dino(c_img)
                    preds_ttt = [
                        {"image_id": img_id, "category_id": COCO_MAP[l],
                         "bbox": [b[0].item(), b[1].item(), (b[2]-b[0]).item(), (b[3]-b[1]).item()],
                         "score": s.item()}
                        for b, s, l in zip(boxes_t, scores_t, labels_t) if l in COCO_MAP
                    ]
                    mAP_ttt, _ = compute_map(preds_ttt, coco_gt, [img_id])

            cat_rows.append({
                "severity": severity, "category": cat, "corruption": corruption,
                "img_id": img_id,
                "mAP_baseline": float(mAP_base), "mAP_ttt": float(mAP_ttt),
                "vs_baseline": float(mAP_ttt - mAP_base),
                "beats_baseline": bool(mAP_ttt > mAP_base),
                "n_verified": len(v_boxes), "ttt_fired": ttt_fired,
            })

            del opt_24e
            if (idx + 1) % CLEANUP_EVERY == 0:
                gc.collect()
                torch.cuda.empty_cache()

        df_combo = pd.DataFrame(cat_rows)
        df_combo.to_csv(ckpt_path, index=False)
        all_rows_24e.extend(cat_rows)
        print(f"  [{cat:7s} | {corruption:15s} | sev{severity}]  "
              f"vs_baseline: {df_combo['vs_baseline'].mean():+.4f}  |  "
              f"beats: {int(df_combo['beats_baseline'].sum())}/{N_EVAL}  |  "
              f"fired: {int(df_combo['ttt_fired'].sum())}/{N_EVAL}")

    print()

df_24e = pd.DataFrame(all_rows_24e)
print(f"All combinations complete. Total rows: {len(df_24e)}")
print()

def run_statistical_test(df_subset, label):
    diffs = df_subset["mAP_ttt"].values - df_subset["mAP_baseline"].values
    n = len(diffs)
    mean_diff = diffs.mean()
    std_diff  = diffs.std(ddof=1)
    se        = std_diff / np.sqrt(n) if n > 0 else np.nan
    ci_low, ci_high = mean_diff - 1.96 * se, mean_diff + 1.96 * se
    t_stat, t_p = stats.ttest_rel(df_subset["mAP_ttt"], df_subset["mAP_baseline"])
    if np.any(diffs != 0):
        w_stat, w_p = stats.wilcoxon(df_subset["mAP_ttt"], df_subset["mAP_baseline"])
    else:
        w_stat, w_p = np.nan, np.nan
    cohens_d = mean_diff / std_diff if std_diff > 0 else np.nan
    sig_t = "✅ significant" if t_p < 0.05 else "not significant"
    sig_w = "✅ significant" if (not np.isnan(w_p) and w_p < 0.05) else "not significant"
    print(f"{label}")
    print(f"  N = {n}")
    print(f"  Mean vs_baseline : {mean_diff:+.4f}  (95% CI: [{ci_low:+.4f}, {ci_high:+.4f}])")
    print(f"  Paired t-test    : t={t_stat:.3f}, p={t_p:.4f}  ({sig_t})")
    print(f"  Wilcoxon         : W={w_stat:.1f}, p={w_p:.4f}  ({sig_w})")
    print(f"  Cohen's d        : {cohens_d:.3f}")
    print()
    return {"label": label, "n": n, "mean_diff": round(mean_diff, 4),
            "ci_low": round(ci_low, 4), "ci_high": round(ci_high, 4),
            "t_stat": round(t_stat, 3), "t_p": round(t_p, 4),
            "w_stat": round(w_stat, 1) if not np.isnan(w_stat) else None,
            "w_p": round(w_p, 4) if not np.isnan(w_p) else None,
            "cohens_d": round(cohens_d, 3)}

print("=" * 65)
print("STATISTICAL RESULTS")
print("=" * 65)
print()

stat_results = []
for sev in SEVERITIES_TO_TEST:
    print(f"───── Severity {sev}: per-corruption ─────")
    for _, corr in CORRUPTIONS_E:
        df_sub = df_24e[(df_24e["severity"] == sev) & (df_24e["corruption"] == corr)]
        stat_results.append(run_statistical_test(df_sub, f"sev{sev} | {corr}"))
    print(f"───── Severity {sev}: POOLED ─────")
    df_pooled = df_24e[df_24e["severity"] == sev]
    stat_results.append(run_statistical_test(df_pooled, f"sev{sev} | POOLED"))

print(f"───── ALL SEVERITIES + CORRUPTIONS POOLED (N={len(df_24e)}) ─────")
stat_results.append(run_statistical_test(df_24e, "OVERALL POOLED"))

os.makedirs("/kaggle/working/tables", exist_ok=True)
df_24e.to_csv("/kaggle/working/tables/table_block24e_n200_statistical.csv", index=False)
with open("/kaggle/working/results/block24e_n200_statistical_results.json", "w") as f:
    json.dump(stat_results, f, indent=2)

print("✅ Saved: table_block24e_n200_statistical.csv")
print()
print("=" * 65)
print("BLOCK 24e (N=200) COMPLETE")
print("=" * 65)

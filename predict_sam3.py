#!/usr/bin/env python3
"""Run a fine-tuned SAM3 model (from train_sam3.py) on images.

For every image and every text prompt (the category names you trained on) it finds all matching
objects, then writes:
    <out-dir>/overlays/<image>.png   image with coloured masks, boxes and labels
    <out-dir>/results.json           one entry per detection: image, category, score, box, RLE mask
    <out-dir>/counts.csv             number of detections per image and category

Example:
    python predict_sam3.py \
        --checkpoint runs/fly_parts/checkpoints/checkpoint.pt \
        --images "lab resources/images" \
        --prompts leg,head,abdomen,thorax \
        --out-dir predictions --threshold 0.5

--images can be a single image or a folder. Lower --threshold to find more objects (more false
positives), raise it for fewer. Use --boxes-only if you trained with --segmentation off.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
COLORS = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200),
          (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="fine-tuned checkpoint, e.g. runs/x/checkpoints/checkpoint.pt")
    p.add_argument("--images", required=True, help="an image file or a folder of images")
    p.add_argument("--prompts", default="leg,head,abdomen,thorax", help="comma-separated category names")
    p.add_argument("--out-dir", default="predictions")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--sam3-repo", default=str(SCRIPT_DIR / "sam3"))
    p.add_argument("--boxes-only", action="store_true", help="model was trained without masks")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    repo = Path(a.sam3_repo).resolve()
    if not (repo / "sam3" / "model_builder.py").is_file():
        sys.exit(f"SAM3 repository not found at {repo} (use --sam3-repo)")
    sys.path.insert(0, str(repo))  # makes `import sam3` mean repo/sam3, not the repo folder itself

    import numpy as np
    import torch
    from PIL import Image, ImageDraw
    from pycocotools import mask as mask_util
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    if a.device == "cuda" and not torch.cuda.is_available():
        sys.exit("no GPU found; pass --device cpu (slow)")

    # build the architecture without downloading anything, then load the fine-tuned weights
    model = build_sam3_image_model(
        bpe_path=str(repo / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz"),
        device=a.device, eval_mode=True, checkpoint_path=None, load_from_HF=False,
        enable_segmentation=not a.boxes_only)
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    sd = ckpt.get("model", ckpt)
    sd = {k.removeprefix("module.").removeprefix("detector."): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"loaded {a.checkpoint}: {len(sd)} tensors, {len(missing)} missing, {len(unexpected)} unexpected")
    if len(missing) > 0.1 * len(model.state_dict()):
        print("WARNING: many weights are missing, the checkpoint may not match this model "
              f"(e.g. {missing[:3]})")
    model.eval()

    processor = Sam3Processor(model, device=a.device, confidence_threshold=a.threshold)

    src = Path(a.images)
    files = [src] if src.is_file() else sorted(f for f in src.rglob("*") if f.suffix.lower() in EXTS)
    if not files:
        sys.exit(f"no images found in {src}")
    prompts = [s.strip() for s in a.prompts.split(",") if s.strip()]
    out = Path(a.out_dir)
    (out / "overlays").mkdir(parents=True, exist_ok=True)

    results, counts = [], []
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if a.device == "cuda" else torch.autocast("cpu", enabled=False)
    for f in files:
        img = Image.open(f).convert("RGB")
        overlay = img.copy()
        row = {"image": f.name}
        with torch.inference_mode(), amp:
            state = processor.set_image(img)
            for ci, prompt in enumerate(prompts):
                o = processor.set_text_prompt(prompt=prompt, state=state)
                boxes = o["boxes"].float().cpu().numpy()
                scores = o["scores"].float().cpu().numpy()
                masks = o["masks"].cpu().numpy() if "masks" in o and not a.boxes_only else None
                row[prompt] = len(scores)
                color = COLORS[ci % len(COLORS)]
                for i in range(len(scores)):
                    item = {"image": f.name, "category": prompt, "score": float(scores[i]),
                            "box_xyxy": [float(v) for v in boxes[i]]}
                    if masks is not None:
                        m = masks[i].reshape(masks.shape[-2], masks.shape[-1]).astype(np.uint8)
                        rle = mask_util.encode(np.asfortranarray(m))
                        item["segmentation"] = {"size": rle["size"], "counts": rle["counts"].decode("ascii")}
                        tint = Image.new("RGB", img.size, color)
                        overlay = Image.composite(Image.blend(overlay, tint, 0.45), overlay,
                                                  Image.fromarray(m * 255))
                    results.append(item)
        draw = ImageDraw.Draw(overlay)
        for item in (r for r in results if r["image"] == f.name):
            color = COLORS[prompts.index(item["category"]) % len(COLORS)]
            x1, y1, x2, y2 = item["box_xyxy"]
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
            draw.text((x1 + 2, y1 + 2), f"{item['category']} {item['score']:.2f}", fill=color)
        overlay.save(out / "overlays" / f"{f.stem}.png")
        counts.append(row)
        print(f"{f.name}: " + ", ".join(f"{p_}={row[p_]}" for p_ in prompts))

    (out / "results.json").write_text(json.dumps(results))
    with open(out / "counts.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["image"] + prompts)
        w.writeheader()
        w.writerows(counts)
    print(f"\nwrote {len(results)} detections to {out}/ (overlays/, results.json, counts.csv)")


if __name__ == "__main__":
    main()
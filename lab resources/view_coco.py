"""
Simple COCO viewer (masks, boxes, labels) with keyboard navigation.

Expected layout:
    annotations/instances_default.json   (or instances_train.json / instances_val.json)
    images/<file_name>

Usage:
    python view_coco.py                      # uses 'default' split
    python view_coco.py --split train
    python view_coco.py --split val --start 10
    python view_coco.py --root /path/to/dataset
    python view_coco.py --save out_dir       # write overlays to disk instead of showing

Keys:  right/d = next   left/a = previous   m = toggle masks
       b = toggle boxes   l = toggle labels   q/esc = quit
"""
import argparse
import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw


# ----------------------------------------------------------------------------
# Mask decoding
# ----------------------------------------------------------------------------
def decode_uncompressed_rle(counts, h, w):
    """COCO RLE: alternating run lengths (0s first), column-major order."""
    flat = np.zeros(h * w, dtype=np.uint8)
    pos = 0
    for i, c in enumerate(counts):
        if i % 2 == 1:
            flat[pos:pos + c] = 1
        pos += c
    return flat.reshape((h, w), order="F")


def segmentation_to_mask(seg, h, w):
    """Handles uncompressed RLE, compressed RLE (needs pycocotools), polygons."""
    if isinstance(seg, dict):  # RLE
        size_h, size_w = seg.get("size", [h, w])
        counts = seg["counts"]
        if isinstance(counts, list):
            return decode_uncompressed_rle(counts, size_h, size_w)
        try:
            from pycocotools import mask as mask_utils
        except ImportError:
            raise ImportError("Compressed RLE found; run: pip install pycocotools")
        rle = dict(seg)
        if isinstance(counts, str):
            rle["counts"] = counts.encode("ascii")
        return mask_utils.decode(rle)
    if isinstance(seg, list):  # polygons
        img = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(img)
        for poly in seg:
            if len(poly) >= 6:
                draw.polygon(list(map(float, poly)), outline=1, fill=1)
        return np.array(img, dtype=np.uint8)
    return np.zeros((h, w), dtype=np.uint8)


# ----------------------------------------------------------------------------
# Viewer
# ----------------------------------------------------------------------------
class CocoViewer:
    def __init__(self, ann_path, img_dir, split, only_annotated=False):
        with open(ann_path, "r") as f:
            coco = json.load(f)
        self.img_dir = img_dir
        self.split = split
        self.cats = {c["id"]: c["name"] for c in coco["categories"]}
        self.anns = defaultdict(list)
        for a in coco["annotations"]:
            self.anns[a["image_id"]].append(a)
        self.images = coco["images"]
        if only_annotated:
            self.images = [im for im in self.images if im["id"] in self.anns]

        cmap = plt.get_cmap("tab10")
        self.colors = {cid: np.array(cmap(i % 10)[:3]) for i, cid in enumerate(sorted(self.cats))}
        self.show_masks = self.show_boxes = self.show_labels = True
        self.idx = 0
        print(f"Loaded {len(self.images)} images, "
              f"{sum(len(v) for v in self.anns.values())} annotations, "
              f"categories: {list(self.cats.values())}")

    def find_image(self, file_name):
        for p in (os.path.join(self.img_dir, file_name),
                  os.path.join(self.img_dir, self.split, file_name),
                  os.path.join(self.img_dir, os.path.basename(file_name))):
            if os.path.exists(p):
                return p
        raise FileNotFoundError(f"Image not found in {self.img_dir}: {file_name}")

    def render(self, idx, ax):
        info = self.images[idx]
        img = np.array(Image.open(self.find_image(info["file_name"])).convert("RGB")) / 255.0
        h, w = img.shape[:2]
        overlay = img.copy()
        anns = self.anns.get(info["id"], [])

        if self.show_masks:
            for a in anns:
                m = segmentation_to_mask(a["segmentation"], h, w).astype(bool)
                if m.shape != (h, w):
                    continue
                col = self.colors.get(a["category_id"], np.array([1, 0, 0]))
                overlay[m] = 0.5 * overlay[m] + 0.5 * col

        ax.clear()
        ax.imshow(overlay)
        for a in anns:
            col = self.colors.get(a["category_id"], np.array([1, 0, 0]))
            name = self.cats.get(a["category_id"], str(a["category_id"]))
            x, y, bw, bh = a["bbox"]
            if self.show_boxes:
                ax.add_patch(plt.Rectangle((x, y), bw, bh, fill=False, edgecolor=col, linewidth=1.5))
            if self.show_labels:
                ax.text(x, max(y - 2, 8), name, color="white", fontsize=8,
                        bbox=dict(facecolor=col, alpha=0.8, pad=1, edgecolor="none"))
        ax.set_title(f"[{idx + 1}/{len(self.images)}] id={info['id']}  {len(anns)} annotations\n"
                     f"{info['file_name']}", fontsize=8)
        ax.axis("off")

    def on_key(self, event):
        k = event.key
        if k in ("right", "d"):
            self.idx = (self.idx + 1) % len(self.images)
        elif k in ("left", "a"):
            self.idx = (self.idx - 1) % len(self.images)
        elif k == "m":
            self.show_masks = not self.show_masks
        elif k == "b":
            self.show_boxes = not self.show_boxes
        elif k == "l":
            self.show_labels = not self.show_labels
        elif k in ("q", "escape"):
            plt.close(self.fig)
            return
        else:
            return
        self.render(self.idx, self.ax)
        self.fig.canvas.draw_idle()

    def show(self, start=0):
        self.idx = start % len(self.images)
        self.fig, self.ax = plt.subplots(figsize=(10, 8))
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.render(self.idx, self.ax)
        plt.show()

    def save_all(self, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        fig, ax = plt.subplots(figsize=(10, 8))
        for i, info in enumerate(self.images):
            self.render(i, ax)
            out = os.path.join(out_dir, os.path.splitext(os.path.basename(info["file_name"]))[0] + ".png")
            fig.savefig(out, dpi=100, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {len(self.images)} images to {out_dir}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".", help="folder containing 'annotations' and 'images'")
    p.add_argument("--split", default="default", help="default | train | val")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--only-annotated", action="store_true")
    p.add_argument("--save", metavar="DIR", help="save overlays to DIR instead of opening a window")
    args = p.parse_args()

    ann_path = os.path.join(args.root, "annotations", f"instances_{args.split}.json")
    img_dir = os.path.join(args.root, "images")
    viewer = CocoViewer(ann_path, img_dir, args.split, args.only_annotated)
    if args.save:
        viewer.save_all(args.save)
    else:
        viewer.show(args.start)


if __name__ == "__main__":
    main()
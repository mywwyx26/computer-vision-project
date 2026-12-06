#!/usr/bin/env python3
"""Fine-tune SAM3 on a COCO-format image dataset (one train JSON + one validation JSON).

SAM3's trainer is driven by a Hydra YAML config, so this script:
  1. checks and cleans your COCO files (cleaned copies are written; originals are untouched)
  2. writes a SAM3 training config for your data
  3. launches SAM3's own trainer (python -m sam3.train.train)

Category names in the JSON (leg, head, abdomen, thorax) are the text prompts the model learns.

Folder layout this script expects (run it from the main folder):
    train_sam3.py
    sam3/                      <- the full cloned SAM3 repository
    lab resources/annotations/ <- the COCO JSON files
    lab resources/images/      <- the images

Setup (once, on a machine with an NVIDIA GPU; see README.md for the Google Cloud VM):
    cd sam3 && pip install -e ".[train]" && cd ..
    pip install pycocotools pyyaml pillow
    hf auth login        # SAM3 checkpoint needs Hugging Face access, or pass --checkpoint

Example:
    python train_sam3.py \
        --train-json "lab resources/annotations/train.json" \
        --val-json   "lab resources/annotations/val.json" \
        --images     "lab resources/images" \
        --out-dir runs/fly_parts --epochs 20

Re-running with the same --out-dir resumes from the latest checkpoint automatically.

What changed versus the first version of this script:
  * iscrowd is forced to 0. Your annotations all have iscrowd=1; SAM3's trainer throws away every
    crowd annotation (FilterCrowds), so nothing would have been trained on, and COCO evaluation
    would have treated all validation objects as "ignore" regions.
  * masks are converted to standard compressed RLE, and "area" is recomputed from the mask.
  * mask size is checked against the real image size.
  * the SAM3 repo is found by folder (--sam3-repo, default ./sam3) instead of `import sam3`.
    A folder called "sam3" next to this script would otherwise be mistaken for the Python package.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent


# ----------------------------------------------------------------------------
# 1. check and clean the COCO files
# ----------------------------------------------------------------------------
def has_mask(seg):
    """True if a COCO 'segmentation' entry holds a real polygon or RLE mask."""
    if isinstance(seg, dict):
        return bool(seg.get("counts"))
    if isinstance(seg, list):
        return any(isinstance(p, list) and len(p) >= 6 for p in seg)
    return False


def to_compressed_rle(seg, h, w):
    """Polygon / uncompressed RLE / compressed RLE -> compressed RLE dict (JSON-safe)."""
    from pycocotools import mask as mask_util
    if isinstance(seg, list):
        polys = [p for p in seg if isinstance(p, list) and len(p) >= 6]
        rle = mask_util.merge(mask_util.frPyObjects(polys, h, w))
    elif isinstance(seg["counts"], list):
        rle = mask_util.frPyObjects(seg, h, w)
    else:
        rle = dict(seg)
    if isinstance(rle["counts"], bytes):
        rle["counts"] = rle["counts"].decode("ascii")
    return rle


def clean_coco(json_path, img_dir, keep_empty, name):
    """Return (cleaned coco dict, True if every annotation has a mask)."""
    from PIL import Image
    from pycocotools import mask as mask_util

    with open(json_path) as f:
        coco = json.load(f)
    cats = {c["id"]: c["name"] for c in coco["categories"]}

    images, missing, resized = {}, [], 0
    for im in coco["images"]:
        p = img_dir / im["file_name"]
        if not p.is_file():
            missing.append(im["file_name"])
            continue
        with Image.open(p) as pil:
            w, h = pil.size
        if (im.get("width"), im.get("height")) != (w, h):
            resized += 1
            im = dict(im, width=w, height=h)  # trust the real file, not the JSON
        images[im["id"]] = im
    if not images:
        sys.exit(f"[{name}] none of the {len(missing)} images were found in {img_dir}")

    anns, dropped, bad_size, crowd_fixed = [], 0, 0, 0
    for a in coco.get("annotations", []):
        x, y, w, h = a.get("bbox") or [0, 0, 0, 0]
        if a["image_id"] not in images or a["category_id"] not in cats or w <= 0 or h <= 0:
            dropped += 1
            continue
        a = dict(a)
        im = images[a["image_id"]]
        if a.get("iscrowd", 0):
            crowd_fixed += 1
        a["iscrowd"] = 0  # SAM3 discards crowd annotations; these are single instances
        seg = a.get("segmentation")
        if has_mask(seg):
            if isinstance(seg, dict) and tuple(seg.get("size", ())) != (im["height"], im["width"]):
                bad_size += 1  # mask drawn at another resolution than the image: cannot be used safely
                continue
            rle = to_compressed_rle(seg, im["height"], im["width"])
            a["segmentation"] = rle
            a["area"] = float(mask_util.area(rle))
        else:
            a["segmentation"] = []
            a["area"] = float(w * h)
        anns.append(a)

    used = {a["image_id"] for a in anns}
    n_empty = len(images) - len(used)
    if not keep_empty:
        images = {i: im for i, im in images.items() if i in used}

    per_cat = {c: 0 for c in cats.values()}
    for a in anns:
        per_cat[cats[a["category_id"]]] += 1
    n_masks = sum(has_mask(a.get("segmentation")) for a in anns)

    print(f"[{name}] {len(images)} images, {len(anns)} annotations, {n_masks} with masks")
    print(f"[{name}] annotations per category: {per_cat}")
    if crowd_fixed:
        print(f"[{name}] note: {crowd_fixed} annotations had iscrowd=1, set to 0 (required for training)")
    if resized:
        print(f"[{name}] note: width/height in the JSON differed from the real file for {resized} images; used the real size")
    if missing:
        print(f"[{name}] WARNING: {len(missing)} images not found on disk (skipped), e.g. {missing[:3]}")
    if dropped:
        print(f"[{name}] WARNING: {dropped} invalid annotations dropped (missing image/category or empty box)")
    if bad_size:
        print(f"[{name}] WARNING: {bad_size} annotations dropped because their mask size differs from the image size")
    if n_empty:
        print(f"[{name}] {n_empty} images have no annotations: "
              f"{'kept' if keep_empty else 'dropped (use --keep-empty-images to keep them)'}")
    for c, n in per_cat.items():
        if n == 0:
            print(f"[{name}] WARNING: category '{c}' has no annotations")
    if not anns:
        sys.exit(f"[{name}] no usable annotations left after cleaning")

    out = dict(coco)
    out["images"] = list(images.values())
    out["annotations"] = anns
    return out, n_masks == len(anns)


# ----------------------------------------------------------------------------
# 2. build the SAM3 training config
# ----------------------------------------------------------------------------
T = "sam3.train.transforms"


def filt(query_filter, **kw):
    return {"_target_": f"{T}.filter_query_transforms.FlexibleFilterFindGetQueries",
            "query_filter": {"_target_": f"{T}.filter_query_transforms.{query_filter}", **kw}}


def build_config(a, train_json, val_json, train_imgs, val_imgs, seg, bpe_path):
    out = str(Path(a.out_dir).resolve())
    meter_name, iou = ("segmentation", "segm") if a.eval_iou_type == "segm" else ("detection", "bbox")

    train_transforms = [
        {"_target_": f"{T}.basic_for_api.ComposeAPI", "transforms": [
            filt("FilterCrowds"),
            {"_target_": f"{T}.point_sampling.RandomizeInputBbox", "box_noise_std": 0.1, "box_noise_max": 20},
            {"_target_": f"{T}.segmentation.DecodeRle"},
            {"_target_": f"{T}.basic_for_api.RandomResizeAPI",
             "sizes": {"_target_": f"{T}.basic.get_random_resize_scales",
                       "size": "${scratch.resolution}", "min_size": 480, "rounded": False},
             "max_size": {"_target_": f"{T}.basic.get_random_resize_max_size", "size": "${scratch.resolution}"},
             "square": True, "consistent_transform": "${scratch.consistent_transform}"},
            {"_target_": f"{T}.basic_for_api.PadToSizeAPI", "size": "${scratch.resolution}",
             "consistent_transform": "${scratch.consistent_transform}"},
            {"_target_": f"{T}.basic_for_api.ToTensorAPI"},
            filt("FilterEmptyTargets"),
            {"_target_": f"{T}.basic_for_api.NormalizeAPI",
             "mean": "${scratch.train_norm_mean}", "std": "${scratch.train_norm_std}"},
            filt("FilterEmptyTargets"),
        ]},
        filt("FilterFindQueriesWithTooManyOut", max_num_objects="${scratch.max_ann_per_img}"),
    ]

    val_steps = [{"_target_": f"{T}.segmentation.DecodeRle"}] if seg else []
    val_steps += [
        {"_target_": f"{T}.basic_for_api.RandomResizeAPI", "sizes": "${scratch.resolution}",
         "max_size": {"_target_": f"{T}.basic.get_random_resize_max_size", "size": "${scratch.resolution}"},
         "square": True, "consistent_transform": False},
        {"_target_": f"{T}.basic_for_api.ToTensorAPI"},
        {"_target_": f"{T}.basic_for_api.NormalizeAPI",
         "mean": "${scratch.train_norm_mean}", "std": "${scratch.train_norm_std}"},
    ]
    val_transforms = [{"_target_": f"{T}.basic_for_api.ComposeAPI", "transforms": val_steps}]

    loss_fns = [
        {"_target_": "sam3.train.loss.loss_fns.Boxes", "weight_dict": {"loss_bbox": 5.0, "loss_giou": 2.0}},
        {"_target_": "sam3.train.loss.loss_fns.IABCEMdetr", "weak_loss": False,
         "weight_dict": {"loss_ce": 20.0, "presence_loss": 20.0}, "pos_weight": 10.0, "alpha": 0.25,
         "gamma": 2, "use_presence": True, "pos_focal": False, "pad_n_queries": 200, "pad_scale_pos": 1.0},
    ]
    semantic = None
    if seg:
        loss_fns.append({"_target_": "sam3.train.loss.loss_fns.Masks", "focal_alpha": 0.25, "focal_gamma": 2.0,
                         "weight_dict": {"loss_mask": 200.0, "loss_dice": 10.0}, "compute_aux": False})
        semantic = {"_target_": "sam3.train.loss.loss_fns.SemanticSegCriterion", "presence_head": True,
                    "presence_loss": False, "focal": True, "focal_alpha": 0.6, "focal_gamma": 2.0,
                    "downsample": False,
                    "weight_dict": {"loss_semantic_seg": 20.0, "loss_semantic_presence": 1.0,
                                    "loss_semantic_dice": 30.0}}
    loss = {"_target_": "sam3.train.loss.sam3_loss.Sam3LossWrapper", "matcher": "${scratch.matcher}",
            "o2m_weight": 2.0,
            "o2m_matcher": {"_target_": "sam3.train.matcher.BinaryOneToManyMatcher",
                            "alpha": 0.3, "threshold": 0.4, "topk": 4},
            "use_o2m_matcher_on_o2m_aux": False, "loss_fns_find": loss_fns,
            "loss_fn_semantic_seg": semantic, "scale_by_find_batch_size": "${scratch.scale_by_find_batch_size}"}

    collate = lambda key: {"_target_": "sam3.train.data.collator.collate_fn_api", "_partial_": True,
                           "repeats": "${scratch.hybrid_repeats}", "dict_key": key,
                           "with_seg_masks": "${scratch.enable_segmentation}"}

    def sched(base_lr):
        return {"_target_": "sam3.train.optim.schedulers.InverseSquareRootParamScheduler", "base_lr": base_lr,
                "timescale": "${scratch.scheduler_timescale}", "warmup_steps": "${scratch.scheduler_warmup}",
                "cooldown_steps": "${scratch.scheduler_cooldown}"}

    model = {"_target_": "sam3.model_builder.build_sam3_image_model", "bpe_path": "${paths.bpe_path}",
             "device": "cpu", "eval_mode": False, "enable_segmentation": "${scratch.enable_segmentation}"}
    if a.checkpoint:
        model.update(checkpoint_path=str(Path(a.checkpoint).resolve()), load_from_HF=False)

    return {
        "defaults": ["_self_"],
        "paths": {"experiment_log_dir": out, "bpe_path": str(bpe_path)},
        "fly_train": {"num_images": a.num_train_images, "train_transforms": train_transforms,
                      "val_transforms": val_transforms, "loss": loss},
        "scratch": {
            "enable_segmentation": seg, "d_model": 256,
            "pos_embed": {"_target_": "sam3.model.position_encoding.PositionEmbeddingSine",
                          "num_pos_feats": "${scratch.d_model}", "normalize": True, "scale": None,
                          "temperature": 10000},
            "use_presence_eval": True,
            "original_box_postprocessor": {"_target_": "sam3.eval.postprocessors.PostProcessImage",
                                           "max_dets_per_img": -1, "use_original_ids": True,
                                           "use_original_sizes_box": True,
                                           "use_presence": "${scratch.use_presence_eval}"},
            "matcher": {"_target_": "sam3.train.matcher.BinaryHungarianMatcherV2", "focal": True,
                        "cost_class": 2.0, "cost_bbox": 5.0, "cost_giou": 2.0, "alpha": 0.25, "gamma": 2,
                        "stable": False},
            "scale_by_find_batch_size": True,
            "resolution": a.resolution, "consistent_transform": False, "max_ann_per_img": 200,
            "train_norm_mean": [0.5, 0.5, 0.5], "train_norm_std": [0.5, 0.5, 0.5],
            "val_norm_mean": [0.5, 0.5, 0.5], "val_norm_std": [0.5, 0.5, 0.5],
            "num_train_workers": a.workers, "num_val_workers": 0, "max_data_epochs": a.epochs,
            "target_epoch_size": 1500, "hybrid_repeats": 1, "context_length": 2, "gather_pred_via_filesys": False,
            "lr_scale": a.lr_scale,
            "lr_transformer": "${times:8e-4,${scratch.lr_scale}}",
            "lr_vision_backbone": "${times:2.5e-4,${scratch.lr_scale}}",
            "lr_language_backbone": "${times:5e-5,${scratch.lr_scale}}",
            "lrd_vision_backbone": 0.9, "wd": 0.1,
            "scheduler_timescale": 20, "scheduler_warmup": 20, "scheduler_cooldown": 20,
            "val_batch_size": 1, "collate_fn_val": collate("roboflow100"),
            "gradient_accumulation_steps": a.grad_accum, "train_batch_size": a.batch_size,
            "collate_fn": collate("all"),
        },
        "trainer": {
            "_target_": "sam3.train.trainer.Trainer", "skip_saving_ckpts": False,
            "empty_gpu_mem_cache_after_eval": True, "skip_first_val": False, "max_epochs": a.epochs,
            "accelerator": "cuda", "seed_value": 123, "val_epoch_freq": a.val_freq, "mode": "train",
            "gradient_accumulation_steps": "${scratch.gradient_accumulation_steps}",
            "distributed": {"backend": "nccl", "find_unused_parameters": True, "gradient_as_bucket_view": True},
            "loss": {"all": "${fly_train.loss}", "default": {"_target_": "sam3.train.loss.sam3_loss.DummyLoss"}},
            "data": {
                "train": {
                    "_target_": "sam3.train.data.torch_dataset.TorchDataset",
                    "dataset": {"_target_": "sam3.train.data.sam3_image_dataset.Sam3ImageDataset",
                                "limit_ids": "${fly_train.num_images}", "transforms": "${fly_train.train_transforms}",
                                "load_segmentation": "${scratch.enable_segmentation}",
                                "max_ann_per_img": 500000, "multiplier": 1, "max_train_queries": 50000,
                                "max_val_queries": 50000, "training": True, "use_caching": False,
                                "img_folder": str(train_imgs) + "/", "ann_file": str(train_json)},
                    "shuffle": True, "batch_size": "${scratch.train_batch_size}",
                    "num_workers": "${scratch.num_train_workers}", "pin_memory": True, "drop_last": True,
                    "collate_fn": "${scratch.collate_fn}"},
                "val": {
                    "_target_": "sam3.train.data.torch_dataset.TorchDataset",
                    "dataset": {"_target_": "sam3.train.data.sam3_image_dataset.Sam3ImageDataset",
                                "load_segmentation": "${scratch.enable_segmentation}",
                                "coco_json_loader": {"_target_": "sam3.train.data.coco_json_loaders.COCO_FROM_JSON",
                                                     "include_negatives": True, "category_chunk_size": 2,
                                                     "_partial_": True},
                                "img_folder": str(val_imgs) + "/", "ann_file": str(val_json),
                                "transforms": "${fly_train.val_transforms}", "max_ann_per_img": 100000,
                                "multiplier": 1, "training": False},
                    "shuffle": False, "batch_size": "${scratch.val_batch_size}",
                    "num_workers": "${scratch.num_val_workers}", "pin_memory": True, "drop_last": False,
                    "collate_fn": "${scratch.collate_fn_val}"},
            },
            "model": model,
            "meters": {"val": {"roboflow100": {meter_name: {
                "_target_": "sam3.eval.coco_writer.PredictionDumper", "iou_type": iou,
                "dump_dir": "${launcher.experiment_log_dir}/dumps", "merge_predictions": True,
                "postprocessor": "${scratch.original_box_postprocessor}",
                "gather_pred_via_filesys": "${scratch.gather_pred_via_filesys}", "maxdets": 800,
                "pred_file_evaluators": [{
                    "_target_": "sam3.eval.coco_eval_offline.CocoEvaluatorOfflineWithPredFileEvaluators",
                    "gt_path": str(val_json), "tide": False, "iou_type": iou}]}}}},
            "optim": {
                "amp": {"enabled": True, "amp_dtype": a.amp_dtype},
                "optimizer": {"_target_": "torch.optim.AdamW"},
                "gradient_clip": {"_target_": "sam3.train.optim.optimizer.GradientClipper",
                                  "max_norm": 0.1, "norm_type": 2},
                "param_group_modifiers": [{
                    "_target_": "sam3.train.optim.optimizer.layer_decay_param_modifier", "_partial_": True,
                    "layer_decay_value": "${scratch.lrd_vision_backbone}",
                    "apply_to": "backbone.vision_backbone.trunk",
                    "overrides": [{"pattern": "*pos_embed*", "value": 1.0}]}],
                "options": {
                    "lr": [{"scheduler": sched("${scratch.lr_transformer}")},
                           {"scheduler": sched("${scratch.lr_vision_backbone}"),
                            "param_names": ["backbone.vision_backbone.*"]},
                           {"scheduler": sched("${scratch.lr_language_backbone}"),
                            "param_names": ["backbone.language_backbone.*"]}],
                    "weight_decay": [
                        {"scheduler": {"_target_": "fvcore.common.param_scheduler.ConstantParamScheduler",
                                       "value": "${scratch.wd}"}},
                        {"scheduler": {"_target_": "fvcore.common.param_scheduler.ConstantParamScheduler",
                                       "value": 0.0},
                         "param_names": ["*bias*"], "module_cls_names": ["torch.nn.LayerNorm"]}]}},
            "checkpoint": {"save_dir": "${launcher.experiment_log_dir}/checkpoints", "save_freq": a.save_freq},
            "logging": {"tensorboard_writer": {"_target_": "sam3.train.utils.logger.make_tensorboard_logger",
                                               "log_dir": "${launcher.experiment_log_dir}/tensorboard",
                                               "flush_secs": 120, "should_log": True},
                        "wandb_writer": None, "log_dir": "${launcher.experiment_log_dir}/logs/", "log_freq": 10},
        },
        "launcher": {"num_nodes": 1, "gpus_per_node": a.num_gpus,
                     "experiment_log_dir": "${paths.experiment_log_dir}", "multiprocessing_context": "forkserver"},
        "submitit": {"account": None, "partition": None, "qos": None, "timeout_hour": 72, "use_cluster": False,
                     "cpus_per_task": 10, "port_range": [10000, 65000], "constraint": None,
                     "job_array": {"num_tasks": 1, "task_index": 0}},
    }


# ----------------------------------------------------------------------------
# 3. main
# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-json", required=True)
    p.add_argument("--val-json", required=True)
    p.add_argument("--images", help="folder with the images (used for train and val unless overridden)")
    p.add_argument("--train-images", help="train image folder (default: --images, else the JSON's folder)")
    p.add_argument("--val-images", help="val image folder (default: --images, else the JSON's folder)")
    p.add_argument("--sam3-repo", default=str(SCRIPT_DIR / "sam3"),
                   help="the cloned SAM3 repository (default: ./sam3 next to this script)")
    p.add_argument("--out-dir", default="runs/sam3_finetune", help="logs, checkpoints, cleaned JSONs")
    p.add_argument("--name", default="my_dataset", help="name of the generated config file")
    p.add_argument("--checkpoint", help="local SAM3 .pt file (default: download from Hugging Face)")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=4, help="effective batch = batch-size x grad-accum x gpus")
    p.add_argument("--lr-scale", type=float, default=0.1, help="multiplies SAM3's default learning rates")
    p.add_argument("--num-gpus", type=int, default=1)
    p.add_argument("--workers", type=int, default=4, help="data loading workers")
    p.add_argument("--resolution", type=int, default=1008, help="keep 1008 unless you know the model supports another")
    p.add_argument("--val-freq", type=int, default=1, help="validate every N epochs")
    p.add_argument("--save-freq", type=int, default=5, help="keep a checkpoint every N epochs (latest is always kept)")
    p.add_argument("--amp-dtype", default="bfloat16", choices=["bfloat16", "float16"],
                   help="use float16 on GPUs without bfloat16 support (e.g. T4)")
    p.add_argument("--segmentation", default="auto", choices=["auto", "on", "off"],
                   help="train mask outputs (auto: on only if every annotation has a mask)")
    p.add_argument("--eval-iou-type", default="bbox", choices=["bbox", "segm"],
                   help="validation metric (segm needs --segmentation on/auto with masks)")
    p.add_argument("--num-train-images", type=int, default=None, help="use only the first N training images (quick test)")
    p.add_argument("--keep-empty-images", action="store_true", help="keep images that have no annotations")
    p.add_argument("--dry-run", action="store_true", help="check data and write the config, but do not train")
    a = p.parse_args()

    out = Path(a.out_dir).resolve()
    (out / "data").mkdir(parents=True, exist_ok=True)

    def folder(specific, jpath):
        return Path(specific or a.images or Path(jpath).resolve().parent).resolve()

    train_imgs, val_imgs = folder(a.train_images, a.train_json), folder(a.val_images, a.val_json)

    # 1. data
    train, train_masks = clean_coco(a.train_json, train_imgs, a.keep_empty_images, "train")
    val, val_masks = clean_coco(a.val_json, val_imgs, a.keep_empty_images, "val")
    names = lambda d: sorted(c["name"] for c in d["categories"])
    if names(train) != names(val):
        sys.exit(f"train and val categories differ: {names(train)} vs {names(val)}")
    seg = {"on": True, "off": False, "auto": train_masks and val_masks}[a.segmentation]
    if seg and not (train_masks and val_masks):
        sys.exit("--segmentation on, but some annotations have no mask. Use --segmentation off (boxes only).")
    if a.eval_iou_type == "segm" and not seg:
        sys.exit("--eval-iou-type segm needs segmentation. Use --eval-iou-type bbox.")
    print(f"segmentation (mask) training: {'ON' if seg else 'OFF (boxes only)'}")
    train_json, val_json = out / "data" / "train.json", out / "data" / "val.json"
    train_json.write_text(json.dumps(train))
    val_json.write_text(json.dumps(val))

    # 2. config
    repo = Path(a.sam3_repo).resolve()
    pkg = repo / "sam3"  # the python package inside the repo (repo/sam3/__init__.py)
    if not (pkg / "train" / "train.py").is_file():
        if not a.dry_run:
            sys.exit(f"SAM3 repository not found at {repo}. Clone it next to this script:\n"
                     "  git clone https://github.com/facebookresearch/sam3.git\n"
                     "  cd sam3 && pip install -e '.[train]'\n"
                     "or pass --sam3-repo /path/to/sam3")
        print(f"WARNING: SAM3 repository not found at {repo} (fine for a dry run)")
    bpe = pkg / "assets" / "bpe_simple_vocab_16e6.txt.gz"
    cfg = build_config(a, train_json, val_json, train_imgs, val_imgs, seg, bpe)
    text = "# @package _global_\n" + yaml.safe_dump(cfg, sort_keys=False, default_flow_style=False)
    (out / "config.yaml").write_text(text)
    print(f"config written to {out / 'config.yaml'}")
    if a.dry_run:
        print("dry run: stopping before training")
        return

    # 3. launch. SAM3 looks configs up inside its own train/configs folder, so a copy goes there.
    cfg_dir = pkg / "train" / "configs" / "custom"
    try:
        cfg_dir.mkdir(parents=True, exist_ok=True)
        (cfg_dir / f"{a.name}.yaml").write_text(text)
    except OSError as e:
        sys.exit(f"cannot write the config into {cfg_dir} ({e}).")

    import torch
    if not torch.cuda.is_available():
        sys.exit("no GPU found. SAM3 training needs a CUDA GPU (e.g. a Google Cloud GPU VM, see README.md).")
    if not a.checkpoint:
        try:
            from huggingface_hub import get_token
            if not get_token():
                print("WARNING: no Hugging Face login found. If the download fails, run `hf auth login` "
                      "(and make sure you have access to the SAM3 checkpoint) or pass --checkpoint.")
        except ImportError:
            pass

    # run from inside the repo with the repo on PYTHONPATH, so `import sam3` always means repo/sam3
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [sys.executable, "-m", "sam3.train.train", "-c", f"configs/custom/{a.name}.yaml",
           "--use-cluster", "0", "--num-gpus", str(a.num_gpus)]
    print("running:", " ".join(cmd), f"(in {repo})")
    subprocess.run(cmd, check=True, cwd=repo, env=env)
    print(f"\ndone. checkpoints: {out / 'checkpoints'}\n"
          f"monitor with: tensorboard --logdir {out / 'tensorboard'}")


if __name__ == "__main__":
    main()
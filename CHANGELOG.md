# Changelog

This file tracks how **yolov7-improve** diverges from the official
[WongKinYiu/yolov7](https://github.com/WongKinYiu/yolov7). It records milestones and substantial
changes, so anyone comparing results against upstream (or against an earlier state of this fork)
can see what changed and when.

## How to use this changelog

**What gets an entry.** One entry per commit that changes how the code behaves or how results
come out:

- model architecture or model behaviour (modules, heads, configs, re-parameterization)
- the training pipeline (loss, label assignment, optimizer, schedule, augmentation, data loading)
- evaluation (metrics, NMS, test protocol): anything that affects comparability of numbers
- export / deployment paths
- the environment and dependencies (versions that change numerics or which code paths run)
- milestones (e.g. the first working version of a new feature, a benchmark baseline)

Typo fixes, formatting, comment-only and small doc tweaks do **not** get an entry.

**Order.** Newest entry first, directly below this guide.

**Entry format.** Copy this template and leave out the subsections you don't need:

```markdown
## YYYY-MM-DD · `abc1234` · Short title of the change

### Added
- New capability, file or flag, plus a short reason.
### Changed
- Existing behaviour that now works differently. Say what it was before and what it is now,
  and flag anything that makes old checkpoints or metrics non-comparable.
### Fixed
- Bug and symptom → cause → fix.
### Removed
- What was removed and what to use instead.
```

- **Date:** the commit date (`git log -1 --format=%ad --date=short`).
- **Hash:** the short commit hash. A commit can't contain its own hash, so write the entry with
  `pending` in that slot and commit it. Then replace `pending` with the real hash
  (`git log -1 --format=%h`) in the next commit, for example when you add the next entry.
- Name the files, flags and config keys involved, so the entry can be searched for.
- If the entry adds a user-facing improvement, also add a row to the
  **Improvements over official YOLOv7** table in `README.md`.

---

## 2026-12-10 · `pending` · yolov7-tiny hyp: right-angle rotation off by default

### Changed
- `data/hyp.scratch.tiny.yaml`: `rot90` is `0.0` (was `0.75`), the same as every other hyp file. On two fixed-camera datasets, fine-tuning yolov7-tiny with `rot90: 0.75` lowered mAP@.5:.95 by 0.008 and 0.032 (two runs per setting, run-to-run spread at most 0.004). Set `rot90` explicitly when objects really appear in every orientation. yolov7-tiny results trained with this hyp file are not comparable with runs before this change.

## 2026-12-10 · `25df57e` · Shape-IoU box loss and Inner-IoU option

### Added
- `box_iou: shape` ([Shape-IoU](https://arxiv.org/abs/2312.17663), index 9) with hyp key `shape_scale` (exponent of the target-shape weights, default 0 as in the official code). Implemented in `bbox_iou(..., Shape=True, scale=)` (`utils/general.py`) and used through `BoxLoss` (`utils/loss.py`).
- Hyp key `inner_ratio` ([Inner-IoU](https://arxiv.org/abs/2311.02877), default 1.0 = off): the IoU term of any non-Wise-IoU box loss is computed on auxiliary boxes scaled by this ratio around each box's centre. The objectness target still uses the real boxes. Combining it with `wiou1`-`wiou3` stops training at startup.
- Both keys are in all four `data/hyp.scratch.*.yaml` (after `iou_focal`) and in the `--evolve` bounds of `train.py` and `train_aux.py`. `box_iou` now evolves over 0-9.
- Benchmark (yolov7-tiny, 15-epoch fine-tune at 640, small-object multi-class dataset, `--image-weights`, two runs each): no box-loss option moved mAP@.5:.95 by more than 0.003 from CIoU's 0.200. `inner_ratio: 1.2` gave 0.203 in both runs. `nwd_weight: 0.15` with `nwd_assign: 0.15` raised 16-32 px recall at conf 0.25 from 0.225 to 0.247, with 5.5% fewer missed objects and 11% more false positives. Shape-IoU (scale 0), SIoU, EIoU and `inner_ratio: 0.8` matched CIoU.

## 2026-12-09 · `caa4be4` · Crop training: `crop_random` default 0.2, image-weights guidance

### Changed
- `crop_random` defaults to 0.2 instead of 0.4, in `HYP_DEFAULTS` (`utils/general.py`) and all four `data/hyp.scratch.*.yaml`. Crop training with an unchanged hyp file now places 80% of windows on objects. Set `crop_random: 0.4` to keep the previous sampling.

### Added
- README *Crop training*: guidance on `--image-weights` and `crop_random`, and a second benchmark with `--image-weights` and `--cache-images`.
- Benchmark (same setup as the crop-training entry, re-evaluated on whole images at 1280): with `--image-weights`, whole images gave 0.386 mAP@.5:.95 and `--train-crop 640` gave 0.393 (four runs, sd 0.004), with recall on objects under 16 px of 0.57 vs 0.47. Without image weights, `crop_random` 0.2 gave 0.354 vs 0.333 for 0.4, and 1.0 (no anchoring) gave about 0.21. Precision rose as more windows were anchored. Choosing the anchor object by inverse class frequency, a gradient-norm cap and a peak learning rate of 0.005 did not change mAP. 2 of 12 crop runs without image weights diverged during warmup. None of 16 with image weights did.

## 2026-12-08 · `c5c0261` · Crop training: load at deploy scale, train on object-anchored crops (#8)

### Added
- `--train-crop C` in `train.py` and `train_aux.py`: training samples are C × C crops of images loaded at `--img-size`, so objects keep their deploy size in pixels while each step processes C × C. Validation, autoanchor and the checkpoints are unchanged. C must be a multiple of the largest stride and at most `--img-size`. `--rect`, `--multi-scale` and `--quad` stop training at startup.
- In crop mode `load_crop_mosaic` (`utils/datasets.py`) builds every mosaic and mixup sample: each of the four tiles is a window cut independently from its own image at load scale, instead of the image corner pinned to the mosaic centre. The 9-image mosaic is not used. Without mosaic, `load_crop_single` cuts one window.
- hyp keys `crop_random` (default 0.4: fraction of windows placed uniformly at random; the rest are placed on one uniformly chosen labelled object), `crop_margin` (default 128: load-scale pixels of context around that object, shrinking to fit) and `close_crop` (default 0: final epochs trained on whole images at `--img-size`, rebuilding the loader like `close_mosaic`, and saving `close_crop_batch*.jpg`).
- hyp key `box_area_thr` (default 0.10): a box cut by augmentation keeps its label only if more than this fraction of its area stays visible. It was hard-coded at 0.10, so the default trains as before. The segment path keeps 0.01. In crop mode the area reference is the uncut box, so cutting by the crop window and by `random_perspective` count together.
- The four keys follow `close_mosaic` in all four `data/hyp.scratch.*.yaml` and in `train.py`'s `--evolve` meta dict. `check_crop_hyp` in `utils/general.py` validates them at startup and fills in missing keys, so `hyp.yaml` records the values used.
- The objectness gain scales with the C × C sample size, and back to `--img-size` at the `close_crop` switch.
- Startup logs `train_crop: ...` with C, the load size and the crop settings.
- README *Crop training*: how samples are built, how to choose the settings, and the benchmark.
- Benchmark (yolov7-tiny fine-tuned from COCO weights on a multi-class small-object dataset at 1280, batch 16, two runs per arm): whole images at 1280 for 10 epochs gave 0.313 mAP@.5:.95 with 10 GB of GPU memory. `--train-crop 640` for 27 epochs at roughly matched GPU time gave 0.330 with 2.7 GB, and higher recall at conf 0.25 in every object-size bucket. One final `close_crop` epoch gave 0.322.

### Changed
- `random_perspective` takes `area_thr` and `before` (the uncut boxes used as the area reference). With the defaults the output is unchanged: training samples without `--train-crop` are bit-identical to the previous version.

## 2026-12-04 · `8fc0694` · IoU-aware classification loss: Quality Focal / Varifocal (#15)

### Added
- hyp key `cls_loss` chooses the classification loss on the assigned predictions: `bce` (default, upstream), `qfl` ([Quality Focal Loss](https://arxiv.org/abs/2006.04388)) or `vfl` ([Varifocal Loss](https://arxiv.org/abs/2008.13367)). It also accepts the index 0–2, which `--evolve` uses. With `qfl` / `vfl` the assigned class's target is the detached box quality `q` from `BoxLoss` (the objectness target's value), mapped through label smoothing as `cn + (cp - cn) * q`. The other classes keep target `cn`. `ClsLoss` in `utils/loss.py` applies it in `ComputeLoss`, `ComputeLossOTA` and `ComputeLossAuxOTA` (main and aux heads). `ComputeLossBinOTA` stays BCE.
- hyp keys `cls_gamma` (QFL β / VFL γ, default 2.0) and `vfl_alpha` (VFL weight of the non-assigned class scores, default 0.75). `check_cls_loss` / `parse_cls_loss` in `utils/general.py` validate all three at startup.
- The three keys sit right after `cls_balance` in all four `data/hyp.scratch.*.yaml` files and in the `--evolve` meta dicts of `train.py` / `train_aux.py` (gain 0, not mutated). Hyp files without them train with BCE as before.
- `train.py` / `train_aux.py` log `Cls loss: <name> gamma <g> ...` when `cls_loss` is not `bce`. The line notes that the loss is inactive when `nc == 1`.
- QFL / VFL keep the BCE `pos_weight` (`cls_pw`, `cls_balance`). `fl_gamma` then applies to objectness only.
- Benchmark (yolov7-tiny fine-tuned from COCO weights for 15 epochs at 640, multi-class small-object dataset, one run per variant): BCE 0.191 mAP@.5:.95; QFL 0.133 (`cls: 0.5`) and 0.171 (`cls: 2.0`); VFL 0.134 and 0.174. All runs trained stably. QFL / VFL give a much smaller loss than BCE at the same `cls` gain, so raise `cls` when using them.

### Fixed
- `--evolve` re-reads the hyp file and kept `box_iou` as a name, which the limit clamping can't compare with a number. The re-read hyp now goes through `check_box_loss` and `check_cls_loss`, so both keys are indices again.

## 2026-12-04 · `b448c9b` · Close-mosaic: final epochs without mosaic, mixup and paste_in (#10); shuffle single-GPU training

### Added
- hyp key `close_mosaic: N` (whole number of epochs; 0, `null` or a missing key = off): the last N epochs train on single letterboxed images, the way the model sees them at inference. Mosaic, mixup and paste_in are off in those epochs. Every other augmentation (HSV, `random_perspective` incl. `scale`/`translate`/`rot90`, flips) stays on. `check_close_mosaic` in `utils/general.py` validates it at startup. N at or above `--epochs` turns them off for the whole run.
- `close_mosaic(dataloader)` in `utils/datasets.py` sets `LoadImagesAndLabels.mosaic_closed`. For the persistent `InfiniteDataLoader` it shuts the workers down and builds a new loader over the same dataset and sampler, so the switch is exact at the epoch boundary. Cached images are not reloaded. It works with DDP (every rank switches at the same epoch), with `--resume` past the switch epoch and with `--image-weights`.
- `train.py` / `train_aux.py` log `close_mosaic: ...` at startup and at the switch epoch, and save the first three batches of that epoch as `close_mosaic_batch{0,1,2}.jpg` in the run directory.
- `close_mosaic: 0` in all four `data/hyp.scratch.*.yaml` after `paste_in`, and in `train.py`'s `--evolve` meta dict at the same position (gain 0, not mutated). Hyp files without the key behave as before.

### Fixed
- **Single-GPU training data was never shuffled.** Upstream's `create_dataloader` used a sequential sampler unless DDP was on, so every epoch saw the images in filename order, in the same batches. Mosaic hid most of this, because each mosaic adds three randomly chosen images. Without mosaic, as in the close-mosaic epochs, the batches are identical every epoch, and on frame-sequence data they hold near-duplicate frames. `create_dataloader` takes `shuffle=` (default `False`). The `train.py` / `train_aux.py` training loaders pass `shuffle=True`, so each epoch draws a new random order. Validation, `test.py` and `mine_errors.py` keep their fixed order. DDP is unchanged (`DistributedSampler` already shuffled). `--rect` keeps the image order, as batches must group similar aspect ratios, and logs a warning. **Single-GPU runs before and after this change are not directly comparable.**

## 2026-12-04 · `b7f439f` · Selectable box loss; yolov7-tiny hyp back to CIoU (#19)

### Added
- hyp key `box_iou` chooses the box regression loss: `ciou` (default, upstream), `iou`, `giou`, `diou`, `eiou`, `siou`, `wiou1`, `wiou2` or `wiou3`. It also accepts the index of the name in that order (0–8), which `--evolve` uses. `check_box_loss` / `parse_box_iou` in `utils/general.py` validate it at startup, and `BoxLoss` in `utils/loss.py` applies it to every training loss (OTA, non-OTA, P6 aux).
- hyp key `iou_alpha` (Alpha-IoU power, > 0, 1 = off) and `iou_focal` (Focal-EIoU weight exponent, >= 0, 0 = off), placed after `wiou_t` in every hyp file and in the `--evolve` meta dicts (not mutated). Focal weighting divides by the summed weights (Focal-EIoU paper Eq. 11). Neither combines with Wise-IoU: training stops at startup.
- With `box_iou` other than `ciou`, the objectness target is that loss's similarity value without the alpha power, clamped at 0. Wise-IoU keeps plain IoU.
- `train.py` / `train_aux.py` log one `Box loss: ...` line at startup when any box-loss key differs from upstream.
- README *Box loss options*: how each option works, its benefits and drawbacks from the papers, and the #19 benchmark.

### Changed
- **The hyp key `wiou` is replaced by `box_iou`, in the same position.** A hyp file that still has `wiou` stops at startup. Replace `wiou: 0` with `box_iou: ciou`, and `wiou: 1|2|3` with `box_iou: wiou1|wiou2|wiou3`. `BoxLoss` still reads `wiou` from older checkpoints' hyp.
- `data/hyp.scratch.tiny.yaml`: `box_iou: ciou` (was `wiou: 3`) and `nwd_weight: 0.0` (was `0.15`), so yolov7-tiny trains with upstream's CIoU again, like every other hyp file. In the #19 benchmark (yolov7-tiny fine-tuned for 15 epochs, two runs per variant), CIoU gave the best mAP@.5:.95: 0.190, against 0.186–0.187 for Wise-IoU v3 with or without NWD. NWD raised recall of 16–32 px objects at conf 0.25 from 0.177 to 0.196, so it remains an option for small-object recall. To keep the previous behaviour, set `box_iou: wiou3` and `nwd_weight: 0.15`. Runs trained with the old tiny defaults are not directly comparable with new ones.

### Fixed
- `bbox_iou` with `EIoU=True` and `alpha != 1` now raises the width and height error terms to the alpha power, as it already did for their denominators. Unchanged at alpha 1.

## 2026-12-03 · `6e8cc26` · Re-parameterization script; rectangular export verified

### Added
- `reparameterize.py`: converts a P5 training checkpoint (yolov7-tiny, yolov7, yolov7x; IDetect head) into its `cfg/deploy` model, with the ImplicitA/ImplicitM layers folded into the output convolutions. It reads `ema` if present, else `model`, and saves `{'model': FP16 deploy model, 'optimizer': None, 'training_results': None, 'epoch': -1}` as `<stem>_reparam.pt`. Before saving, it compares training and deploy outputs at every `--img-size H W` and aborts if they differ by more than `--tol` (default 0.01). For yolov7-tiny the result is bit-identical to the upstream notebook's folding method. The notebook (`tools/reparameterization.ipynb`) has no yolov7-tiny section.
- README *Export* section: re-parameterize before export, and how to use rectangular input sizes.

### Verified (no code change needed)
- Rectangular input (#9) works end to end for yolov7-tiny at 736×1280 and 576×960, as well as square 640 and 1280:
  - Training model vs re-parameterized model: largest output difference below 5e-4.
  - `export.py --grid --simplify` ONNX in onnxruntime vs PyTorch: largest difference of the decoded outputs below 1e-3. NMS gives identical detections on validation images.
- Checkpoints saved by this fork (torch 2.5.1) load in tensorrtx's `gen_wts.py` under torch 1.8 / Python 3.6 and torch 2.8 / Python 3.10, and build TensorRT 7.1 and 10.3 engines.

## 2026-12-03 · `177f795` · Exclusive warmup keys: warmup_epochs, warmup_steps, warmup_ratio

### Added
- hyp keys `warmup_steps` and `warmup_ratio`, alternatives to `warmup_epochs` for setting the warmup length. `warmup_steps` is a number of batch iterations (dataloader batches, the `ni` counter), not optimizer steps: with nominal-batch accumulation one optimizer step can span several batches. `warmup_ratio` is a fraction (0 to 1) of all batches, `round(warmup_ratio * epochs * nb)` with `epochs` the total planned epochs. Both are checked by `check_warmup` / `warmup_iterations` in `utils/general.py`.
- `train.py` / `train_aux.py` log `warmup: N iterations (key=value)` once at start.
- `--evolve` supports only `warmup_epochs` (it mutates that key by position): a hyp file that contains `warmup_steps` or `warmup_ratio`, even as null, is rejected with a `ValueError`.

### Changed
- Exactly one of `warmup_epochs`, `warmup_steps`, `warmup_ratio` must be set (a key set to null counts as unset). Otherwise training stops at startup with a `ValueError`, before any data is loaded. Existing hyp files keep `warmup_epochs: 3.0` and behave identically.

## 2026-12-02 · `3b64f92` · Warmup length follows `warmup_epochs` only

### Changed
- `train.py` / `train_aux.py`: warmup iterations are now `round(warmup_epochs * nb)`. Upstream used
  `max(warmup_epochs * nb, 1000)`, so on small datasets the 1000-iteration floor overrode the hyp
  (e.g. 50 batches/epoch → 20 warmup epochs, not 3). Warmup is now always `warmup_epochs` passes over
  the data (fractions allowed, 0 disables it). Unchanged whenever `warmup_epochs * nb ≥ 1000`
  (e.g. COCO); small-dataset runs are not comparable with runs from before this change.

## 2026-12-02 · `9a94675` · Evaluation report files and error-mining script

### Added
- `test.py` report files (#4). Standalone runs (`--task val|test|train`) now write three files
  to the run directory, alongside the existing console output:
  - `per_class.csv`: P, R, mAP@.5 and mAP@.5:.95 per class, plus an `all` row.
  - `size_recall.csv`: recall at `--report-conf` (default 0.25) per class and per GT-size bucket.
    Buckets are √(w·h) in network-input pixels: <16, 16–32, 32–96, ≥96. A console table is
    printed too.
  - `confusion_pairs.csv`: true→pred counts and rates, misses (→ background) and false positives.
    The top 10 class↔class confusions are printed.

  `test()` gains `report=False, report_conf=0.25`. Per-epoch evals in `train.py` don't write
  reports, and metrics and return values are unchanged.
- `mine_errors.py` (#5) runs a model on a split and matches predictions to GT greedily by
  confidence, IoU ≥ `--match-iou` against any class. Outputs:
  - context crops (GT green, prediction red) in `confusion/<gt>__as__<pred>/`, `fn/<gt>/` and
    `fp/<pred>/`, highest confidence first, at most `--max-per-group` per group
  - `errors.csv` with every error in original-image pixels, for label review
  - `summary.txt` with totals, a per-class table and the top confusion pairs

  It checks that TP + confusion + FN equals the GT count.

### Notes
- This fork's `ConfusionMatrix` indexes `[true, pred]` for matches, `[nc, true]` for misses and
  `[pred, nc]` for false positives. Upstream counts false positives only in images with at least
  one match, so the FP rows in `confusion_pairs.csv` undercount. Use `mine_errors.py` for exact
  FP numbers.
- The report uses a separate confusion matrix that also sees images with no predictions. The
  `confusion_matrix.png` plot is unchanged.

## 2026-12-01 · `28d466a` · Wise-IoU and NWD box loss, NWD in OTA assignment

### Added
- **Wise-IoU** box loss ([arXiv:2301.10051](https://arxiv.org/abs/2301.10051)), hyp key
  `wiou: 0|1|2|3` (0 = upstream CIoU). v1 is `R_WIoU * L_IoU` with
  `R_WIoU = exp(rho² / (W_g² + H_g²)*)`; only the enclosing-box term is detached (eq. 17). v2 adds
  the monotonic focusing `(L_IoU / mean)^0.5`. v3 adds the non-monotonic focusing
  `r = β / (δ α^(β-δ))` with `α = 1.9, δ = 3` (the paper's YOLOv7 values). The running mean of
  `L_IoU` belongs to each loss instance, is updated only while gradients are enabled (so val loss
  doesn't move it), and uses the paper's momentum `m = 1 - 0.05^(1/(t·n))` (eq. 23). Here `n` is
  batches per epoch and `t = wiou_t × epochs` (hyp key `wiou_t`, default 0.3, which matches the
  paper's t = 34 of 120). `train.py` / `train_aux.py` compute it as `hyp['wiou_momentum']`. Class
  `WIoU` in `utils/loss.py`.
- **NWD** (Normalized Gaussian Wasserstein Distance,
  [arXiv:2110.13389](https://arxiv.org/abs/2110.13389)), `bbox_nwd` / `box_nwd` in
  `utils/general.py`.
  - Hyp key `nwd_weight` (0 = off) blends `1 - NWD` into the box loss,
    `(1 - w)·L_box + w·L_NWD`. It also blends NWD into the objectness target,
    `(1 - w)·IoU + w·NWD`.
  - Hyp key `nwd_assign` (0 = off) blends NWD into the OTA label-assignment cost,
    `-log((1 - a)·IoU + a·NWD)`. Dynamic-k is still computed from IoU, so the number of positives
    per GT doesn't change. OTA's candidates come from the centre prior, so NWD only re-ranks them.
    Expect a smaller effect than the paper's threshold-based assigner.
  - Hyp key `nwd_c` sets the constant C in pixels. 0 (the default) computes the dataset's mean
    object size √(w·h) at `--img-size` (`mean_object_size` in `utils/general.py`), as the paper
    recommends (12.8 px for AI-TOD). NWD is always evaluated in pixels.
- `BoxLoss` in `utils/loss.py` holds the box term (CIoU or WIoU, plus NWD) and the objectness
  target. `ComputeLoss`, `ComputeLossOTA` and `ComputeLossAuxOTA` all use it. Lead and aux heads
  share one WIoU running mean, as the paper prescribes. `ComputeLossBinOTA` stays CIoU.
- `bbox_iou` gains SIoU, EIoU, WIoU, Focal-* and alpha-IoU variants. With the defaults
  (`alpha=1`, `Focal=False`) IoU/GIoU/DIoU/CIoU are bit-identical to upstream.
- The new hyp keys are in all four `data/hyp.scratch.*.yaml` files and in the `--evolve` `meta`
  dicts. `hyp.scratch.tiny.yaml` enables `wiou: 3, nwd_weight: 0.15`. The other hyp files keep
  upstream behaviour.

### Changed
- **`hyp.scratch.tiny.yaml` now trains with WIoU v3 + NWD (0.15) instead of CIoU.** Results are not
  comparable with earlier tiny runs. With all the new keys at 0, the losses are identical to
  before.
- WIoU's `R_WIoU ∈ [1, e)` can make `box` loss values up to ~2.7× larger than CIoU early in
  training. The `box` gain may need lowering.

### Known limitations
- The WIoU running mean is not checkpointed. `--resume` restarts it at 1.0. Under DDP each rank
  keeps its own mean.

## 2026-12-01 · `dc54dbd` · Class-balanced classification loss

### Added
- Hyp key `cls_balance` (a power, 0 = off). It sets a per-class BCE `pos_weight` for the
  classification loss: `pos_weight_c = cls_pw * (n_max / n_c) ** cls_balance`, where `n_c` is the
  number of class-`c` boxes in the training labels (from `model.class_weights`, which
  `train.py` / `train_aux.py` attach). The most frequent class keeps `cls_pw` and rarer classes
  are upweighted: with a 99:1 split, `0.5` gives `[1, ~10]` and `1.0` gives `[1, 99]`. This helps
  with strong class imbalance. It is computed by `cls_pos_weight` in `utils/loss.py` and used by
  all four loss classes (`ComputeLoss`, `ComputeLossOTA`, `ComputeLossAuxOTA`,
  `ComputeLossBinOTA`), so it covers P5 OTA, `loss_ota: 0`, P6 aux training and the validation
  loss. When it is enabled, training logs the per-class weights once.
- A missing key reads as 0, so old hyp files and checkpoint `hyp.yaml`s are unaffected. The key
  is added as `cls_balance: 0.0` (right after `cls_pw`) to all four `hyp.scratch.*.yaml` files and
  to the `--evolve` meta in `train.py` / `train_aux.py` (range 0–1). It has no effect on
  single-class data: the cls loss only runs when `nc > 1`.

## 2026-11-30 · `6ec188a` · Right-angle rotation augmentation, explicit scale range

### Added
- Hyp key `rot90` (probability): `utils/datasets.py` `random_perspective` adds a random
  90/180/270° turn on top of `degrees`. Axis-aligned boxes map exactly onto axis-aligned boxes,
  so labels stay tight, unlike arbitrary-angle `degrees`, where rotated corners make boxes loose.
  On a non-square canvas (`--rect`, no mosaic) only 180° is used, because 90/270 would crop the
  image. A missing key reads as 0, so old hyp files and checkpoint `hyp.yaml`s are unaffected.
  The key is also added to the `--evolve` meta in `train.py` / `train_aux.py` (range 0–1) and as
  `rot90: 0.0` to `hyp.scratch.p5/p6/custom.yaml`.
- Hyp key `scale` also accepts `[gain_min, gain_max]`. The scalar form keeps the upstream range
  `(1 - s, 1.1 + s)`. The list form is not supported by `--evolve`.

### Changed
- `data/hyp.scratch.tiny.yaml`: `rot90: 0.75` (0/90/180/270° with 25% each) and
  `scale: [0.75, 1.5]` (was `0.5`, i.e. 0.5–1.6). Results trained with this hyp file are not
  comparable with upstream yolov7-tiny training.

## 2026-11-30 · `be74fac` · uv environment, face-detection test dataset, compatibility fixes

### Added
- `pyproject.toml`, `uv.lock` and `.python-version`: a reproducible uv environment with Python
  3.11, `torch 2.5.1+cu124`, `torchvision 0.20.1+cu124` and `numpy 1.23.5`. The versions are
  chosen so the upstream code runs unmodified: torch < 2.6 keeps `torch.load(weights_only=False)`
  for pickled checkpoints, numpy < 1.24 still has `np.int`, and the cu124 wheels support Pascal
  GPUs (GTX 10xx). An `export` dependency group (onnx, onnxsim, onnxruntime, coremltools,
  onnx-graphsurgeon) is installed by default.
- `data/face_detection.yaml`: a 1-class face dataset (4344 train / 1318 val images) used as the
  local test dataset for training and evaluation. It holds a machine-specific absolute path.
- `weights/` directory (tracked through `.gitkeep`; `*.pt` files stay gitignored) as the place
  for downloaded and pretrained weights.
- `CHANGELOG.md` (this file).

### Changed
- `requirements.txt` is now generated from `uv.lock`
  (`uv export --frozen --no-hashes --no-group export --no-emit-project -o requirements.txt`)
  instead of being maintained by hand. Upstream's `protobuf<4.21.3` and `numpy<1.24` pins are
  replaced by the exact locked versions.
- `README.md` is rewritten around the uv workflow and this fork, with an empty
  "Improvements over official YOLOv7" section.
- `.gitignore` no longer ignores `.python-version`, so the Python pin is committed.

### Fixed
- `utils/google_utils.py` `attempt_download`: automatic weight download always failed.
  Upstream's only release (`v0.1`) is a pre-release, so `/releases/latest` returns 404, and the
  `git tag` fallback crashed with `IndexError` because this fork has no tags. It now reads the
  `/releases` list (with a timeout), falls back to tag `v0.1`, and lists the `*_training.pt`
  assets in the offline fallback.
- `train.py`, `train_aux.py`: multi-GPU DDP was broken under torch ≥ 2.0.
  `torch.distributed.launch` now passes `--local-rank` (dashed), which argparse rejected, and
  `torchrun` passes the rank only through `LOCAL_RANK`, so DDP mode was silently skipped. The
  scripts now accept `--local-rank` / `--local_rank` and default to `$LOCAL_RANK`.
- `utils/general.py` `check_requirements` (called by `hubconf.py`): it ignored environment
  markers, so it demanded Windows-only packages on Linux, and it ran whichever `pip` was first
  on `PATH`, which could install into a different interpreter. It now evaluates markers and
  installs through `sys.executable -m pip`.
- `utils/loss.py` `ComputeLossAuxOTA` (`build_targets`, `build_targets2`) and
  `ComputeLossBinOTA.build_targets`: `train_aux.py` crashed on the first batch with
  `RuntimeError: indices should be either on cpu or on the same device`. `from_which_layer` was
  created on the CPU and then indexed with a CUDA mask. It is now created on `targets.device`.
  Upstream had already fixed this in `ComputeLossOTA` only. The loss values are unchanged.
- `export.py` CoreML: coremltools ≥ 7 converts to `mlprogram` by default, which can't be saved
  as `.mlmodel`, so the export failed. The export now passes `convert_to='neuralnetwork'`, which
  restores the `.mlmodel` output and the `--int8`/`--fp16` quantisation path. CoreML export with
  `--grid` still fails (coremltools can't convert the in-place grid decode); the other formats
  are unaffected.

## 2023-11-03 · `a207844` · Fork baseline

- The fork starts from upstream `WongKinYiu/yolov7` `main` at `a207844` (the last upstream
  commit), with the full upstream history kept. No code changes. All later entries are relative
  to this point.

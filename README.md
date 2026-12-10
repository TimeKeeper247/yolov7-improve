# YOLOv7 *With Improvements*

A fork of the official [WongKinYiu/yolov7](https://github.com/WongKinYiu/yolov7). It adds
improvements to the detector, the training pipeline and evaluation, plus a reproducible
[uv](https://docs.astral.sh/uv/) environment. Paper:
[YOLOv7: Trainable bag-of-freebies sets new state-of-the-art for real-time object detectors](https://arxiv.org/abs/2207.02696)

[![arxiv.org](http://img.shields.io/badge/cs.CV-arXiv%3A2207.02696-B31B1B.svg)](https://arxiv.org/abs/2207.02696)
[![Upstream](https://img.shields.io/badge/upstream-WongKinYiu%2Fyolov7-blue)](https://github.com/WongKinYiu/yolov7)

- **What changed relative to upstream, and when:** [CHANGELOG.md](CHANGELOG.md), with one entry
  per substantial commit and a guide on how to write entries at the top.
- **Baseline:** upstream `main` at `a207844`. Anything not listed below or in the changelog
  behaves exactly like upstream.

## Improvements over official YOLOv7

Features this fork adds on top of upstream YOLOv7. Environment and compatibility fixes are
recorded in the [changelog](CHANGELOG.md), not here.

| Feature | Description | Usage / flag | Changelog entry |
| :-- | :-- | :-- | :-- |
| Right-angle rotation augmentation | Random 90/180/270° rotation of training images. Unlike `degrees`, boxes stay tight because axis-aligned boxes map exactly onto axis-aligned boxes. Combined with `fliplr` it covers all 8 orientations. Use it only when objects really appear in every orientation, for example overhead imagery at arbitrary angles. On two fixed-camera datasets, `rot90: 0.75` lowered yolov7-tiny mAP@.5:.95 by 0.008 and 0.032. | hyp key `rot90: <probability>` (0 = off, the default in every `data/hyp.scratch.*.yaml`; `0.75` gives 0/90/180/270° with 25% each) | [2026-11-30 · Right-angle rotation](CHANGELOG.md) |
| Explicit scale range | `scale` accepts `[gain_min, gain_max]` as well as upstream's scalar `s` (→ `1-s … 1.1+s`). | hyp key `scale: [0.75, 1.5]` | [2026-11-30 · Right-angle rotation](CHANGELOG.md) |
| Class-balanced cls loss | Per-class BCE `pos_weight = cls_pw * (n_max / n_c) ** power`, from training-label class counts, against strong class imbalance. Rare classes are upweighted and the most frequent class is left unchanged. Applies to every loss (OTA, non-OTA, P6 aux). | hyp key `cls_balance: <power>`: `0` off (default), `0.5` sqrt-damped, `1.0` full inverse frequency | [2026-12-01 · Class-balanced classification loss](CHANGELOG.md) |
| IoU-aware classification loss | [Quality Focal](https://arxiv.org/abs/2006.04388) or [Varifocal](https://arxiv.org/abs/2008.13367) loss on the class branch, with the detached box IoU as the assigned class's target. Applies to OTA, non-OTA and P6 aux losses. Trails BCE when fine-tuning from COCO weights. | hyp keys `cls_loss: bce` (default) \| `qfl` \| `vfl`, `cls_gamma: 2.0`, `vfl_alpha: 0.75`. See [Classification loss options](#classification-loss-options). | [2026-12-04 · IoU-aware classification loss](CHANGELOG.md) |
| Selectable box loss | Choose the box regression loss from the hyp file: CIoU (upstream), IoU, GIoU, DIoU, EIoU, SIoU, [Shape-IoU](https://arxiv.org/abs/2312.17663) or [Wise-IoU](https://arxiv.org/abs/2301.10051) v1/v2/v3, optionally with the Alpha-IoU power, Focal-EIoU weighting or [Inner-IoU](https://arxiv.org/abs/2311.02877) auxiliary boxes. Applies to OTA, non-OTA and P6 aux losses. | hyp keys `box_iou: ciou` (default), `iou_alpha: 1.0` (off), `iou_focal: 0.0` (off), `inner_ratio: 1.0` (off), `shape_scale: 0.0`, `wiou_t: 0.3`. See [Box loss options](#box-loss-options). | [2026-12-04 · Selectable box loss](CHANGELOG.md) |
| NWD box loss | [Normalized Gaussian Wasserstein Distance](https://arxiv.org/abs/2110.13389) is blended with the IoU-based box loss and the objectness target. It gives smooth gradients for small or non-overlapping boxes, where IoU gives none. | hyp keys `nwd_weight: <0-1>` (0 = off, the default), `nwd_c: <px>` (0 = dataset mean object size). See [Box loss options](#box-loss-options). | [2026-12-01 · Wise-IoU and NWD](CHANGELOG.md) |
| NWD label assignment | NWD is blended into the OTA assignment cost so small objects get better-ranked positives. | hyp key `nwd_assign: <0-1>` (0 = off, the default) | [2026-12-01 · Wise-IoU and NWD](CHANGELOG.md) |
| Explicit warmup length | Warmup is set by exactly one of `warmup_epochs` (passes over the data), `warmup_steps` (batch iterations) or `warmup_ratio` (fraction of all batches). There is no hidden 1000-iteration floor, as upstream has, which on small datasets stretches warmup over many epochs. Conflicting or missing keys fail at startup. | hyp keys `warmup_epochs: 3.0` (fractions ok, 0 disables), `warmup_steps: <n>`, `warmup_ratio: <0-1>`: set exactly one | [2026-12-03 · Exclusive warmup keys](CHANGELOG.md) |
| Close-mosaic | The last N epochs train on single letterboxed images, as at inference: mosaic, mixup and paste_in are off and every other augmentation stays on. Mosaic breaks up scene context and gives image statistics unlike the full frames seen at inference. Finishing on full frames helps most where a class depends on where the object sits in the scene. | hyp key `close_mosaic: <epochs>` (`0` off, the default). The switch epoch's first batches are saved as `close_mosaic_batch*.jpg`. | [2026-12-04 · Close-mosaic](CHANGELOG.md) |
| Crop training | Train on C × C crops of images loaded at the deploy size, so objects keep their deploy pixel size at a fraction of the compute and GPU memory. Mosaic tiles are independent crop windows, mostly placed on labelled objects with a context margin, with some random windows for background. Validation stays on whole images. | `--train-crop 640` with `--img-size 1280 1280`, plus `--image-weights` for imbalanced classes; hyp keys `crop_random: 0.2`, `crop_margin: 128`, `close_crop: 0`, `box_area_thr: 0.10`. See [Crop training](#crop-training). | [2026-12-08 · Crop training](CHANGELOG.md) |
| Evaluation report files | `test.py` writes `per_class.csv`, `size_recall.csv` (recall per class × object-size bucket at network-input scale) and `confusion_pairs.csv` (which classes get confused with which, plus misses and false positives). | automatic on standalone `test.py` runs; `--report-conf 0.25` | [2026-12-02 · Evaluation report files](CHANGELOG.md) |
| Re-parameterization script | `reparameterize.py` converts a P5 training checkpoint (IDetect head) into its deploy model (Detect head) for export and TensorRT builders, and checks that both give the same output at each requested input size, square or rectangular. The notebook covers only yolov7 and yolov7x among the P5 models; the script also covers yolov7-tiny. | `uv run python reparameterize.py --weights best.pt --img-size 736 1280` → `best_reparam.pt` | [2026-12-03 · Re-parameterization script](CHANGELOG.md) |
| Error mining | `mine_errors.py` writes context crops and a CSV of every class confusion, miss and false positive, highest confidence first, ready for label review. | `uv run python mine_errors.py --weights best.pt --data data.yaml --img-size 640` → `runs/mine/<name>/` | [2026-12-02 · Evaluation report files](CHANGELOG.md) |

## Setup

Requirements:
- Linux with an NVIDIA GPU and a driver that supports CUDA 12.4. Tested on 2× GTX 1080 Ti
  (Pascal, sm_61) with driver 580.
- [uv](https://docs.astral.sh/uv/getting-started/installation/).

```shell
uv sync                       # creates .venv: Python 3.11, torch 2.5.1+cu124, + export tools
uv sync --no-group export     # same, without the ONNX/CoreML export dependencies
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

How to work in this repo:
- Run every command **from the repo root** through `uv run python <script>.py ...`. The scripts
  import `models.*` / `utils.*` and read `cfg/`, `data/` with relative paths.
- If another virtualenv is active in your shell, uv prints a `VIRTUAL_ENV ... does not match`
  warning and uses `.venv` anyway. The warning is harmless.
- **Why the versions are pinned:** the upstream code pickles whole `nn.Module`s into checkpoints,
  which `torch.load` refuses by default from torch 2.6 on. It also uses `np.int`, which numpy
  1.24 removed. numpy < 1.24 in turn needs Python ≤ 3.11. The cu124 torch wheels still support
  Pascal GPUs. Don't bump `torch`, `numpy` or Python without porting those code paths first.
- **Dependencies:** `pyproject.toml` + `uv.lock` are the source of truth. `requirements.txt` is
  generated (`hubconf.py` checks it at load time), so regenerate it after any lock change:
  ```shell
  uv add "pkg~=X.Y"     # or: uv lock --upgrade-package pkg
  uv export --frozen --no-hashes --no-group export --no-emit-project -o requirements.txt
  ```

Pretrained weights are downloaded automatically into the path you pass to `--weights` when the
file is missing and its name matches an asset of the upstream
[v0.1 release](https://github.com/WongKinYiu/yolov7/releases/tag/v0.1). Keep them in `weights/`;
`*.pt` files are gitignored.

| Use | Files |
| :-- | :-- |
| Inference / evaluation (re-parameterized) | `yolov7.pt` `yolov7x.pt` `yolov7-w6.pt` `yolov7-e6.pt` `yolov7-d6.pt` `yolov7-e6e.pt` `yolov7-tiny.pt` |
| Fine-tuning (training checkpoints) | `yolov7_training.pt` `yolov7x_training.pt` `yolov7-w6_training.pt` `yolov7-e6_training.pt` `yolov7-d6_training.pt` `yolov7-e6e_training.pt` `yolov7-tiny.pt` |

## Datasets

A dataset is described by a YAML file in `data/`:

```yaml
train: /abs/path/images/train     # dir of images, a .txt list of image paths, or a list of either
val: /abs/path/images/valid
test: /abs/path/images/valid      # optional; used by test.py --task test
nc: 1
names: ['face']
```

Labels use the YOLO format: one `.txt` per image with one row per object,
`class cx cy w h`, normalised to 0–1 (polygon rows are converted to boxes). A label file's path is
the image path with `/images/` replaced by `/labels/`. Images without objects get an empty label
file or no file at all. The first run writes a `labels/<split>.cache` file next to the labels;
delete it if you change the labels.

| Dataset YAML | What it is |
| :-- | :-- |
| `data/face_detection.yaml` | **Local test dataset**: 1 class (`face`), 4344 train / 1318 val images (Roboflow export). It uses an absolute, machine-specific path, so edit it on another machine. |
| `data/coco.yaml` | MS COCO 2017. Run `bash scripts/get_coco.sh` to download into `./coco`. The pycocotools evaluation also needs [annotations](http://images.cocodataset.org/annotations/annotations_trainval2017.zip) in `./coco/annotations/instances_val2017.json`. |

## Training

Outputs go to `runs/train/<name>/`: `weights/{best,last}.pt`, `results.txt`/`results.png`,
`hyp.yaml`, `opt.yaml` and plots. `--weights ''` trains from scratch. `nc` in the model cfg is
overridden by the dataset YAML automatically, so the stock cfgs work for any class count.

Face dataset (single GPU):

```shell
# yolov7-tiny, fine-tuned from the pretrained tiny weights
uv run python train.py --weights weights/yolov7-tiny.pt --cfg cfg/training/yolov7-tiny.yaml \
    --data data/face_detection.yaml --hyp data/hyp.scratch.tiny.yaml \
    --epochs 100 --batch-size 32 --img-size 640 640 --device 0 --workers 8 --name face-tiny

# yolov7, transfer learning from the training checkpoint
uv run python train.py --weights weights/yolov7_training.pt --cfg cfg/training/yolov7.yaml \
    --data data/face_detection.yaml --hyp data/hyp.scratch.custom.yaml \
    --epochs 100 --batch-size 16 --img-size 640 640 --device 0 --workers 8 --name face-yolov7

# P6 models (w6/e6/d6/e6e) need train_aux.py (auxiliary heads); they're meant for 1280 input
uv run python train_aux.py --weights weights/yolov7-w6_training.pt --cfg cfg/training/yolov7-w6.yaml \
    --data data/face_detection.yaml --hyp data/hyp.scratch.custom.yaml \
    --epochs 100 --batch-size 8 --img-size 1280 1280 --device 0 --workers 8 --name face-w6
```

COCO from scratch:

```shell
uv run python train.py --workers 8 --device 0 --batch-size 32 --data data/coco.yaml --img 640 640 \
    --cfg cfg/training/yolov7.yaml --weights '' --name yolov7 --hyp data/hyp.scratch.p5.yaml
uv run python train_aux.py --workers 8 --device 0 --batch-size 16 --data data/coco.yaml --img 1280 1280 \
    --cfg cfg/training/yolov7-w6.yaml --weights '' --name yolov7-w6 --hyp data/hyp.scratch.p6.yaml
```

Multi-GPU (DDP). `--batch-size` is the total across GPUs:

```shell
uv run torchrun --nproc_per_node 2 --master_port 9527 train.py --device 0,1 --sync-bn \
    --batch-size 64 --workers 8 --data data/face_detection.yaml --img 640 640 \
    --cfg cfg/training/yolov7-tiny.yaml --weights weights/yolov7-tiny.pt \
    --hyp data/hyp.scratch.tiny.yaml --name face-tiny-ddp
```

Useful flags:
- `--resume [path/to/last.pt]` resumes an interrupted run.
- `--freeze N` freezes the first N layers.
- `--cache-images` caches images in RAM.
- `--rect` uses rectangular batches.
- `--multi-scale` varies the image size by ±50%.
- `--single-cls` treats all classes as one.
- `--adam` uses Adam instead of SGD.
- `--evolve` runs hyperparameter evolution.

Hyperparameter files are `data/hyp.scratch.{p5,p6,tiny,custom}.yaml`. Setting `loss_ota: 0`
switches from the OTA loss to the faster plain YOLOv5-style `ComputeLoss`.

### Monitoring with TensorBoard

Every training run except `--evolve` writes a TensorBoard event file to `runs/train/<name>/`. It holds per-epoch train and val losses (box, obj, cls), precision, recall, mAP@.5, mAP@.5:.95 and the learning rate of each parameter group. Serve all runs from the training machine:

```shell
uv run tensorboard --logdir runs/train --bind_all   # http://<training-host>:6006/
```

`--bind_all` makes TensorBoard reachable from other machines on the network. To keep it private, leave it out and forward the port over SSH instead:

```shell
ssh -L 6006:localhost:6006 <user>@<training-host>   # then open http://localhost:6006/
```

### Box loss options

The box regression loss is chosen in the hyp file and applies to every training loss: OTA, plain `ComputeLoss` (`loss_ota: 0`) and the P6 auxiliary-head loss. Every shipped hyp file uses upstream's CIoU, and with these values training is bit-identical to upstream:

```yaml
box_iou: ciou     # base loss: ciou, iou, giou, diou, eiou, siou, wiou1, wiou2, wiou3, shape
wiou_t: 0.3       # wiou2/wiou3 only: running-mean horizon, fraction of all epochs
iou_alpha: 1.0    # Alpha-IoU power, > 0; 1 = off
iou_focal: 0.0    # Focal-EIoU weight exponent, >= 0; 0 = off
inner_ratio: 1.0  # Inner-IoU auxiliary box scale, > 0; 1 = off
shape_scale: 0.0  # shape only: exponent of the target-shape weights, >= 0
nwd_weight: 0.0   # NWD share of the box loss and objectness target, 0-1; 0 = off
nwd_assign: 0.0   # NWD share of the OTA assignment cost, 0-1; 0 = off
nwd_c: 0.0        # NWD constant C in pixels; 0 = mean object size of the training labels
```

- `box_iou` also accepts the index of the name in that list (0–9), which is the form `--evolve` uses.
- `iou_alpha`, `iou_focal` and `inner_ratio` work with `ciou`, `iou`, `giou`, `diou`, `eiou`, `siou` and `shape`, and with each other. Combining them with a Wise-IoU variant stops training at startup.
- The NWD keys combine with every `box_iou` choice.
- The objectness target is the chosen loss's similarity value (before the alpha power, and with the real boxes rather than the Inner-IoU auxiliary boxes), clamped at 0, as upstream does with CIoU. Wise-IoU uses plain IoU. NWD blends its share into the target.
- A hyp file with the old `wiou` key stops at startup with the `box_iou` value to use instead.

In the table, IoU is intersection over union, ρ is the distance between the box centres, c is the diagonal of the smallest box enclosing both, and `w`, `h` are the box width and height.

| Option | Loss | Benefits | Drawbacks |
| :-- | :-- | :-- | :-- |
| `iou` ([UnitBox](https://arxiv.org/abs/1608.01471)) | `1 - IoU`. The paper uses `-ln(IoU)`. | Scale-invariant, and it optimises exactly what evaluation measures. The simplest option. | Zero gradient when the boxes don't overlap, so a prediction that misses its target gets no signal. On tiny boxes, a shift of one or two pixels changes IoU sharply, so the loss is noisy. |
| `giou` ([GIoU](https://arxiv.org/abs/1902.09630)) | `1 - IoU + (area of the enclosing box not covered by either box) / (enclosing box area)`. | Gives a gradient for boxes that don't overlap. The paper reports YOLOv3 on VOC07 rising from 0.461 to 0.477 AP. | When one box contains the other, the extra term is zero and it falls back to plain IoU. It tends to grow the prediction until it overlaps the target and only then shrink it, so it converges slowly ([DIoU paper](https://arxiv.org/abs/1911.08287)). |
| `diou` ([DIoU](https://arxiv.org/abs/1911.08287)) | `1 - IoU + ρ² / c²`. | Pulls the centres together directly, so it converges faster than GIoU, including for nested boxes. | Ignores shape: boxes with the same centre and IoU but different aspect ratios get the same loss. |
| `ciou` (default, [CIoU](https://arxiv.org/abs/1911.08287)) | DIoU `+ α·v`. `v` measures the difference in aspect ratio, and `α = v / ((1 - IoU) + v)` gives overlap priority. | Covers overlap, centre distance and aspect ratio. The upstream default. The paper reports YOLOv3 on VOC07 rising from 46.57 (plain IoU) to 49.21 AP. Within 0.003 mAP@.5:.95 of every other option in the benchmarks below. | `v` is zero for any box with the right aspect ratio, whatever its size. The width and height gradients of `v` have opposite signs, so `v` alone can never grow or shrink both together ([EIoU paper](https://arxiv.org/abs/2101.08158)). |
| `eiou` ([EIoU](https://arxiv.org/abs/2101.08158)) | `1 - IoU + ρ² / c² + (w - w_gt)² / C_w² + (h - h_gt)² / C_h²`, with `C_w`, `C_h` the enclosing box's width and height. | Penalises the width and height errors directly, which fixes both CIoU problems. The paper reports faster convergence and higher COCO AP than CIoU. | Larger gradients than CIoU: the authors had to change their learning-rate schedule, and the `box` gain may need retuning. In the benchmark below: same mAP as CIoU, but the lowest small-object recall and the fewest false positives. |
| `siou` ([SIoU](https://arxiv.org/abs/2205.12740)) | `1 - IoU + (Δ + Ω) / 2`. An angle cost steers the centre offset towards the nearest axis. The distance cost Δ is scaled by that angle, and the shape cost Ω penalises relative width and height errors with exponent θ = 4. | Moving along one axis at a time reduces the degrees of freedom, so the paper claims faster convergence and +2.4% mAP@.5:.95 (+3.6% mAP@.5) on COCO. | Single-author preprint. The loss weights and θ were tuned for each dataset by a genetic algorithm (paper range 2–6), but θ is fixed at 4 here. Each distance term saturates at 1, so very distant boxes get a weaker pull. More operations, and more numerically delicate. Same mAP as CIoU in the benchmark below. |
| `iou_alpha: α` ([Alpha-IoU](https://arxiv.org/abs/2110.13675)) | Raises IoU and the chosen loss's penalty to the power α: `1 - IoU^α + penalty^α`. The paper recommends α = 3 (2–3). | With α > 1, boxes that already overlap well get more loss and gradient, which improves AP at strict IoU thresholds (AP75–AP95). The paper reports larger gains on small datasets and with noisy box labels. | Weaker gradients for poorly overlapping boxes, so early training can be slower. That matters most with a short warmup. It can lower mAP@.5 slightly, and a very large α (the paper tested up to 10) does worse than the baseline. Untested in this fork's benchmark. |
| `iou_focal: γ` ([Focal-EIoU](https://arxiv.org/abs/2101.08158)) | Weights each box's loss by `IoU^γ` (detached) and divides by the sum of the weights in the batch (paper Eq. 11). The paper uses γ = 0.5 with `eiou`. | Poorly matched boxes produce large gradients that can dominate. Focal weighting moves the emphasis to well-matched boxes, giving tighter boxes. | The weighting is monotonic: the worst boxes always get the least weight, even early in training when most boxes are poor. OTA assignment already favours good matches, so the gain may be smaller here. Untested in this fork's benchmark. |
| `shape` ([Shape-IoU](https://arxiv.org/abs/2312.17663)) | `1 - IoU + (hh·Δx² + ww·Δy²) / c² + Ω / 2`, with the SIoU shape cost Ω (θ = 4) weighted the same way. The weights `ww = 2·w_gt^s / (w_gt^s + h_gt^s)` and `hh` (the same with `h_gt` on top) come from the target's shape, with `s = shape_scale`. | Weights the centre-offset and size errors by the target's own shape, so a thin box is penalised more along its short side, where the same offset costs more IoU. | With the official default `shape_scale: 0` both weights are 1, and it reduces to DIoU plus the shape cost. The paper doesn't state a scale per dataset. Same mAP as CIoU in the benchmark below, at scale 0. |
| `inner_ratio: r` ([Inner-IoU](https://arxiv.org/abs/2311.02877)) | Replaces the IoU term of the chosen loss with the IoU of auxiliary boxes that keep each box's centre and scale its width and height by `r`: `L + IoU - IoU_inner`. Penalties are computed on the real boxes. The paper range is 0.5–1.5. | `r < 1` gives steeper gradients for boxes that already overlap well. `r > 1` widens the range where low-IoU and small boxes still get useful gradients. The paper reports +0.7 mAP@.5:.95 for YOLOv7-tiny on VOC at r = 0.7. | One more setting, and the best `r` depends on the dataset. `r = 1.2` gave the only consistent mAP gain in the benchmark below, and it is small (+0.003). |
| `wiou1` ([Wise-IoU](https://arxiv.org/abs/2301.10051)) | `R · (1 - IoU)`, with `R = exp(ρ² / (W_g² + H_g²))`. The enclosing-box size `W_g`, `H_g` is detached, so it doesn't fight convergence. | A stronger pull for predictions far from their target. Stateless, with no extra settings. | No focusing. R also amplifies the loss of low-quality and mislabelled boxes. |
| `wiou2` | v1 times `((1 - IoU) / running mean of (1 - IoU)) ** 0.5`. | Monotonic focusing on hard boxes. Normalising by the running mean keeps the gradient scale stable as training improves. | Stateful: depends on the running mean, whose horizon is `wiou_t`. Mislabelled boxes are the hardest of all, so they get the most weight. |
| `wiou3` | v1 times a non-monotonic weight of the outlier degree β (the box's `1 - IoU` over the running mean): `β / (δ · α_w^(β - δ))` with α_w = 1.9, δ = 3. | Boxes of average quality get the most weight, while very good and very bad (probably mislabelled) boxes get less, so it suits noisy labels. The paper reports YOLOv7-w6 AP75 rising from 53.03 to 54.50 on a 20-class COCO subset. | Stateful like v2, and sensitive to `wiou_t` and the schedule length. Scored 0.004 mAP@.5:.95 below CIoU in the benchmark below. |
| `nwd_weight` ([NWD](https://arxiv.org/abs/2110.13389)) | Treats each box as a 2D Gaussian and blends `1 - exp(-W₂ / C)` into the box loss and the objectness target, where W₂ is the Wasserstein distance between the two Gaussians. `C` is in pixels. | Smooth and non-zero even when boxes don't overlap, and much less sensitive to pixel offsets on tiny boxes. The paper reports +6.7 AP for Faster R-CNN on a tiny-object dataset (mean object size 12.8 px). In the benchmark below it raised recall of 16–32 px objects from 0.177 to 0.196. | Less sensitive to exact localisation, so boxes are slightly looser and mAP@.5:.95 can drop a little. The result depends on `C`. |
| `nwd_assign` (NWD) | Blends NWD into the IoU part of the OTA cost that ranks candidate predictions for each target. The number of positives per target (dynamic k) stays IoU-based. | Small objects get better-ranked positive samples. The paper counts 1.05 positives per ground-truth box with NWD against 0.72 with IoU. In the second benchmark it gave most of the small-object recall gain, about twice as much as NWD in the loss alone. | OTA losses only (no effect with `loss_ota: 0`). Same localisation trade-off as NWD in the loss. |

**Benchmark 1 ([#19](https://github.com/TimeKeeper247/yolov7-improve/issues/19)).** yolov7-tiny was fine-tuned from the COCO weights for 15 epochs at 640, on a multi-class dataset made mostly of small objects. Each variant was trained twice, and the two CIoU runs differed by 0.0007 mAP@.5:.95. GIoU, DIoU, EIoU, SIoU, Alpha-IoU and Focal weighting were not part of this benchmark.

| Variant | mAP@.5:.95 (mean of 2) | Recall at conf 0.25, objects 16–32 px | Recall at conf 0.25, all sizes |
| :-- | :-- | :-- | :-- |
| `ciou` | **0.190** | 0.177 | 0.397 |
| `wiou3` | 0.186 | 0.179 | 0.399 |
| `wiou3` + `nwd_weight: 0.15` | 0.187 | **0.196** | 0.408 |
| `wiou3` + `nwd_weight: 0.15` + `nwd_assign: 0.15` | 0.187 | 0.195 | **0.413** |

**Benchmark 2.** The same dataset and schedule, on a stronger baseline: `--image-weights`, `cls_pw: 1.4` and a 1300-batch warmup. Each variant changes one setting and was trained twice. The two CIoU runs differed by 0.002 mAP@.5:.95. Recall and false positives are at conf 0.25.

| Variant | mAP@.5:.95 (mean of 2) | Recall, objects 16–32 px | Recall, all sizes | False positives |
| :-- | :-- | :-- | :-- | :-- |
| `ciou` | 0.200 | 0.225 | 0.439 | 2885 |
| `ciou` + `nwd_weight: 0.15` | 0.2015 | 0.233 | 0.447 | 3018 |
| `ciou` + `nwd_weight: 0.15` + `nwd_assign: 0.15` | 0.201 | **0.247** | 0.454 | 3212 |
| `ciou` + `inner_ratio: 0.8` | 0.2015 | 0.230 | 0.450 | 3070 |
| `ciou` + `inner_ratio: 1.2` | **0.203** | 0.232 | 0.449 | 3022 |
| `ciou` + `nwd_weight: 0.15` + `nwd_assign: 0.15` + `inner_ratio: 1.2` | 0.201 | **0.247** | **0.455** | 3146 |
| `shape` (`shape_scale: 0`) | 0.2005 | 0.226 | 0.445 | 2958 |
| `eiou` | 0.2015 | 0.222 | 0.433 | **2728** |
| `siou` | 0.2005 | 0.235 | 0.448 | 2930 |

- No option moved mAP@.5:.95 by more than 0.003. `inner_ratio: 1.2` was the only gain seen in both runs, and it did not hold when combined with NWD, so treat it as noise.
- NWD in the loss and the assignment raised recall in both runs, with 5.5% fewer missed objects and 11% more false positives.

Which to try:
- **Default:** start with `ciou`.
- **Small objects at a fixed confidence threshold:** try `nwd_weight: 0.15` and `nwd_assign: 0.15`, then re-tune the threshold for the extra false positives. `inner_ratio` above 1 is the other small-object option.
- **Strict localisation (AP75 and above):** try `iou_alpha: 3`, or `box_iou: eiou` with `iou_focal: 0.5`.
- **Noisy box labels:** try `wiou3`.

These were short fine-tunes, so the ranking can differ in long or from-scratch training.

### Classification loss options

The classification loss on the assigned predictions is chosen in the hyp file and applies to OTA, plain `ComputeLoss` and the P6 auxiliary-head loss. It only runs when the dataset has more than one class. Every shipped hyp file uses upstream's BCE, and with these values training is bit-identical to upstream:

```yaml
cls_loss: bce     # bce, qfl or vfl (or the index 0-2, which --evolve uses)
cls_gamma: 2.0    # qfl beta / vfl gamma, >= 0
vfl_alpha: 0.75   # vfl weight of the non-assigned class scores, > 0
```

| Option | Loss | Notes |
| :-- | :-- | :-- |
| `bce` (default) | BCE with target 1 for the assigned class and 0 for the others. | Upstream behaviour. |
| `qfl` ([Quality Focal Loss, GFL](https://arxiv.org/abs/2006.04388)) | BCE against a soft target, times `\|target - p\| ** cls_gamma`. The assigned class's target is the detached box quality, the same value the objectness target uses (IoU, or IoU blended with NWD). | Ties the class score to localisation quality. |
| `vfl` ([Varifocal Loss](https://arxiv.org/abs/2008.13367)) | The same soft target. The assigned class's BCE is weighted by its target, and the other classes' BCE by `vfl_alpha * p ** cls_gamma`. | Down-weights easy negatives only. |

- Both keep the BCE `pos_weight` (`cls_pw`, `cls_balance`) and label smoothing, which maps the target `q` to `cn + (cp - cn) * q`.
- `fl_gamma` applies to objectness only when `cls_loss` is `qfl` or `vfl`.
- At the same `cls` gain, QFL and VFL give a much smaller loss than BCE (about 8× and 4× smaller at the start of training), so raise `cls` when using them.
- YOLOv7's detection score is objectness × class score, and objectness already learns IoU. QFL and VFL were designed for detectors without an objectness branch.

**Benchmark ([#15](https://github.com/TimeKeeper247/yolov7-improve/issues/15)).** Same setup as the box-loss benchmark, one run per variant. Run-to-run noise is about 0.005 mAP@.5:.95.

| Variant | mAP@.5 | mAP@.5:.95 |
| :-- | :-- | :-- |
| `bce`, `cls: 0.5` | **0.297** | **0.191** |
| `qfl`, `cls: 0.5` | 0.196 | 0.133 |
| `qfl`, `cls: 2.0` | 0.259 | 0.171 |
| `vfl`, `cls: 0.5` | 0.198 | 0.134 |
| `vfl`, `cls: 2.0` | 0.264 | 0.174 |

QFL and VFL trained stably but stayed below BCE, even with a 4× `cls` gain. Keep `bce` when fine-tuning from the COCO weights, whose class head was trained with BCE. Long or from-scratch training was not tested.

### Crop training

`--train-crop C` trains on C × C crops cut from images loaded at `--img-size`, the deploy size (the load scale). Objects keep their deploy size in pixels, while each training step processes only C × C pixels. Validation and autoanchor still use whole images at `--img-size`, and the trained model runs on full frames at the deploy size, because YOLO is fully convolutional. Training on whole images shrunk to C would halve the object sizes instead.

```sh
uv run python train.py --img-size 1280 1280 --train-crop 640 ...
```

- C must be a multiple of the model's largest stride (32 for P5, 64 for P6) and at most `--img-size`. `--rect`, `--multi-scale` and `--quad` are refused. `train.py` and `train_aux.py` both support it.
- **Mosaic:** each of the four tiles is a window cut from its own image at load scale, placed independently around the random mosaic centre. Upstream's mosaic pins each image's corner to the centre, which at load scale would only ever show frame corners. Mixup also uses crop mosaics. The 9-image mosaic is not used in crop mode.
- **Without mosaic** (`mosaic` below 1, or the `close_mosaic` epochs), a sample is one C × C window.
- **Window placement:** with probability `1 - crop_random`, a window is placed on one labelled object, chosen uniformly, at a random position that keeps `crop_margin` pixels of context around it. The margin shrinks when the object and margin don't fit. All other windows, and every window on an image without labels, are placed uniformly at random, which keeps plain background in the training data.
- **Cut boxes** are clipped and kept by the same rule as mosaic: over 2 px wide and high, aspect ratio under 20, and more than `box_area_thr` of the uncut box's area still visible.
- Paste-in, HSV, flips and `random_perspective` (`scale`, `translate`, `rot90`, ...) apply as usual. The objectness gain is scaled to the C × C sample size.

Hyp keys, in every `data/hyp.scratch.*.yaml`:

```yaml
box_area_thr: 0.10  # min visible fraction of a cut box's area to keep its label, 0-1; applies to all training
crop_random: 0.2    # fraction of crop windows placed at random, 0-1; 1 = no object anchoring
crop_margin: 128    # context around the anchor object, in load-scale pixels
close_crop: 0       # final epochs trained on whole images at --img-size; 0 = off
```

Startup logs `train_crop: 640x640 crops of images loaded at 1280 (...)`, and `train_batch*.jpg` shows the crops. With `close_crop`, the switch epoch logs `close_crop: epoch N, ...` and saves `close_crop_batch*.jpg`.

**Choosing the settings:**

- **Margin:** a model trained on full frames was run on object crops with different margins. Objects kept 48% of their full-frame detections with no margin, 91% with 64 px, 93% with 128 px and 94% with 256 px. Small objects needed the most context. Margins proportional to the object size did worse than fixed pixel margins.
- **Large objects:** objects bigger than C are always cut. P6 anchors reach about 900 px, so P6 models need a larger crop (for example 960) or full-size training.
- **`close_crop`** needs the GPU memory of whole-image training at the same batch size. yolov7-w6 at 1280 with batch 8 does not fit in 11 GB.
- **Speed:** for yolov7-tiny a 640 training step takes about a third of the GPU time of a 1280 step. Images are still decoded at full size, so data loading can become the bottleneck: two crop runs sharing 12 CPU cores ran about 20% slower than one alone.

**Benchmark ([#8](https://github.com/TimeKeeper247/yolov7-improve/issues/8)).** yolov7-tiny fine-tuned from the COCO weights on a multi-class dataset of high-resolution frames with small objects, loaded and validated at 1280, batch 16, two runs per arm at roughly matched GPU time:

| Arm | Epochs | mAP@.5 | mAP@.5:.95 (runs) | Recall at conf 0.25 | GPU memory | Wall time |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| Whole images at 1280 | 10 | 0.527 | 0.313 (0.325, 0.301) | 0.615 | 10 GB | 28–34 min |
| `--train-crop 640` | 27 | **0.542** | **0.330** (0.336, 0.325) | **0.669** | 2.7 GB | 36–38 min |
| `--train-crop 640`, `close_crop: 1` | 24 + 1 | 0.537 | 0.322 (0.320, 0.324) | | 2.6 GB, 10 GB in the last epoch | 34–36 min |

Crop training found more objects at conf 0.25 in every object-size bucket, from under 16 px to over 96 px, in both runs. The crop runs took longer because both arms ran at once and shared the CPU for data loading. One final whole-image epoch cost as much as three crop epochs and did not help.

The same setup with `--image-weights` and `--cache-images`, re-evaluated on whole images at 1280:

| Arm | Runs | mAP@.5:.95 (sd) | Recall at conf 0.25 | Recall under 16 px |
| :-- | :-- | :-- | :-- | :-- |
| Whole images at 1280, `--image-weights` | 2 | 0.386 (0.006) | 0.676 | 0.47 |
| `--train-crop 640`, `--image-weights`, `crop_random: 0.4` | 2 | 0.391 (0.005) | 0.694 | 0.56 |
| `--train-crop 640`, `--image-weights`, `crop_random: 0.2` | 4 | **0.393** (0.004) | **0.693** | **0.57** |

- With image weights, crop training matched whole-image training on mAP and found more small objects, with a quarter of the GPU memory. Recall was equal or higher in every size bucket.
- `--cache-images` raised the speed of two concurrent crop runs from 2.4–2.9 to 3.0–3.4 it/s. The remaining limit is the CPU work of cutting and augmenting the crops.
- 2 of 12 crop runs without image weights diverged during warmup and did not recover. None of 16 runs with image weights did. A peak learning rate of 0.005 instead of 0.01 gave the same mAP (0.394) and is a safe choice if a run diverges.

## Evaluation

```shell
# face dataset (val split), using a trained checkpoint
uv run python test.py --data data/face_detection.yaml --weights runs/train/face-tiny/weights/best.pt \
    --img 640 --batch 32 --conf 0.001 --iou 0.65 --device 0 --task val --name face-tiny-val

# COCO val, official weights (add --save-json to run pycocotools)
uv run python test.py --data data/coco.yaml --img 640 --batch 32 --conf 0.001 --iou 0.65 --device 0 \
    --weights weights/yolov7.pt --name yolov7_640_val
```

It reports P, R, mAP@.5 and mAP@.5:.95, and writes plots (PR/F1 curves, confusion matrix) to
`runs/test/<name>/`. Other `--task` values:
- `speed` benchmarks latency.
- `study` sweeps image sizes.

`--v5-metric` uses YOLOv5's AP interpolation instead of the 101-point COCO one.

## Inference

```shell
uv run python detect.py --weights weights/yolov7.pt --conf 0.25 --img-size 640 --source inference/images --device 0
uv run python detect.py --weights runs/train/face-tiny/weights/best.pt --conf 0.25 --img-size 640 \
    --source /home/duvallonga/train_data/testing/face_detection/images/valid --device 0 --name face
```

`--source` accepts:
- an image or video file
- a directory or glob
- `0` for a webcam
- an RTSP/HTTP stream
- a `.txt` list of any of these

Results go to `runs/detect/<name>/`. `--save-txt` / `--save-conf` also write labels. The model is
TorchScript-traced by default, which writes `traced_model.pt` to the current directory; pass
`--no-trace` to skip that.

From Python, use torch.hub with the local repo:

```python
import torch
model = torch.hub.load(".", "custom", "weights/yolov7.pt", source="local")  # run from repo root
results = model("inference/images/zidane.jpg")
results.print()
```

<div align="center">
    <a href="./">
        <img src="./figure/horses_prediction.jpg" width="59%"/>
    </a>
</div>

## Export

Export deploy models, not training checkpoints. A P5 training checkpoint (`cfg/training`, IDetect head) is re-parameterized first: the head's implicit layers are folded into its output convolutions and the head becomes a plain Detect, as in `cfg/deploy`.

```shell
uv run python reparameterize.py --weights runs/train/exp/weights/best.pt --img-size 640 640 --img-size 736 1280
# -> runs/train/exp/weights/best_reparam.pt; prints max |training - deploy| per size, aborts above --tol
```

The deploy cfg is found from the checkpoint (`cfg/deploy/<same name>.yaml`); pass `--cfg` to override it. P6 models (IAuxDetect head) use the [re-parameterization notebook](tools/reparameterization.ipynb).

**Rectangular input.** The model, `reparameterize.py` and `export.py` work at any `--img-size H W` whose sides are multiples of the largest stride (32 for P5, 64 for P6). The detection grids are built from each feature map's own height and width. An exported model has a fixed input size unless it was exported with `--dynamic`, so export at the size you deploy, height first. Letterbox images to that (H, W) at inference time.

`export.py` writes TorchScript (`.torchscript.pt`), TorchScript-Lite (`.torchscript.ptl`), ONNX
(`.onnx`) and CoreML (`.mlmodel`) files next to the weights file.

```shell
# plain export (all formats)
uv run python export.py --weights weights/yolov7-tiny.pt --img-size 640 640

# ONNX with NMS built in, for onnxruntime
uv run python export.py --weights weights/yolov7-tiny.pt --grid --end2end --simplify \
    --topk-all 100 --iou-thres 0.65 --conf-thres 0.35 --img-size 640 640 --max-wh 640

# ONNX with the TensorRT EfficientNMS plugin (omit --max-wh); build the engine with trtexec
uv run python export.py --weights weights/yolov7-tiny.pt --grid --end2end --simplify \
    --topk-all 100 --iou-thres 0.65 --conf-thres 0.35 --img-size 640 640
/usr/src/tensorrt/bin/trtexec --onnx=weights/yolov7-tiny.onnx --saveEngine=yolov7-tiny-nms.trt --fp16
```

Other flags:
- `--dynamic` / `--dynamic-batch` make the ONNX axes dynamic.
- `--include-nms` appends the TensorRT NMS plugin through onnx-graphsurgeon.
- `--fp16` / `--int8` quantise the CoreML model only.

CoreML export only works without `--grid`. With `--grid`, the CoreML step fails, and export.py
reports the failure and writes the other formats anyway. Ignore the
`Failed to load _MLModelProxy` lines on Linux; that's coremltools' macOS-only runtime.

[`deploy/triton-inference-server/`](deploy/triton-inference-server/) has a gRPC client for
serving a `--grid --end2end --dynamic-batch` TensorRT engine on Triton.

Notebooks in [`tools/`](tools/) cover:
- [re-parameterization](tools/reparameterization.ipynb), which converts `cfg/training`
  checkpoints into `cfg/deploy` models
- ONNX, TensorRT and CoreML inference
- comparisons against YOLOv5

## Upstream reference

The rest of this README is kept from upstream for reference. The pose, mask, segmentation and u6
variants live on **upstream** branches and are not part of this fork.

### Upstream performance (MS COCO)

MS COCO

| Model | Test Size | AP<sup>test</sup> | AP<sub>50</sub><sup>test</sup> | AP<sub>75</sub><sup>test</sup> | batch 1 fps | batch 32 average time |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| [**YOLOv7**](https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7.pt) | 640 | **51.4%** | **69.7%** | **55.9%** | 161 *fps* | 2.8 *ms* |
| [**YOLOv7-X**](https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7x.pt) | 640 | **53.1%** | **71.2%** | **57.8%** | 114 *fps* | 4.3 *ms* |
|  |  |  |  |  |  |  |
| [**YOLOv7-W6**](https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-w6.pt) | 1280 | **54.9%** | **72.6%** | **60.1%** | 84 *fps* | 7.6 *ms* |
| [**YOLOv7-E6**](https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-e6.pt) | 1280 | **56.0%** | **73.5%** | **61.2%** | 56 *fps* | 12.3 *ms* |
| [**YOLOv7-D6**](https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-d6.pt) | 1280 | **56.6%** | **74.0%** | **61.8%** | 44 *fps* | 15.0 *ms* |
| [**YOLOv7-E6E**](https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-e6e.pt) | 1280 | **56.8%** | **74.4%** | **62.1%** | 36 *fps* | 18.7 *ms* |

### Pose estimation

[`code`](https://github.com/WongKinYiu/yolov7/tree/pose) [`yolov7-w6-pose.pt`](https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-w6-pose.pt)

See [keypoint.ipynb](https://github.com/WongKinYiu/yolov7/blob/main/tools/keypoint.ipynb).

<div align="center">
    <a href="./">
        <img src="./figure/pose.png" width="39%"/>
    </a>
</div>


### Instance segmentation (with NTU)

[`code`](https://github.com/WongKinYiu/yolov7/tree/mask) [`yolov7-mask.pt`](https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-mask.pt)

See [instance.ipynb](https://github.com/WongKinYiu/yolov7/blob/main/tools/instance.ipynb).

<div align="center">
    <a href="./">
        <img src="./figure/mask.png" width="59%"/>
    </a>
</div>

### Instance segmentation

[`code`](https://github.com/WongKinYiu/yolov7/tree/u7/seg) [`yolov7-seg.pt`](https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-seg.pt)

YOLOv7 for instance segmentation (YOLOR + YOLOv5 + YOLACT)

| Model | Test Size | AP<sup>box</sup> | AP<sub>50</sub><sup>box</sup> | AP<sub>75</sub><sup>box</sup> | AP<sup>mask</sup> | AP<sub>50</sub><sup>mask</sup> | AP<sub>75</sub><sup>mask</sup> |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **YOLOv7-seg** | 640 | **51.4%** | **69.4%** | **55.8%** | **41.5%** | **65.5%** | **43.7%** |

### Anchor free detection head

[`code`](https://github.com/WongKinYiu/yolov7/tree/u6) [`yolov7-u6.pt`](https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-u6.pt)

YOLOv7 with decoupled TAL head (YOLOR + YOLOv5 + YOLOv6)

| Model | Test Size | AP<sup>val</sup> | AP<sub>50</sub><sup>val</sup> | AP<sub>75</sub><sup>val</sup> |
| :-- | :-: | :-: | :-: | :-: |
| **YOLOv7-u6** | 640 | **52.6%** | **69.7%** | **57.3%** |


### Citation

```
@inproceedings{wang2023yolov7,
  title={{YOLOv7}: Trainable bag-of-freebies sets new state-of-the-art for real-time object detectors},
  author={Wang, Chien-Yao and Bochkovskiy, Alexey and Liao, Hong-Yuan Mark},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2023}
}
```

```
@article{wang2023designing,
  title={Designing Network Design Strategies Through Gradient Path Analysis},
  author={Wang, Chien-Yao and Liao, Hong-Yuan Mark and Yeh, I-Hau},
  journal={Journal of Information Science and Engineering},
  year={2023}
}
```


### Teaser

YOLOv7-semantic & YOLOv7-panoptic & YOLOv7-caption

<div align="center">
    <a href="./">
        <img src="./figure/tennis.jpg" width="24%"/>
    </a>
    <a href="./">
        <img src="./figure/tennis_semantic.jpg" width="24%"/>
    </a>
    <a href="./">
        <img src="./figure/tennis_panoptic.png" width="24%"/>
    </a>
    <a href="./">
        <img src="./figure/tennis_caption.png" width="24%"/>
    </a>
</div>

YOLOv7-semantic & YOLOv7-detection & YOLOv7-depth (with NTUT)

<div align="center">
    <a href="./">
        <img src="./figure/yolov7_city.jpg" width="80%"/>
    </a>
</div>

YOLOv7-3d-detection & YOLOv7-lidar & YOLOv7-road (with NTUT)

<div align="center">
    <a href="./">
        <img src="./figure/yolov7_3d.jpg" width="30%"/>
    </a>
    <a href="./">
        <img src="./figure/yolov7_lidar.jpg" width="30%"/>
    </a>
    <a href="./">
        <img src="./figure/yolov7_road.jpg" width="30%"/>
    </a>
</div>


### Acknowledgements

<details><summary> <b>Expand</b> </summary>

* [https://github.com/AlexeyAB/darknet](https://github.com/AlexeyAB/darknet)
* [https://github.com/WongKinYiu/yolor](https://github.com/WongKinYiu/yolor)
* [https://github.com/WongKinYiu/PyTorch_YOLOv4](https://github.com/WongKinYiu/PyTorch_YOLOv4)
* [https://github.com/WongKinYiu/ScaledYOLOv4](https://github.com/WongKinYiu/ScaledYOLOv4)
* [https://github.com/Megvii-BaseDetection/YOLOX](https://github.com/Megvii-BaseDetection/YOLOX)
* [https://github.com/ultralytics/yolov3](https://github.com/ultralytics/yolov3)
* [https://github.com/ultralytics/yolov5](https://github.com/ultralytics/yolov5)
* [https://github.com/DingXiaoH/RepVGG](https://github.com/DingXiaoH/RepVGG)
* [https://github.com/JUGGHM/OREPA_CVPR2022](https://github.com/JUGGHM/OREPA_CVPR2022)
* [https://github.com/TexasInstruments/edgeai-yolov5/tree/yolo-pose](https://github.com/TexasInstruments/edgeai-yolov5/tree/yolo-pose)

</details>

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
| Right-angle rotation augmentation | Random 90/180/270° rotation of training images. Unlike `degrees`, boxes stay tight because axis-aligned boxes map exactly onto axis-aligned boxes. Combined with `fliplr` it covers all 8 orientations. | hyp key `rot90: <probability>` (e.g. `0.75` in `data/hyp.scratch.tiny.yaml`) | [2026-11-30 · Right-angle rotation](CHANGELOG.md) |
| Explicit scale range | `scale` accepts `[gain_min, gain_max]` as well as upstream's scalar `s` (→ `1-s … 1.1+s`). | hyp key `scale: [0.75, 1.5]` | [2026-11-30 · Right-angle rotation](CHANGELOG.md) |
| Class-balanced cls loss | Per-class BCE `pos_weight = cls_pw * (n_max / n_c) ** power`, from training-label class counts, against strong class imbalance. Rare classes are upweighted and the most frequent class is left unchanged. Applies to every loss (OTA, non-OTA, P6 aux). | hyp key `cls_balance: <power>`: `0` off (default), `0.5` sqrt-damped, `1.0` full inverse frequency | [2026-12-01 · Class-balanced classification loss](CHANGELOG.md) |
| Wise-IoU box loss | [Wise-IoU](https://arxiv.org/abs/2301.10051) v1/v2/v3 replaces CIoU. v3's dynamic non-monotonic focusing down-weights low-quality (outlier) boxes and ordinary high-quality ones, so training focuses on average-quality boxes. Applies to OTA, non-OTA and P6 aux losses. | hyp keys `wiou: 0\|1\|2\|3` (0 = CIoU), `wiou_t: 0.3` (running-mean horizon, fraction of epochs) | [2026-12-01 · Wise-IoU and NWD](CHANGELOG.md) |
| NWD box loss | [Normalized Gaussian Wasserstein Distance](https://arxiv.org/abs/2110.13389) is blended with the IoU-based box loss and the objectness target. It gives smooth gradients for small or non-overlapping boxes, where IoU gives none. | hyp keys `nwd_weight: <0-1>` (e.g. `0.15` in `data/hyp.scratch.tiny.yaml`), `nwd_c: <px>` (0 = dataset mean object size) | [2026-12-01 · Wise-IoU and NWD](CHANGELOG.md) |
| NWD label assignment | NWD is blended into the OTA assignment cost so small objects get better-ranked positives. | hyp key `nwd_assign: <0-1>` (0 = off) | [2026-12-01 · Wise-IoU and NWD](CHANGELOG.md) |
| Explicit warmup length | Warmup is set by exactly one of `warmup_epochs` (passes over the data), `warmup_steps` (batch iterations) or `warmup_ratio` (fraction of all batches). There is no hidden 1000-iteration floor, as upstream has, which on small datasets stretches warmup over many epochs. Conflicting or missing keys fail at startup. | hyp keys `warmup_epochs: 3.0` (fractions ok, 0 disables), `warmup_steps: <n>`, `warmup_ratio: <0-1>`: set exactly one | [2026-12-03 · Exclusive warmup keys](CHANGELOG.md) |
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

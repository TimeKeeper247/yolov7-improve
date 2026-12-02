"""Dump visual crops and a CSV of detection errors on a dataset split, for label review.

Each prediction (after NMS) is greedily matched to ground truth at --match-iou and every
mismatch is classified as `confusion` (wrong class), `fp` (no GT) or `fn` (GT never matched).

Example:
    uv run python mine_errors.py --weights runs/train/exp/weights/best.pt \
        --data data/face_detection.yaml --device 1 --name check
"""

import argparse
import collections
import csv
import dataclasses
import re
from pathlib import Path

import cv2
import torch
import yaml
from tqdm import tqdm

from models import experimental
from utils import datasets, general, torch_utils

GT_COLOR = (0, 200, 0)  # BGR green
PRED_COLOR = (0, 0, 255)  # BGR red
CSV_COLUMNS = [
    "category",
    "image",
    "gt_class",
    "pred_class",
    "conf",
    "iou",
    "gt_x1",
    "gt_y1",
    "gt_x2",
    "gt_y2",
    "pred_x1",
    "pred_y1",
    "pred_x2",
    "pred_y2",
    "size_px",
    "crop",
]


@dataclasses.dataclass
class ErrorRow:
    """One error (confusion, fp or fn) in original-image pixels.

    Attributes:
        category: One of `confusion`, `fp`, `fn`.
        image: Path of the source image.
        gt_cls: Ground-truth class id, None for `fp`.
        pred_cls: Predicted class id, None for `fn`.
        conf: Prediction confidence, None for `fn`.
        iou: IoU of the matched pair, None unless the pair was matched.
        gt_box: GT box (x1, y1, x2, y2), None for `fp`.
        pred_box: Predicted box (x1, y1, x2, y2), None for `fn`.
        size_px: sqrt(w * h) of the GT box (the predicted box for `fp`).
        crop: Crop path relative to the output directory, empty if beyond the cap.
    """

    category: str
    image: str
    gt_cls: int | None
    pred_cls: int | None
    conf: float | None
    iou: float | None
    gt_box: tuple[float, ...] | None
    pred_box: tuple[float, ...] | None
    size_px: float
    crop: str = ""


def box_size(box: tuple[float, ...]) -> float:
    """Returns sqrt(w * h) of an (x1, y1, x2, y2) box."""
    return max((box[2] - box[0]) * (box[3] - box[1]), 0.0) ** 0.5


def match_image(
    image: str, pred: torch.Tensor, gt: torch.Tensor, match_iou: float
) -> tuple[list[ErrorRow], list[int]]:
    """Greedily matches predictions to ground truth of one image.

    Predictions are visited by descending confidence and each takes the still-unmatched GT
    (any class) with the highest IoU, provided it reaches `match_iou`.

    Args:
        image: Image path, copied into the rows.
        pred: Tensor (N, 6) of x1, y1, x2, y2, conf, cls in original pixels.
        gt: Tensor (M, 5) of cls, x1, y1, x2, y2 in original pixels.
        match_iou: Minimum IoU for a prediction to claim a GT box.

    Returns:
        A tuple (errors, tp_classes), where errors are the confusion / fp / fn rows and
        tp_classes lists the class id of every true positive.
    """
    errors: list[ErrorRow] = []
    tp_classes: list[int] = []
    pred = pred[pred[:, 4].argsort(descending=True)].cpu()
    gt = gt.cpu()
    ious = general.box_iou(pred[:, :4], gt[:, 1:]) if len(pred) and len(gt) else None
    matched = [False] * len(gt)
    for i, p in enumerate(pred.tolist()):
        pred_box = tuple(p[:4])
        pred_cls = int(p[5])
        best_j, best_iou = -1, 0.0
        if ious is not None:
            row = ious[i].clone()
            row[torch.tensor(matched, dtype=torch.bool)] = -1.0
            best_iou, best_j = (float(v) for v in row.max(0))
        if best_j < 0 or best_iou < match_iou:
            errors.append(
                ErrorRow(
                    "fp", image, None, pred_cls, p[4], None, None, pred_box, box_size(pred_box)
                )
            )
            continue
        best_j = int(best_j)
        matched[best_j] = True
        gt_cls = int(gt[best_j, 0])
        if gt_cls == pred_cls:
            tp_classes.append(gt_cls)
            continue
        gt_box = tuple(gt[best_j, 1:].tolist())
        errors.append(
            ErrorRow(
                "confusion",
                image,
                gt_cls,
                pred_cls,
                p[4],
                best_iou,
                gt_box,
                pred_box,
                box_size(gt_box),
            )
        )
    for j, g in enumerate(gt.tolist()):
        if not matched[j]:
            gt_box = tuple(g[1:])
            errors.append(
                ErrorRow("fn", image, int(g[0]), None, None, None, gt_box, None, box_size(gt_box))
            )
    return errors, tp_classes


def safe_name(name: str) -> str:
    """Returns `name` made safe for use as a directory or file name."""
    return re.sub(r"[^\w.-]+", "_", str(name))


def group_key(row: ErrorRow, names: dict[int, str]) -> str:
    """Returns the crop sub-directory of an error, e.g. `confusion/cat__as__dog`."""
    if row.category == "confusion":
        return f"confusion/{safe_name(names[row.gt_cls])}__as__{safe_name(names[row.pred_cls])}"
    cls = row.gt_cls if row.category == "fn" else row.pred_cls
    return f"{row.category}/{safe_name(names[cls])}"


def draw_crop(
    img, row: ErrorRow, names: dict[int, str], pad: float
):  # img: HxWx3 BGR ndarray; returns the crop
    """Crops `img` around the boxes of `row` plus a margin and draws them on the crop.

    Args:
        img: Original image (BGR).
        row: Error whose boxes are drawn: GT green, prediction red with its confidence.
        names: Class names.
        pad: Margin on each side as a fraction of the union box size.

    Returns:
        The annotated crop.
    """
    boxes = [b for b in (row.gt_box, row.pred_box) if b is not None]
    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes)
    y2 = max(b[3] for b in boxes)
    mx, my = pad * (x2 - x1), pad * (y2 - y1)
    h, w = img.shape[:2]
    cx1, cy1 = max(int(x1 - mx), 0), max(int(y1 - my), 0)
    cx2, cy2 = min(int(x2 + mx) + 1, w), min(int(y2 + my) + 1, h)
    crop = img[cy1:cy2, cx1:cx2].copy()
    for box, color, label in (
        (row.gt_box, GT_COLOR, names[row.gt_cls] if row.gt_cls is not None else ""),
        (
            row.pred_box,
            PRED_COLOR,
            f"{names[row.pred_cls]} {row.conf:.2f}" if row.pred_cls is not None else "",
        ),
    ):
        if box is None:
            continue
        p1 = (round(box[0] - cx1), round(box[1] - cy1))
        p2 = (round(box[2] - cx1), round(box[3] - cy1))
        cv2.rectangle(crop, p1, p2, color, 2)
        cv2.putText(
            crop, label, (p1[0], max(p1[1] - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1
        )
    return crop


def write_crops(
    rows: list[ErrorRow], out_dir: Path, names: dict[int, str], pad: float, max_per_group: int
) -> None:
    """Writes up to `max_per_group` crops per group and records each crop path in its row.

    Groups are sorted by confidence descending (`fn`: GT size ascending) before the cap applies.
    """
    groups: dict[str, list[ErrorRow]] = collections.defaultdict(list)
    for row in rows:
        groups[group_key(row, names)].append(row)
    for key, group in tqdm(groups.items(), desc="crops"):
        if key.startswith("fn/"):
            group.sort(key=lambda r: r.size_px)
        else:
            group.sort(key=lambda r: -r.conf)
        (out_dir / key).mkdir(parents=True, exist_ok=True)
        for rank, row in enumerate(group[:max_per_group], start=1):
            img = cv2.imread(row.image)
            if img is None:
                print(f"WARNING: cannot read {row.image}, no crop written")
                continue
            crop = draw_crop(img, row, names, pad)
            conf = row.conf if row.conf is not None else 0.0
            rel = Path(key) / f"{rank:04d}_{Path(row.image).stem}_{conf:.2f}.jpg"
            cv2.imwrite(str(out_dir / rel), crop)
            row.crop = rel.as_posix()


def write_csv(rows: list[ErrorRow], names: dict[int, str], path: Path) -> None:
    """Writes every error row (not only those with a crop) to `path`."""

    def fmt(v: float | None, spec: str) -> str:
        return "" if v is None else format(v, spec)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_COLUMNS)
        for r in rows:
            gt = [fmt(v, ".1f") for v in (r.gt_box or (None,) * 4)]
            pr = [fmt(v, ".1f") for v in (r.pred_box or (None,) * 4)]
            writer.writerow(
                [
                    r.category,
                    r.image,
                    "" if r.gt_cls is None else names[r.gt_cls],
                    "" if r.pred_cls is None else names[r.pred_cls],
                    fmt(r.conf, ".4f"),
                    fmt(r.iou, ".4f"),
                    *gt,
                    *pr,
                    f"{r.size_px:.1f}",
                    r.crop,
                ]
            )


def build_summary(
    rows: list[ErrorRow],
    gt_per_class: collections.Counter,
    tp_per_class: collections.Counter,
    names: dict[int, str],
) -> str:
    """Returns the summary text: totals, invariant check, per-class table, top confusions."""
    n_gt = sum(gt_per_class.values())
    n_tp = sum(tp_per_class.values())
    n_conf = sum(r.category == "confusion" for r in rows)
    n_fn = sum(r.category == "fn" for r in rows)
    n_fp = sum(r.category == "fp" for r in rows)
    ok = "OK" if n_tp + n_conf + n_fn == n_gt else "FAIL"
    lines = [
        f"GT {n_gt}  TP {n_tp}  confusion {n_conf}  fn {n_fn}  fp {n_fp}",
        f"invariant TP + confusion + fn == GT: {ok} ({n_tp + n_conf + n_fn} vs {n_gt})",
        "",
        f"{'class':>20}{'gt':>8}{'tp':>8}{'fn':>8}{'conf_out':>10}{'fp':>8}",
    ]
    per_class = collections.defaultdict(collections.Counter)
    for r in rows:
        if r.category == "fp":
            per_class[r.pred_cls]["fp"] += 1
        else:
            per_class[r.gt_cls][r.category] += 1
    for c in sorted(set(gt_per_class) | set(per_class) | set(tp_per_class)):
        pc = per_class[c]
        lines.append(
            f"{names[c]:>20}{gt_per_class[c]:>8}{tp_per_class[c]:>8}{pc['fn']:>8}"
            f"{pc['confusion']:>10}{pc['fp']:>8}"
        )
    pairs = collections.Counter(
        (names[r.gt_cls], names[r.pred_cls]) for r in rows if r.category == "confusion"
    )
    lines += ["", "top confusion pairs (gt -> pred):"]
    lines += [f"{n:>8}  {g} -> {p}" for (g, p), n in pairs.most_common(15)]
    return "\n".join(lines)


def collect_errors(
    model, dataloader, device, args
) -> tuple[list[ErrorRow], collections.Counter, collections.Counter]:
    """Runs the model over `dataloader` and matches predictions to GT in original pixels.

    Returns:
        A tuple (rows, gt_per_class, tp_per_class).
    """
    rows: list[ErrorRow] = []
    gt_per_class: collections.Counter = collections.Counter()
    tp_per_class: collections.Counter = collections.Counter()
    half = next(model.parameters()).dtype == torch.float16
    for img, targets, paths, shapes in tqdm(dataloader, desc="mining"):
        img = (img.to(device, non_blocking=True).half() if half else img.to(device).float()) / 255.0
        targets = targets.to(device)
        _, _, height, width = img.shape
        with torch.no_grad():
            out = model(img)[0]
            out = general.non_max_suppression(
                out, conf_thres=args.conf_thres, iou_thres=args.iou_thres
            )
        targets[:, 2:] *= torch.tensor([width, height, width, height], device=device)  # to pixels
        for si, pred in enumerate(out):
            labels = targets[targets[:, 0] == si, 1:]
            pred = pred.float().clone()
            tbox = general.xywh2xyxy(labels[:, 1:5])
            # Both go from the letterboxed network input back to the original image pixels.
            if len(pred):
                general.scale_coords(img[si].shape[1:], pred[:, :4], shapes[si][0], shapes[si][1])
            general.scale_coords(img[si].shape[1:], tbox, shapes[si][0], shapes[si][1])
            gt = torch.cat((labels[:, 0:1], tbox), 1)
            errors, tp_classes = match_image(str(paths[si]), pred, gt, args.match_iou)
            rows += errors
            tp_per_class.update(tp_classes)
            gt_per_class.update(int(c) for c in gt[:, 0].tolist())
    return rows, gt_per_class, tp_per_class


def parse_args() -> argparse.Namespace:
    """Parses the command line."""
    parser = argparse.ArgumentParser(prog="mine_errors.py", description=__doc__.split("\n")[0])
    parser.add_argument("--weights", required=True, help="model.pt path")
    parser.add_argument("--data", default="data/coco.yaml", help="dataset yaml")
    parser.add_argument("--task", default="val", choices=("val", "train", "test"))
    parser.add_argument("--img-size", type=int, default=640, help="inference size (pixels)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--conf-thres", type=float, default=0.25)
    parser.add_argument("--iou-thres", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--match-iou", type=float, default=0.5, help="pred-to-GT matching IoU")
    parser.add_argument(
        "--pad", type=float, default=0.25, help="crop margin as fraction of box size"
    )
    parser.add_argument("--max-per-group", type=int, default=200, help="max crops per group")
    parser.add_argument("--device", default="", help="cuda device, i.e. 0 or cpu")
    parser.add_argument("--project", default="runs/mine")
    parser.add_argument("--name", default="exp")
    parser.add_argument("--exist-ok", action="store_true")
    parser.add_argument("--half", action="store_true", help="FP16 inference (CUDA only)")
    return parser.parse_args()


def main() -> None:
    """Mines errors on one dataset split and writes crops, errors.csv and summary.txt."""
    args = parse_args()
    out_dir = Path(general.increment_path(Path(args.project) / args.name, exist_ok=args.exist_ok))
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch_utils.select_device(args.device, batch_size=args.batch_size)
    model = experimental.attempt_load(args.weights, map_location=device)
    stride = max(int(model.stride.max()), 32)
    imgsz = general.check_img_size(args.img_size, s=stride)
    if args.half and device.type != "cpu":
        model.half()
    model.eval()
    if device.type != "cpu":
        model(torch.zeros(1, 3, imgsz, imgsz).to(device).type_as(next(model.parameters())))

    with open(general.check_file(args.data), encoding="utf-8") as f:
        data = yaml.safe_load(f)
    general.check_dataset(data)
    if args.task not in data:
        raise ValueError(f"Task {args.task!r} not in {args.data}: keys are {sorted(data)}")
    names = dict(enumerate(model.names if hasattr(model, "names") else data["names"]))
    # create_dataloader only reads opt.single_cls
    loader_opt = argparse.Namespace(single_cls=False)
    dataloader = datasets.create_dataloader(
        data[args.task],
        imgsz,
        args.batch_size,
        stride,
        loader_opt,
        pad=0.5,
        rect=True,
        prefix=f"{args.task}: ",
    )[0]

    rows, gt_per_class, tp_per_class = collect_errors(model, dataloader, device, args)
    write_crops(rows, out_dir, names, args.pad, args.max_per_group)
    write_csv(rows, names, out_dir / "errors.csv")
    summary = build_summary(rows, gt_per_class, tp_per_class, names)
    (out_dir / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(f"\n{summary}\n\nResults saved to {out_dir}")


if __name__ == "__main__":
    main()

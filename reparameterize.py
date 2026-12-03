"""Reparameterize a P5 training checkpoint (IDetect head) into its deploy model (Detect head).

The deploy model is what export.py and TensorRT builders (e.g. tensorrtx) expect: the YOLOR
implicit layers of the IDetect head (ImplicitA before each output conv, ImplicitM after it) are
folded into the output convolutions, and the head becomes a plain Detect. All other weights,
including the anchors, are copied unchanged. Conv+BN fusion is left to attempt_load at load time.

Supported: yolov7-tiny, yolov7, yolov7x (training cfgs with an IDetect head). P6 models with an
IAuxDetect head are converted with tools/reparameterization.ipynb.

The output checkpoint holds only 'model' (FP16), 'optimizer': None, 'training_results': None and
'epoch': -1, so loaders that prefer 'ema' read the reparameterized model.

Before saving, the script runs the training and deploy models on the same random input at every
--img-size given and prints the largest absolute difference of the decoded predictions; a
difference above --tol aborts without saving.

Usage:
    python reparameterize.py --weights runs/train/exp/weights/best.pt
    python reparameterize.py --weights best.pt --cfg cfg/deploy/yolov7-tiny.yaml \
        --img-size 640 640 --img-size 736 1280
"""

import argparse
from copy import deepcopy
from pathlib import Path

import torch

from models import yolo
from utils import torch_utils


def deploy_cfg_for(train_cfg: str) -> Path:
    """Returns cfg/deploy/<name>.yaml for a training model yaml path (same file name)."""
    cfg = Path("cfg/deploy") / Path(train_cfg).name
    if not cfg.exists():
        raise FileNotFoundError(f"no deploy cfg {cfg} for training cfg {train_cfg}; pass --cfg")
    return cfg


def fold_idetect(src: yolo.IDetect, dst: yolo.Detect) -> None:
    """Writes src's output convs with ImplicitA/ImplicitM folded in into dst's output convs.

    IDetect computes conv(x + a) * m = (W * m) x + (b + W a) * m per output channel.
    """
    with torch.no_grad():
        for conv_src, ia, im, conv_dst in zip(src.m, src.ia, src.im, dst.m):
            w, b = conv_src.weight.float(), conv_src.bias.float()  # (co, ci, 1, 1), (co,)
            a = ia.implicit.float().view(1, -1, 1, 1)  # (1, ci, 1, 1)
            m = im.implicit.float().view(-1)  # (co,)
            conv_dst.weight.copy_(w * m.view(-1, 1, 1, 1))
            conv_dst.bias.copy_((b + (w * a).sum((1, 2, 3))) * m)


def reparameterize(train_model: yolo.Model, cfg: Path) -> yolo.Model:
    """Returns the deploy model for train_model (float32, eval mode, on train_model's device)."""
    head = train_model.model[-1]
    if type(head) is not yolo.IDetect:
        raise ValueError(f"head is {type(head).__name__}, expected IDetect (P5 training model)")
    device = next(train_model.parameters()).device
    model = yolo.Model(str(cfg), ch=3, nc=train_model.nc).to(device)
    if type(model.model[-1]) is not yolo.Detect or len(model.model) != len(train_model.model):
        raise ValueError(f"{cfg} does not match the training model (layers or head type differ)")

    src, dst = train_model.float().state_dict(), model.state_dict()
    model.load_state_dict({k: v for k, v in src.items() if k in dst and v.shape == dst[k].shape})
    fold_idetect(head, model.model[-1])
    model.names = train_model.names
    model.nc = train_model.nc
    return model.eval()


def max_output_diff(a: yolo.Model, b: yolo.Model, img_size: tuple[int, int]) -> float:
    """Returns the largest absolute difference of the decoded predictions at (height, width)."""
    device = next(a.parameters()).device
    x = torch.rand(1, 3, *img_size, device=device)
    with torch.no_grad():
        return (a(x)[0] - b(x)[0]).abs().max().item()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--weights", required=True, help="training checkpoint (.pt)")
    parser.add_argument("--cfg", default="", help="deploy model yaml (default: from checkpoint)")
    parser.add_argument("--out", default="", help="output .pt (default: <weights stem>_reparam.pt)")
    parser.add_argument(
        "--img-size",
        nargs=2,
        type=int,
        action="append",
        metavar=("H", "W"),
        help="check size(s), height width (default: 640 640)",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=1e-2,
        help="largest allowed output difference in pixels/probabilities",
    )
    parser.add_argument("--device", default="cpu", help="cuda device, i.e. 0 or cpu")
    opt = parser.parse_args()

    device = torch_utils.select_device(opt.device, batch_size=1)
    weights = Path(opt.weights)
    ckpt = torch.load(weights, map_location=device, weights_only=False)
    train_model = (ckpt.get("ema") or ckpt["model"]).float().eval()
    cfg = Path(opt.cfg) if opt.cfg else deploy_cfg_for(train_model.yaml_file)
    model = reparameterize(train_model, cfg)

    for size in opt.img_size or [[640, 640]]:
        diff = max_output_diff(train_model, model, tuple(size))
        print(f"check {size[0]}x{size[1]}: max |training - deploy| = {diff:.2e}")
        if diff > opt.tol:
            raise SystemExit(f"output difference {diff:.2e} > --tol {opt.tol}; nothing saved")

    out = Path(opt.out) if opt.out else weights.with_name(f"{weights.stem}_reparam.pt")
    torch.save(
        {"model": deepcopy(model).half(), "optimizer": None, "training_results": None, "epoch": -1},
        out,
    )
    print(f"saved {out} ({cfg}, nc={model.nc}, head {type(model.model[-1]).__name__})")


if __name__ == "__main__":
    main()

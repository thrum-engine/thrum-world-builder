"""A face without its light: the colour the skin itself has, in every sharp picture of a person.

OpenDelight (Han and others, SIGGRAPH 2026, code and weights GPL-3.0) learned from faces recorded in a light stage what a face looks like when neither
light, shadow nor shine lies on it. It knows faces only, upright in a square with everything else black. The sculpt says where the face lies in each
picture, so no face finder is needed. Afterwards photograph divided by colour is shading and shine alone, with the freckles gone.

    python -m thrum_pipeline.sculpt.joint.delight crops workspace/joint/ciara2 --tag v8 --pictures workspace/studies/pictures/ciara
    python -m thrum_pipeline.sculpt.joint.delight run workspace/joint/ciara2        on a machine with a GPU, ten seconds
    python -m thrum_pipeline.sculpt.joint.delight rent workspace/joint/ciara2       the same on the rented machine (see `pod.py`)

Reads and writes `maps/delight_in.npz` and `maps/delight.npz`.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

CODE, COMMIT = "https://github.com/yxuhan/OpenDelight", "main"
WEIGHTS = "1bCIKOGNlKcGgObg5AeErUHkRTMuv0HHZ"  # the authors' file on Google Drive: base_delight_network.pth and unet_enhancer.pth in a tar, 478 MB
SIZE, FINE = 2048, 1024  # pixels a side of a crop; and of the colour that comes back. At 2048 the second network, trained smaller, loses freckles
VIEWS = ("front", "front_west", "front_east", "west", "east")


def square(eyes: np.ndarray, mouth: np.ndarray, size: int, border: float = 0.85) -> np.ndarray:
    """The turn, place and size at which the network saw faces, from the two eyes and the two corners of the mouth, the picture's left ones first."""
    eye, down = eyes[1] - eyes[0], mouth.mean(0) - eyes.mean(0)
    a = eye - np.flipud(down) * [-1, 1]
    a = a / np.hypot(*a) * max(np.hypot(*eye) * 2.0, np.hypot(*down) * 1.8) * border
    b, c = np.flipud(a) * [-1, 1], eyes.mean(0) + down * 0.1
    return cv2.getPerspectiveTransform(np.float32([c - a - b, c - a + b, c + a + b, c + a - b]), np.float32([[0, 0], [0, size], [size, size], [size, 0]]))


def crops(ws: Path, tag: str, pictures: Path, log=print) -> None:
    """Cut every face picture for the network. A face is what the sculpt says it is, minus the hair that hangs over it."""
    from .detail import Fine
    from .marks import skin_of
    from .model import Skin
    from .wrap import Places, sources

    Image.MAX_IMAGE_PIXELS = None
    skin = Skin()
    fine = Fine(skin)
    x = np.load(next(p for p in (ws / tag / "refined_rest.npy", ws / tag / "detail_rest.npy") if p.is_file())).astype(np.float64)
    where, g = Places(ws, tag, skin, fine, x), lambda k: np.clip(fine.P @ np.asarray(skin.groups[k], float), 0, 1)
    shown = np.clip(fine.P @ skin.cavity.astype(float), 0, 1) < 0.3
    face = (g("hockey_mask") > 0.5) | (g("forehead_region") > 0.3)
    eyes, lips = [g(f"{s}_orbital_region") > 0.5 for s in ("left", "right")], (g("upper_lip") > 0.5) | (g("lower_lip") > 0.5)
    disk, out = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2), {}
    for e in sources(pictures):
        if not e["name"].startswith("face") and e["name"] not in [f"bald_{v}" for v in VIEWS]:
            continue
        at, seen = where.of(e)
        rgb = np.asarray(Image.open(e["file"]).convert("RGB"))
        h, w = rgb.shape[:2]
        p = at * [w, h]
        two = np.array(sorted((p[k & shown].mean(0) for k in eyes), key=lambda q: q[0]))
        m = p[lips & shown]
        m = m[np.argsort(m[:, 0])]
        H = square(two, np.stack([m[:20].mean(0), m[-20:].mean(0)]), SIZE)
        k = 1 / np.sqrt(abs(np.linalg.det(H[:2, :2])))  # pixels of the picture to one of the crop
        crop = cv2.warpPerspective(cv2.GaussianBlur(rgb, (0, 0), 0.45 * k) if k > 1 else rgb, H, (SIZE, SIZE), flags=cv2.INTER_CUBIC)
        q = np.rint(cv2.perspectiveTransform(p[face & (seen > 0.03)][None].astype(np.float32), H.astype(np.float32))[0] * 512 / SIZE).astype(int)
        q = q[((q >= 0) & (q < 512)).all(1)]
        mask = np.zeros((512, 512), np.uint8)
        mask[q[:, 1], q[:, 0]] = 1
        mask = cv2.erode(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, disk(30)), disk(3))
        if e["hair"]:
            on = cv2.resize(cv2.warpPerspective(skin_of(rgb, 0.054).astype(np.uint8), H, (SIZE, SIZE)), (512, 512), interpolation=cv2.INTER_AREA)
            mask &= cv2.morphologyEx(on, cv2.MORPH_CLOSE, disk(26))  # eyes, brows and lips are not skin to `skin_of`, but they belong in
        mask = (cv2.resize(mask.astype(np.float32), (SIZE, SIZE)) > 0.5) & (crop.min(2) < 246)
        out |= {f"{e['name']}_rgb": crop, f"{e['name']}_mask": mask, f"{e['name']}_H": H}
        log(f"[delight] {e['name']}: one pixel of the crop is {k:.2f} of the picture's")
    np.savez_compressed(ws / "maps" / "delight_in.npz", **out)


def fetch(folder: Path) -> Path:
    """The authors' code and weights, on the machine that computes."""
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "code").is_dir():
        subprocess.run(["git", "clone", "-q", "--depth", "1", CODE, str(folder / "code")], check=True)
    if not list(folder.glob("weights/**/unet_enhancer.pth")):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", "gdown", "timm", "kornia", "pyyaml", "pathspec", "tensorboard"], check=True)
        subprocess.run([sys.executable, "-m", "gdown", "-q", WEIGHTS, "-O", str(folder / "w.tar")], check=True)
        (folder / "weights").mkdir(exist_ok=True)
        subprocess.run(["tar", "xf", str(folder / "w.tar"), "-C", str(folder / "weights")], check=True)
    return folder


def run(ws: Path, folder: Path = Path("/root/opendelight"), log=print) -> None:
    import torch
    import yaml

    fetch(folder)
    sys.path.insert(0, str(folder / "code"))
    import encoder.mae_mix_encoder as E

    E.load_part_mae_model = lambda path, model: model  # the weights below hold this part as well
    from model.delight_base_net import DelightBaseModel
    from model.detail_enhance_unet import UNet_Enhancer

    cfg, dev = yaml.safe_load((folder / "code/config/delight_base_network.yaml").read_text()), "cuda"
    read = lambda name: torch.load(next(folder.glob(f"weights/**/{name}")), map_location=dev, weights_only=True)
    base = DelightBaseModel(enc_cfg=cfg["encoder"], dec_cfg=cfg["decoder"], device=dev).to(dev)
    base.load_state_dict(read("base_delight_network.pth"))
    fine = UNet_Enhancer(n_channels=6, n_classes=3, output_confidence=False, output_shadow_mask=False).to(dev)
    fine.load_state_dict(read("unet_enhancer.pth"))
    base.eval(), fine.eval()
    to = lambda a, n: torch.nn.functional.interpolate(a, size=(n, n), mode="bicubic", antialias=True).clamp(0, 1)
    z, out = np.load(ws / "maps" / "delight_in.npz"), {}
    for name in [k[:-4] for k in z.files if k.endswith("_rgb")]:
        a = torch.from_numpy(z[f"{name}_rgb"]).permute(2, 0, 1)[None].float().to(dev) / 255 * torch.from_numpy(z[f"{name}_mask"])[None, None].float().to(dev)
        both = []
        with torch.no_grad():
            for flip in (False, True):  # a face and its mirror image have the same colour; the mean of both is steadier
                b = torch.flip(a, [3]) if flip else a
                c = fine(torch.cat([to(base(to(b, 512), torch.tensor([0])), FINE), to(b, FINE)], 1))["diffuse"].clamp(0, 1)
                both.append(torch.flip(c, [3]) if flip else c)
        c = ((both[0] + both[1]) / 2)[0].permute(1, 2, 0).float().cpu().numpy()
        out |= {f"{name}_albedo": np.rint(c * 65535).astype(np.uint16), f"{name}_mask": z[f"{name}_mask"], f"{name}_H": z[f"{name}_H"]}
        log(f"[delight] {name}")
    np.savez_compressed(ws / "maps" / "delight.npz", **out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=("crops", "run", "rent"))
    ap.add_argument("workspace", type=Path)
    ap.add_argument("--tag")
    ap.add_argument("--pictures", type=Path)
    a = ap.parse_args()
    if a.step == "crops":
        crops(a.workspace, a.tag, a.pictures)
    elif a.step == "run":
        run(a.workspace)
    else:
        from . import pod

        pod.do(f"python -W ignore -m thrum_pipeline.sculpt.joint.delight run {a.workspace}", "--with", f"{a.workspace}/maps/delight_in.npz", "--get", f"{a.workspace}/maps/delight.npz")


if __name__ == "__main__":
    main()

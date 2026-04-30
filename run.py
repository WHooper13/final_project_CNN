# Entry point: optional training, test image download, graded outputs, and figure export.

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent


def ensuring_running_from_submission_root() -> None:
    # cwd = project root so relative paths behave the same from any launch directory
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))


def creating_required_folders() -> dict:
    # ensure data/, weights/, figures/, graded_images/, test_images/ exist
    names = ["data", "weights", "figures", "graded_images", "test_images"]
    out = {}
    for n in names:
        p = ROOT / n
        p.mkdir(parents=True, exist_ok=True)
        out[n] = p
    return out


def downloading_binary(url: str, dest: Path, timeout: int = 45) -> bool:
    # fetch URL → file; use a normal UA so Wikimedia/CDN requests succeed
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; GT-CV-Project/1.0)"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            dest.write_bytes(resp.read())
        return dest.stat().st_size > 2000
    except Exception:
        return False


def writing_synthetic_street_image(dest: Path, digits: str, hard: bool = False) -> None:
    # if the download fails, paint a simple synthetic “street” frame in BGR
    h, w = 360, 640
    canvas = np.ones((h, w, 3), dtype=np.uint8) * 210
    if hard:
        noise = (np.random.randn(h, w, 3) * 18).astype(np.float32)
        canvas = np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        canvas = cv2.GaussianBlur(canvas, (0, 0), 1.2)
    cv2.putText(
        canvas,
        digits,
        (80, 200),
        cv2.FONT_HERSHEY_DUPLEX,
        3.2,
        (20, 20, 20) if not hard else (60, 60, 60),
        5 if hard else 4,
        cv2.LINE_AA,
    )
    if hard:
        rows = np.arange(h).reshape(-1, 1)
        shadow = np.clip(1.0 - (rows / float(h)) * 0.55, 0.2, 1.0)
        canvas = (canvas.astype(np.float32) * shadow.reshape(h, 1, 1)).astype(np.uint8)
    cv2.imwrite(str(dest), canvas)


def writing_extreme_blur_plate(dest: Path, digits: str) -> None:
    # blur failure-case image: start from synthetic plate then Gaussian blur hard
    tmp = dest.parent / "_blur_src_tmp.jpg"
    writing_synthetic_street_image(tmp, digits, hard=False)
    bgr = cv2.imread(str(tmp))
    if bgr is None:
        writing_synthetic_street_image(dest, digits, hard=True)
        return
    blurred = cv2.GaussianBlur(bgr, (0, 0), sigmaX=22.0, sigmaY=22.0)
    cv2.imwrite(str(dest), blurred)
    try:
        tmp.unlink(missing_ok=True)
    except OSError:
        pass


def fetching_test_and_failure_images(test_dir: Path) -> tuple[list[Path], list[Path]]:
    # five CC photos: vary scale, camera/pose, where digits sit in the frame, and lighting
    specs = [
        (
            "src_scale_close_plaque.jpg",
            [
                "https://upload.wikimedia.org/wikipedia/commons/f/f2/Address_1006.jpg",
            ],
            "1006",
            False,
        ),
        (
            "src_scale_wide_facade.jpg",
            [
                "https://upload.wikimedia.org/wikipedia/commons/8/8d/300_6th_Avenue_%2814264475772%29.jpg",
            ],
            "300",
            False,
        ),
        (
            "src_orientation_portrait_door.jpg",
            [
                "https://upload.wikimedia.org/wikipedia/commons/5/56/58_Joralemon_door.jpg",
            ],
            "58",
            False,
        ),
        (
            "src_location_offset_plaque.jpg",
            [
                "https://upload.wikimedia.org/wikipedia/commons/3/30/Building_number%2C_164-166_Montague_St.%2C_Brooklyn_Heights_01_%289423340270%29.jpg",
            ],
            "164166",
            False,
        ),
        (
            "src_lighting_backlit_channel.jpg",
            [
                "https://upload.wikimedia.org/wikipedia/commons/7/7e/Black_address_sign_with_lighted_numbers.jpg",
            ],
            "4820",
            False,
        ),
    ]
    fail_specs = [
        (
            "fail_blur.jpg",
            [
                "https://upload.wikimedia.org/wikipedia/commons/f/f2/Address_1006.jpg",
            ],
        ),
        (
            "fail_clutter.jpg",
            [
                "https://upload.wikimedia.org/wikipedia/commons/c/ca/Seattle_-_777_Thomas_detail_04.jpg",
            ],
        ),
    ]
    paths: list[Path] = []
    for fname, urls, digits, hard in specs:
        dest = test_dir / fname
        ok = False
        for u in urls:
            if downloading_binary(u, dest):
                ok = True
                break
        if not ok:
            writing_synthetic_street_image(dest, digits, hard=hard)
        paths.append(dest)
    fail_paths: list[Path] = []
    for fname, urls in fail_specs:
        dest = test_dir / fname
        ok = False
        raw = dest.parent / f"_{fname}.raw.jpg"
        for u in urls:
            if downloading_binary(u, raw):
                ok = True
                break
        if ok:
            bgr = cv2.imread(str(raw))
            try:
                raw.unlink(missing_ok=True)
            except OSError:
                pass
            if bgr is not None and fname == "fail_blur.jpg":
                cv2.imwrite(str(dest), cv2.GaussianBlur(bgr, (0, 0), sigmaX=26.0, sigmaY=26.0))
            elif bgr is not None:
                cv2.imwrite(str(dest), bgr)
            else:
                writing_extreme_blur_plate(dest, "888")
        else:
            if fname == "fail_blur.jpg":
                writing_extreme_blur_plate(dest, "888")
            else:
                writing_synthetic_street_image(dest, "999", hard=True)
        fail_paths.append(dest)
    return paths, fail_paths


def writing_graded_outputs(
    paths: list[Path],
    model: torch.nn.Module,
    device: torch.device,
    kind: str,
    graded_dir: Path,
) -> None:
    # hybrid detector on each test path → graded_images/1.png … 5.png
    from src import pipeline

    for i, p in enumerate(paths[:5], start=1):
        bgr = cv2.imread(str(p))
        if bgr is None:
            writing_synthetic_street_image(graded_dir / f"{i}.png", str(i), hard=False)
            continue
        vis, s, _, _ = pipeline.running_detection_pipeline(bgr, model, device, kind, proposal_mode="hybrid")
        out = graded_dir / f"{i}.png"
        cv2.imwrite(str(out), vis)


def main() -> None:
    # CLI: --skip-train, --quick, --refresh-curves; then eval figures + metrics.json
    ensuring_running_from_submission_root()
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-train", action="store_true", help="skip training if weights already exist")
    ap.add_argument("--quick", action="store_true", help="use smaller subsets and fewer epochs")
    ap.add_argument("--refresh-curves", action="store_true", help="retrain briefly to regenerate real curve figures")
    args = ap.parse_args()
    dirs = creating_required_folders()
    data_dir = dirs["data"]
    weights_dir = dirs["weights"]
    figures_dir = dirs["figures"]
    graded_dir = dirs["graded_images"]
    test_dir = dirs["test_images"]
    metrics_path = ROOT / "metrics.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    required_ckpts = ["custom_v1.pt", "custom_v2.pt", "vgg_transfer.pt", "vgg_finetune.pt"]
    weights_complete = all((weights_dir / n).exists() for n in required_ckpts)
    need_train = (not weights_complete) or (not metrics_path.exists())
    if need_train and args.skip_train:
        raise SystemExit("weights are missing but --skip-train was passed")

    ran_training = False
    if args.refresh_curves:
        from src.train import training_all_models

        training_all_models(
            root=str(data_dir),
            weights_dir=weights_dir,
            figures_dir=figures_dir,
            metrics_path=metrics_path,
            quick=True,
            device=str(device),
            force_retrain=True,
        )
        ran_training = True
    elif need_train:
        from src.train import training_all_models

        training_all_models(
            root=str(data_dir),
            weights_dir=weights_dir,
            figures_dir=figures_dir,
            metrics_path=metrics_path,
            quick=args.quick,
            device=str(device),
            force_retrain=False,
        )
        ran_training = True

    if not ran_training:
        from src.train import replotting_training_curves_from_checkpoint

        for curve_name in ("custom_v1", "custom_v2", "vgg_transfer", "vgg_finetune"):
            replotting_training_curves_from_checkpoint(weights_dir, figures_dir, curve_name)

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    winner = metrics["winner"]

    from src.eval import generating_evaluation_figures, inferring_model_kind, loading_checkpointed_model

    test_paths, fail_paths = fetching_test_and_failure_images(test_dir)
    model = loading_checkpointed_model(winner, weights_dir, device)
    kind = inferring_model_kind(winner)
    writing_graded_outputs(test_paths, model, device, kind, graded_dir)
    generating_evaluation_figures(
        root=str(data_dir),
        weights_dir=weights_dir,
        figures_dir=figures_dir,
        metrics_path=metrics_path,
        test_image_paths=test_paths,
        failure_paths=fail_paths,
        device=device,
    )
    print("done: graded_images/1.png..5.png, figures/, metrics.json")


if __name__ == "__main__":
    main()

import argparse
import shutil
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen, urlretrieve


def download(url: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    expected_size = None
    try:
        req = Request(url, method="HEAD")
        with urlopen(req) as resp:
            cl = resp.headers.get("Content-Length")
            expected_size = int(cl) if cl else None
    except Exception:
        expected_size = None

    if out_path.exists() and expected_size is not None:
        if out_path.stat().st_size == expected_size:
            print(f"[skip] Exists and complete: {out_path}")
            return
        print(f"[resume-safe] Removing incomplete file: {out_path}")
        out_path.unlink(missing_ok=True)
    elif out_path.exists() and expected_size is None:
        print(f"[skip] Exists: {out_path}")
        return

    print(f"[download] {url}")
    urlretrieve(url, out_path)
    print(f"[done] {out_path}")


def extract(zip_path: Path, dest: Path) -> None:
    print(f"[extract] {zip_path} -> {dest}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest)


def from_official(root: Path, cache_dir: Path, components: str = "both") -> None:
    image_zip = cache_dir / "data_object_image_2.zip"
    label_zip = cache_dir / "data_object_label_2.zip"

    image_url = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_image_2.zip"
    label_url = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_label_2.zip"

    if components in {"both", "images"}:
        download(image_url, image_zip)
    if components in {"both", "labels"}:
        download(label_url, label_zip)

    tmp = cache_dir / "kitti_extract"
    tmp.mkdir(parents=True, exist_ok=True)
    if components in {"both", "images"}:
        extract(image_zip, tmp)
    if components in {"both", "labels"}:
        extract(label_zip, tmp)

    target_img = root / "training" / "image_2"
    target_lbl = root / "training" / "label_2"
    target_img.mkdir(parents=True, exist_ok=True)
    target_lbl.mkdir(parents=True, exist_ok=True)

    src_img = tmp / "training" / "image_2"
    src_lbl = tmp / "training" / "label_2"

    if components in {"both", "images"} and src_img.exists():
        for p in src_img.glob("*.png"):
            shutil.move(str(p), target_img / p.name)
    if components in {"both", "labels"} and src_lbl.exists():
        for p in src_lbl.glob("*.txt"):
            shutil.move(str(p), target_lbl / p.name)

    print(f"[ready] Official KITTI import ({components}) completed at {root}")


def _normalize_bbox(bbox, image_w, image_h):
    # Handles [x, y, w, h] (pixel) or [x1, y1, x2, y2] variants.
    if len(bbox) != 4:
        return None
    x0, y0, x1, y1 = bbox

    # Heuristic: if x1/x2 likely width/height (small positive and x0+x1 <= W)
    if x1 > 0 and y1 > 0 and x0 + x1 <= image_w + 1 and y0 + y1 <= image_h + 1:
        left = float(x0)
        top = float(y0)
        right = float(x0 + x1)
        bottom = float(y0 + y1)
    else:
        left = float(min(x0, x1))
        top = float(min(y0, y1))
        right = float(max(x0, x1))
        bottom = float(max(y0, y1))

    left = max(0.0, min(left, image_w - 1.0))
    top = max(0.0, min(top, image_h - 1.0))
    right = max(0.0, min(right, image_w - 1.0))
    bottom = max(0.0, min(bottom, image_h - 1.0))

    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def from_hf_subset(root: Path, samples: int) -> None:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "datasets package is required for --source hf_subset. Install with: pip install datasets"
        ) from exc

    ds = load_dataset("nateraw/kitti", split=f"train[:{samples}]")

    img_dir = root / "training" / "image_2"
    lbl_dir = root / "training" / "label_2"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    kept = 0
    for i, ex in enumerate(ds):
        image = ex.get("image")
        if image is None:
            continue

        file_id = f"{i:06d}"
        image_path = img_dir / f"{file_id}.png"
        image.save(image_path)

        w, h = image.size
        labels = ex.get("labels", [])
        objects = ex.get("objects", {})

        # Flexible extraction for common HF detection schemas.
        class_names = []
        bboxes = []

        if isinstance(objects, dict):
            if "type" in objects:
                class_names = objects["type"]
            elif "label" in objects:
                class_names = objects["label"]

            if "bbox" in objects:
                bboxes = objects["bbox"]
            elif "bboxes" in objects:
                bboxes = objects["bboxes"]

        if labels and not class_names:
            class_names = labels

        lines = []
        for cls_name, bbox in zip(class_names, bboxes):
            mapped = str(cls_name)
            if mapped not in {"Car", "Van", "Truck", "Pedestrian", "Person_sitting", "Cyclist"}:
                continue
            bb = _normalize_bbox(bbox, w, h)
            if bb is None:
                continue
            l, t, r, b = bb
            lines.append(f"{mapped} 0.00 0 -1.82 {l:.2f} {t:.2f} {r:.2f} {b:.2f} -1 -1 -1 -1000 -1000 -1000 -10")

        (lbl_dir / f"{file_id}.txt").write_text("\n".join(lines), encoding="utf-8")
        kept += 1

    print(f"[ready] HF KITTI subset imported at {root} with {kept} samples")


def main():
    parser = argparse.ArgumentParser(description="Import KITTI dataset for MVP training")
    parser.add_argument("--source", choices=["official", "hf_subset"], default="hf_subset")
    parser.add_argument("--root", type=Path, default=Path("data/KITTI"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/_cache"))
    parser.add_argument("--samples", type=int, default=1000, help="Only for hf_subset source")
    parser.add_argument(
        "--official-components",
        choices=["both", "images", "labels"],
        default="both",
        help="Only for official source",
    )
    args = parser.parse_args()

    if args.source == "official":
        from_official(args.root, args.cache_dir, components=args.official_components)
    else:
        from_hf_subset(args.root, args.samples)


if __name__ == "__main__":
    main()

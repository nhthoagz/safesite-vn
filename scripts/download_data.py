"""Download a Roboflow dataset and normalize annotations into 4 PPE classes.

Flow: Roboflow export link -> zip download -> extract -> remap labels ->
write ``processed/{images,labels}/{train,val,test}``, ``processed/data.yaml``
and ``results/data_stats.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import zipfile
from pathlib import Path

import httpx
import yaml
from dotenv import load_dotenv

from src.config import load_config

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--force-download", action="store_true")
    return parser.parse_args()


def download_zip(link: str, dest: Path, force: bool) -> Path:
    if dest.is_file() and dest.stat().st_size > 0 and not force:
        print(f"[data] using cached zip {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest
    print(f"[data] downloading {link}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with httpx.stream("GET", link, follow_redirects=True, timeout=None) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in resp.iter_bytes(1 << 20):
                fh.write(chunk)
    tmp.replace(dest)
    print(f"[data] downloaded {dest.stat().st_size / 1e6:.1f} MB")
    return dest


def extract_zip(zip_path: Path, extract_dir: Path, force: bool) -> Path:
    marker = extract_dir / ".done"
    if marker.is_file() and not force:
        print(f"[data] using cached extraction {extract_dir}")
        return extract_dir
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(extract_dir)
    marker.write_text("ok", encoding="utf-8")
    return extract_dir


def find_data_yaml(base: Path) -> Path:
    hits = sorted(base.rglob("data.yaml"))
    if not hits:
        raise SystemExit(f"[data] no data.yaml found under {base}")
    return hits[0]


def read_names(yaml_path: Path) -> list[str]:
    with open(yaml_path, encoding="utf-8") as fh:
        meta = yaml.safe_load(fh)
    names = meta["names"]
    if isinstance(names, dict):
        return [names[k] for k in sorted(names, key=lambda x: int(x))]
    return list(names)


def fetch_export_link(base_url: str, version: int, fmt: str, api_key: str) -> str:
    resp = httpx.get(f"{base_url}/{version}/{fmt}", params={"api_key": api_key}, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    export = data.get("export") or {}
    link = export.get("link") if isinstance(export, dict) else None
    if not link:
        raise SystemExit(f"[data] export link missing (progress={data.get('progress')})")
    return link


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    load_dotenv()
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise SystemExit("[data] ROBOFLOW_API_KEY missing (set it in .env)")

    ds = cfg["dataset"]
    paths = cfg["paths"]
    raw_dir = Path(paths["raw_dir"])
    processed = Path(paths["processed_dir"])
    results_dir = Path(paths["results_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    base_url = f"https://api.roboflow.com/{ds['workspace']}/{ds['project']}"
    vmeta = httpx.get(f"{base_url}/{ds['version']}", params={"api_key": api_key}, timeout=30)
    vmeta.raise_for_status()
    print(f"[data] version {ds['version']} classes: "
          f"{vmeta.json().get('version', {}).get('classes')}")

    link = fetch_export_link(base_url, int(ds["version"]), ds["format"], api_key)
    zip_path = raw_dir / f"{ds['project']}_v{ds['version']}.zip"
    zip_path = download_zip(link, zip_path, args.force_download)
    extract_dir = extract_zip(zip_path, raw_dir / "extracted", args.force_download)

    data_yaml = find_data_yaml(extract_dir)
    src_names = read_names(data_yaml)
    print(f"[data] source names: {src_names}")

    class_map = {str(k): int(v) for k, v in ds["class_map"].items()}
    ignore = set(ds.get("ignore_classes", []))
    idx_map: dict[int, int] = {}
    unknown: list[str] = []
    for idx, name in enumerate(src_names):
        if name in class_map:
            idx_map[idx] = class_map[name]
        elif name in ignore:
            continue
        else:
            unknown.append(name)
    if unknown:
        raise SystemExit(f"[data] unmapped source classes present: {unknown}")

    target_names = list(ds["target_classes"])
    split_dirs = {"train": "train", "valid": "val", "test": "test"}
    for split in split_dirs.values():
        (processed / "images" / split).mkdir(parents=True, exist_ok=True)
        (processed / "labels" / split).mkdir(parents=True, exist_ok=True)

    image_counts = dict.fromkeys(split_dirs.values(), 0)
    dropped = dict.fromkeys(split_dirs.values(), 0)
    instances = {name: dict.fromkeys(split_dirs.values(), 0) for name in target_names}

    src_base = data_yaml.parent
    for src_split, dst_split in split_dirs.items():
        src_img_dir = src_base / src_split / "images"
        src_lbl_dir = src_base / src_split / "labels"
        if not src_img_dir.is_dir():
            print(f"[data] WARN missing split dir {src_split}")
            continue
        for lbl in sorted(src_lbl_dir.glob("*.txt")):
            img = next(
                (src_img_dir / (lbl.stem + ext) for ext in IMAGE_EXTS
                 if (src_img_dir / (lbl.stem + ext)).is_file()),
                None,
            )
            if img is None:
                continue
            kept: list[str] = []
            for line in lbl.read_text(encoding="utf-8").splitlines():
                parts = line.split(maxsplit=1)
                if not parts:
                    continue
                src_id = int(parts[0])
                if src_id not in idx_map:
                    continue
                tgt = idx_map[src_id]
                kept.append(f"{tgt} {parts[1]}" if len(parts) > 1 else str(tgt))
            if not kept:
                dropped[dst_split] += 1
                continue
            (processed / "images" / dst_split / img.name).write_bytes(img.read_bytes())
            out_lbl = processed / "labels" / dst_split / (lbl.stem + ".txt")
            out_lbl.write_text("\n".join(kept) + "\n", encoding="utf-8")
            image_counts[dst_split] += 1
            for item in kept:
                instances[target_names[int(item.split()[0])]][dst_split] += 1

    data_yaml_out = {
        "path": str(processed),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(target_names),
        "names": target_names,
    }
    (processed / "data.yaml").write_text(
        yaml.safe_dump(data_yaml_out, sort_keys=False), encoding="utf-8"
    )

    stats = {
        "dataset": {
            "workspace": ds["workspace"],
            "project": ds["project"],
            "version": ds["version"],
        },
        "source_classes": src_names,
        "class_map": class_map,
        "ignored_classes": sorted(ignore),
        "target_classes": target_names,
        "images": image_counts,
        "instances": instances,
        "dropped_images_no_target": dropped,
        "instance_totals": {k: sum(v.values()) for k, v in instances.items()},
        "image_totals": sum(image_counts.values()),
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "data_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )

    print("[data] images:", image_counts)
    print("[data] instance_totals:", stats["instance_totals"])
    print(f"[data] wrote {results_dir / 'data_stats.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
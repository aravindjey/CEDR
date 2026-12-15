"""Download, parse, and verify canonical PROMISE / NASA MDP and multi-release PROMISE OOP datasets.

All datasets are saved verbatim to data/raw/ with SHA-256 checksums and provenance metadata.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import urllib.request
import arff
import pandas as pd

RAW_DIR = Path("data/raw")
NASA_DIR = RAW_DIR / "nasa_promise"
OOP_DIR = RAW_DIR / "promise_oop"
NASA_DIR.mkdir(parents=True, exist_ok=True)
OOP_DIR.mkdir(parents=True, exist_ok=True)

# Canonical PROMISE Jureczko multi-release OOP datasets (20 CK metrics + loc + bug)
PROMISE_OOP_BASE = (
    "https://raw.githubusercontent.com/feiwww/PROMISE-backup/master/bug-data"
)
PROMISE_OOP_RELEASES: dict[str, list[str]] = {
    "ant": ["ant-1.3.csv", "ant-1.4.csv", "ant-1.5.csv", "ant-1.6.csv", "ant-1.7.csv"],
    "camel": ["camel-1.0.csv", "camel-1.2.csv", "camel-1.4.csv", "camel-1.6.csv"],
    "jedit": ["jedit-3.2.csv", "jedit-4.0.csv", "jedit-4.1.csv", "jedit-4.2.csv", "jedit-4.3.csv"],
    "lucene": ["lucene-2.0.csv", "lucene-2.2.csv", "lucene-2.4.csv"],
    "poi": ["poi-1.5.csv", "poi-2.0.csv", "poi-2.5.csv", "poi-3.0.csv"],
    "xalan": ["xalan-2.4.csv", "xalan-2.5.csv", "xalan-2.6.csv", "xalan-2.7.csv"],
    "xerces": ["xerces-1.2.csv", "xerces-1.3.csv", "xerces-1.4.csv"],
    "ivy": ["ivy-1.1.csv", "ivy-1.4.csv", "ivy-2.0.csv"],
}

# OpenML direct ARFF download for cm1 (OpenML dataset ID 1046 -> file_id 53929)
NASA_EXTRA_URLS = {
    "cm1": "https://www.openml.org/data/v1/download/53929/cm1.arff",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_cached_nasa_arffs() -> list[dict]:
    records = []
    cache_root = Path("data/openml_cache")
    for gz_path in sorted(cache_root.rglob("*.arff.gz")):
        name = gz_path.name.replace(".arff.gz", "")
        with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as f:
            parsed = arff.load(f)
        cols = [a[0] for a in parsed["attributes"]]
        df = pd.DataFrame(parsed["data"], columns=cols)
        out_csv = NASA_DIR / f"{name}.csv"
        df.to_csv(out_csv, index=False)
        records.append(
            {
                "suite": "nasa_promise",
                "dataset": name,
                "source": f"openml_cached:{gz_path.parent.name}/{gz_path.name}",
                "path": str(out_csv),
                "n_rows": int(len(df)),
                "n_cols": int(df.shape[1]),
                "target_col": cols[-1],
                "sha256": sha256_file(out_csv),
            }
        )
        print(f"[OK] Parsed NASA/PROMISE {name}: {df.shape}, target={cols[-1]}")
    return records


def download_extra_nasa() -> list[dict]:
    records = []
    for name, url in NASA_EXTRA_URLS.items():
        out_csv = NASA_DIR / f"{name}.csv"
        if out_csv.exists():
            continue
        try:
            arff_path = NASA_DIR / f"{name}.arff"
            urllib.request.urlretrieve(url, arff_path)
            with open(arff_path, "r", encoding="utf-8", errors="replace") as f:
                parsed = arff.load(f)
            cols = [a[0] for a in parsed["attributes"]]
            df = pd.DataFrame(parsed["data"], columns=cols)
            df.to_csv(out_csv, index=False)
            arff_path.unlink(missing_ok=True)
            records.append(
                {
                    "suite": "nasa_promise",
                    "dataset": name,
                    "source": url,
                    "path": str(out_csv),
                    "n_rows": int(len(df)),
                    "n_cols": int(df.shape[1]),
                    "target_col": cols[-1],
                    "sha256": sha256_file(out_csv),
                }
            )
            print(f"[OK] Downloaded NASA/PROMISE {name}: {df.shape}, target={cols[-1]}")
        except Exception as exc:
            print(f"[WARN] Failed NASA extra {name}: {exc}")
    return records


def download_promise_oop() -> list[dict]:
    records = []
    for proj, files in PROMISE_OOP_RELEASES.items():
        proj_dir = OOP_DIR / proj
        proj_dir.mkdir(parents=True, exist_ok=True)
        for fname in files:
            url = f"{PROMISE_OOP_BASE}/{proj}/{fname}"
            out_csv = proj_dir / fname
            try:
                urllib.request.urlretrieve(url, out_csv)
                df = pd.read_csv(out_csv)
                records.append(
                    {
                        "suite": "promise_oop_multirelease",
                        "dataset": fname.replace(".csv", ""),
                        "project": proj,
                        "source": url,
                        "path": str(out_csv),
                        "n_rows": int(len(df)),
                        "n_cols": int(df.shape[1]),
                        "target_col": "bug" if "bug" in df.columns else df.columns[-1],
                        "sha256": sha256_file(out_csv),
                    }
                )
                print(f"[OK] PROMISE-OOP {fname}: {df.shape}")
            except Exception as exc:
                print(f"[WARN] Failed PROMISE-OOP {fname}: {exc}")
    return records


def main() -> None:
    nasa_records = parse_cached_nasa_arffs() + download_extra_nasa()
    oop_records = download_promise_oop()
    manifest = {
        "nasa_promise": nasa_records,
        "promise_oop_multirelease": oop_records,
    }
    manifest_path = Path("data/dataset_manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"Saved manifest to {manifest_path}: "
        f"{len(nasa_records)} NASA/PROMISE + {len(oop_records)} PROMISE-OOP releases."
    )


if __name__ == "__main__":
    main()

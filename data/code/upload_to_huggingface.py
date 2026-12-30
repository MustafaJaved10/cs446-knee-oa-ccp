#!/usr/bin/env python3
"""Upload Member 1 feature artifacts to a PRIVATE Hugging Face dataset repo.

Only .npz and .pkl files are uploaded. X-ray images and archives are never
sent. The token is typed into a hidden prompt and is not stored or printed.
Usage: python upload_to_huggingface.py OUTPUT_DIR
"""
from __future__ import annotations

import argparse
import getpass
from pathlib import Path

import pandas as pd

from member1_taskA_clean import build_inventory, sha256_file

DEFAULT_REPO = "cs446-knee-oa-artifacts/member1-features"
ALLOWED = {".npz", ".pkl"}
REQUIRED = {
    "kneeKL224_train_features.npz", "kneeKL224_val_features.npz",
    "kneeKL224_test_features.npz", "K4_ExpertI_features.npz",
    *(f"{kind}_features_{split}.npz" for kind in ("selected", "scaled", "pca")
      for split in ("train", "val", "test")),
    "anova_selector.pkl", "standard_scaler.pkl", "pca_model.pkl",
}


def upload_private(output_dir, repo_id: str = DEFAULT_REPO, api=None) -> pd.DataFrame:
    output_dir = Path(output_dir)
    files = sorted(p for p in output_dir.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED)
    missing = REQUIRED - {p.name for p in files}
    assert not missing, f"Run the notebook first; missing: {sorted(missing)}"
    extra = {p.name for p in files} - REQUIRED
    assert not extra, f"Unexpected files, not uploading: {sorted(extra)}"

    if api is None:
        from huggingface_hub import HfApi
        api = HfApi(token=getpass.getpass("Hugging Face write token (hidden): "))
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
    info = api.repo_info(repo_id=repo_id, repo_type="dataset")
    assert info.private, f"{repo_id} is PUBLIC. Make it private before uploading."

    for path in files:
        print("uploading", path.name, f"{path.stat().st_size / 1e6:.1f} MB")
        api.upload_file(path_or_fileobj=str(path), path_in_repo=path.name,
                        repo_id=repo_id, repo_type="dataset")

    remote = {f.rfilename: f for f in
              api.repo_info(repo_id=repo_id, repo_type="dataset", files_metadata=True).siblings}
    for path in files:
        item = remote.get(path.name)
        assert item is not None, f"Not found after upload: {path.name}"
        lfs = item.lfs
        digest = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
        if digest:
            assert digest == sha256_file(path), f"SHA-256 mismatch: {path.name}"
        else:
            assert item.size == path.stat().st_size, f"Size mismatch: {path.name}"

    url = f"https://huggingface.co/datasets/{repo_id}"
    inventory = build_inventory([{"path": str(p), "location": f"{url}/blob/main/{p.name}",
                                  "access": "private; organisation members"} for p in files])
    inventory.to_csv(output_dir / "hf_upload_inventory.csv", index=False)
    print(f"Uploaded and verified {len(files)} files: {url}")
    return inventory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir")
    parser.add_argument("--repo-id", default=DEFAULT_REPO)
    args = parser.parse_args()
    upload_private(args.output_dir, args.repo_id)

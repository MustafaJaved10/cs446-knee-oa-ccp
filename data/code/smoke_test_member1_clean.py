#!/usr/bin/env python3
"""Synthetic smoke test only. This does NOT prove real K3/K4 artifacts."""
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import sys

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from member1_taskA_clean import (
    assert_canonical_k3,
    build_inventory,
    pixel_hash,
    extract_features,
    build_k4_manifest,
    canonical_k3,
    extract_manifest_features,
    feature_names,
    flag_identical_feature_conflicts,
    parse_k4_grade,
    phash_cross_split_pairs,
    save_feature_npz,
    scan_k3,
    scan_k4_expert,
    verify_feature_npz,
    write_split_ids,
)


def make_image(path: Path, value: int, size=(224, 224)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.tile(np.linspace(value, min(255, value + 40), size[0], dtype=np.uint8), (size[1], 1))
    Image.fromarray(array, mode="L").save(path)


def main() -> None:
    assert len(feature_names()) == 26274
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        k3 = root / "kneeKL224"
        for split in ("train", "val", "test"):
            for grade in range(5):
                (k3 / split / str(grade)).mkdir(parents=True)
        # Duplicate-copy trap: '(1)' sorts/scans in same folder; canonical must win.
        make_image(k3 / "train/0/100L.png", 20)
        make_image(k3 / "train/1/101R.png", 50)
        make_image(k3 / "val/2/102L.png", 80)
        make_image(k3 / "test/0/9004184R.png", 110)
        shutil.copy2(k3 / "test/0/9004184R.png", k3 / "test/0/9004184R (1).png")
        make_image(k3 / "test/2/9967294L.png", 140)
        make_image(k3 / "test/0/9810692L.png", 170)

        raw = scan_k3(k3)
        canonical = canonical_k3(raw)
        assert len(raw) == 7 and len(canonical) == 6
        assert "test/0/9004184R.png" in set(canonical.image_id)
        assert not canonical.image_id.str.contains(r"\(1\)").any()
        assert_canonical_k3(canonical, strict_expected=False)
        write_split_ids(canonical, root / "ids")

        # NPZ packaging with a tiny injected extractor proves ID/label order logic.
        dummy = lambda path: np.arange(12, dtype=np.float32) + len(path.name)
        train = canonical[canonical.split.eq("train")].reset_index(drop=True)
        npz = extract_manifest_features(train, k3, root / "train_dummy.npz", extractor=dummy, expected_dim=12)
        assert verify_feature_npz(npz, train, expected_dim=12)["shape"] == [2, 12]

        pairs = phash_cross_split_pairs(canonical, k3, compute_ssim=False)
        assert set(pairs.columns) >= {"decision", "primary_policy", "hamming_distance"}

        # K4: duplicate same grade collapses; disagreement stays primary but not strict.
        for expert in ("ExpertI", "ExpertII"):
            make_image(root / expert / "NormalG0 (1).png", 30, size=(64, 32))
            make_image(root / expert / "NormalG0 (2).png", 30, size=(64, 32))
            # Same bytes as Normal duplicate intentionally via copy for exact duplicate.
            shutil.copy2(root / expert / "NormalG0 (1).png", root / expert / "NormalG0 (2).png")
            make_image(root / expert / "MildG2 (1).png", 90, size=(64, 32))
        # Expert-II disagreement for Mild image: replace with Doubtful filename same pixels.
        (root / "ExpertII/MildG2 (1).png").rename(root / "ExpertII/DoubtfulG1 (1).png")
        ei = scan_k4_expert(root / "ExpertI", "MedicalExpert-I")
        eii = scan_k4_expert(root / "ExpertII", "MedicalExpert-II")
        k4 = build_k4_manifest(ei, eii, canonical, strict_expected=False)
        assert len(k4) == 2
        assert int(k4.include_primary.sum()) == 2
        assert int(k4.include_sensitivity_strict.sum()) == 0  # copied + disagreement flags

        # Identical feature conflict flagging.
        save_feature_npz(root / "k4_dummy.npz", np.ones((2, 4), dtype=np.float32), k4.grade_I.to_numpy(), k4.image_id.tolist())
        flagged = flag_identical_feature_conflicts(k4, root / "k4_dummy.npz")
        assert flagged.cross_grade_feature_conflict.all()

        # Cross-grade exact duplicate must be flagged/excluded from primary.
        shutil.copy2(root / "ExpertI/NormalG0 (1).png", root / "ExpertI/MildG2 (99).png")
        ei2 = scan_k4_expert(root / "ExpertI", "MedicalExpert-I")
        k4_conflict = build_k4_manifest(ei2, eii, canonical, strict_expected=False)
        assert k4_conflict.cross_grade_exact_duplicate_I.any()
        assert not k4_conflict.loc[k4_conflict.cross_grade_exact_duplicate_I, "include_primary"].any()
        try:
            parse_k4_grade(root / "ExpertI/Other/IMG2.png", root / "ExpertI")
            raise AssertionError("IMG2 should not parse as grade 2")
        except ValueError:
            pass

        # 16-bit files must not collapse to a blank white square.
        ramp = np.tile(np.arange(640, dtype=np.uint16) * 90, (161, 1))
        Image.fromarray(ramp).save(root / "a16.png")
        Image.fromarray((ramp.astype(np.uint32) ** 2 // 60000).astype(np.uint16) + (np.arange(161, dtype=np.uint16)[:, None] * 30)).save(root / "b16.png")
        assert pixel_hash(root / "a16.png") != pixel_hash(root / "b16.png")
        fa, fb = extract_features(root / "a16.png"), extract_features(root / "b16.png")
        assert fa.shape == (26274,) and not np.array_equal(fa, fb)

        # A flag ID that matches nothing must stop the run.
        try:
            build_k4_manifest(ei, eii, canonical, ["ModerateG3 (72).png"], strict_expected=False)
        except AssertionError as exc:
            assert "Flag IDs not found" in str(exc)
        else:
            raise RuntimeError("unmatched flag ID was ignored")

        inventory = build_inventory([{"path": str(npz), "role": "synthetic_smoke_only"}])
        assert inventory.loc[0, "size_bytes"] > 0 and len(inventory.loc[0, "sha256"]) == 64
    print("SMOKE TEST PASSED: synthetic fixture only; no real K3/K4 artifact was generated or verified.")


if __name__ == "__main__":
    main()

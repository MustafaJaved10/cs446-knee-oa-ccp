#!/usr/bin/env python3
"""CS446 Member 1 Task A clean rebuild utilities.

WHAT: Rebuilds canonical K3/K4 manifests, handcrafted-feature artifacts with
embedded image IDs, train-only ANOVA/scaler/PCA artifacts, pHash audit pairs,
K4 primary/sensitivity flags, and an artifact inventory.

WHY: The supplied exploratory notebook kept three "(1)" duplicate IDs in the
clean K3 manifest, dropped canonical IDs, and saved train features without
image IDs. This module makes canonical selection and row identity explicit and
asserted. It deliberately does NOT train/evaluate models on K3 test or K4.

Run only on the real downloaded data for final artifacts. Paths are supplied by
arguments/config; no personal Drive path is hardcoded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import platform
import re
import sys
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

import numpy as np
import pandas as pd
from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
CANONICAL_THREE = {
    "test/0/9004184R.png",
    "test/0/9810692L.png",
    "test/2/9967294L.png",
}
EXPECTED_K3_TOTAL = 8260
EXPECTED_K3_SPLITS = {"train": 5778, "val": 826, "test": 1656}
EXPECTED_K3_GRADES = {0: 3253, 1: 1495, 2: 2175, 3: 1086, 4: 251}
EXPECTED_K3_PATIENTS = {"train": 2889, "val": 413, "test": 828}
FEATURE_DIM = 26274
HOG_DIM = 26244


@dataclass(frozen=True)
class FeatureConfig:
    image_size: int = 224
    hog_orientations: int = 9
    hog_pixels_per_cell: tuple[int, int] = (8, 8)
    hog_cells_per_block: tuple[int, int] = (2, 2)
    hog_block_norm: str = "L2-Hys"
    lbp_points: int = 8
    lbp_radius: int = 1
    lbp_method: str = "uniform"
    glcm_distances: tuple[int, ...] = (1,)
    glcm_angles: tuple[float, ...] = (0.0,)
    glcm_levels: int = 256
    histogram_bins: int = 16
    expected_dim: int = FEATURE_DIM


@dataclass(frozen=True)
class TransformConfig:
    anova_k: int = 500
    pca_components: int = 187
    pca_min_variance: float = 0.95
    random_state: int = 42


@dataclass(frozen=True)
class PHashConfig:
    implementation: str = "imagehash.phash algorithm via scipy.fftpack.dct, hash_size=8, highfreq_factor=4"
    hash_size: int = 8
    highfreq_factor: int = 4
    candidate_max_distance: int = 5
    report_distance: int = 4
    ssim_review_threshold: float = 0.80


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_rank(image_id: str) -> tuple[int, int, str]:
    """Lower is more canonical. Explicitly penalise duplicate-copy suffixes."""
    name = Path(image_id).name
    duplicate_penalty = 1 if re.search(r"\s*\(\d+\)(?=\.[^.]+$)", name) else 0
    return duplicate_penalty, len(image_id), image_id


def assign_copy_status(df: pd.DataFrame, group_cols: Sequence[str]) -> pd.DataFrame:
    """Mark exactly one canonical row per hash group, never by input order."""
    out = df.copy()
    out["copy_status"] = "duplicate"
    out["_canonical_rank"] = out["image_id"].map(canonical_rank)
    ordered = out.sort_values(
        list(group_cols) + ["_canonical_rank"], kind="mergesort"
    )
    canonical_index = ordered.groupby(list(group_cols), sort=False).head(1).index
    out.loc[canonical_index, "copy_status"] = "canonical"
    return out.drop(columns=["_canonical_rank"])


def parse_patient_id(filename: str) -> tuple[str, str]:
    match = re.match(r"^(\d+)([LR])(?:\s*\(\d+\))?\.[^.]+$", filename)
    if not match:
        raise ValueError(f"Cannot parse patient ID/side from filename: {filename}")
    return match.group(1), match.group(2)


def to_gray8(image: Image.Image) -> Image.Image:
    """Return an 8-bit grayscale image WITHOUT saturating 16-bit files.

    Pillow's convert("L") clips I;16 values above 255 to 255, so a normal
    16-bit X-ray becomes a blank white square. Some K4 files are I;16
    (NormalG0 (487).png and ModerateG3 (212).png are confirmed). They are
    scaled here by their bit depth (8, 12 or 16 bit, taken from the maximum
    value). 8-bit and RGB files take exactly the original convert("L") path,
    so K3 features are unchanged.
    """
    if image.mode.startswith("I") or image.mode == "F":
        array = np.asarray(image).astype(np.float64)
        top = float(array.max()) if array.size else 0.0
        full_scale = 255.0 if top <= 255 else 4095.0 if top <= 4095 else 65535.0
        scaled = np.clip(np.rint(array / full_scale * 255.0), 0, 255).astype(np.uint8)
        return Image.fromarray(scaled)
    return image.convert("L")


def image_metadata(path: Path) -> tuple[int, int, str, bool]:
    with Image.open(path) as image:
        image.load()
        array = np.asarray(to_gray8(image))
        return image.width, image.height, image.mode, bool(array.size and array.max() > array.min())


def scan_k3(root: Path, splits: Sequence[str] = ("train", "val", "test")) -> pd.DataFrame:
    """Scan K3 split/grade folders. auto_test is intentionally not scanned."""
    rows: list[dict] = []
    for split in splits:
        for grade in range(5):
            folder = root / split / str(grade)
            if not folder.is_dir():
                raise FileNotFoundError(f"Missing K3 folder: {folder}")
            for path in sorted(folder.iterdir()):
                if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                try:
                    patient_id, side = parse_patient_id(path.name)
                    width, height, mode, non_blank = image_metadata(path)
                    error = ""
                except Exception as exc:  # record, do not silently drop or crash audit
                    patient_id, side = "", ""
                    width, height, mode, non_blank = 0, 0, "", False
                    error = f"{type(exc).__name__}: {exc}"
                rows.append(
                    {
                        "image_id": f"{split}/{grade}/{path.name}",
                        "relative_path": f"{split}/{grade}/{path.name}",
                        "patient_id": patient_id,
                        "side": side,
                        "grade": grade,
                        "split": split,
                        "file_hash": sha256_file(path),
                        "width": width,
                        "height": height,
                        "mode": mode,
                        "non_blank": non_blank,
                        "error": error,
                    }
                )
    if not rows:
        raise ValueError(f"No K3 images found under {root}")
    return assign_copy_status(pd.DataFrame(rows), ["file_hash"])


def assert_raw_k3(raw: pd.DataFrame, strict_expected: bool = True) -> None:
    errors = raw.loc[raw.get("error", "").astype(str).ne("")]
    assert errors.empty, f"Unreadable/unparseable K3 files recorded: {errors['image_id'].tolist()[:20]}"
    if strict_expected:
        assert len(raw) == 8263, len(raw)
        assert raw["file_hash"].nunique() == 8260
        duplicates = raw.loc[raw["copy_status"].eq("duplicate")]
        assert len(duplicates) == 3, len(duplicates)
        assert set(duplicates["split"]) == {"test"}, duplicates[["image_id", "split"]].to_dict("records")


def canonical_k3(raw: pd.DataFrame) -> pd.DataFrame:
    if "copy_status" not in raw.columns:
        raw = assign_copy_status(raw, ["file_hash"])
    canonical = raw.loc[raw["copy_status"].eq("canonical")].copy()
    split_order = {"train": 0, "val": 1, "test": 2}
    canonical["_split_order"] = canonical["split"].map(split_order)
    canonical = canonical.sort_values(
        ["_split_order", "grade", "image_id"], kind="mergesort"
    ).drop(columns=["_split_order"])
    return canonical.reset_index(drop=True)


def assert_canonical_k3(df: pd.DataFrame, strict_expected: bool = True) -> None:
    assert df["image_id"].is_unique, "K3 image_id values are not unique"
    assert df["file_hash"].is_unique, "K3 file_hash values are not unique"
    assert not df["image_id"].str.contains(r"\(\d+\)", regex=True).any(), (
        "Canonical K3 manifest still contains a '(n)' duplicate-copy ID"
    )
    assert set(df["split"]) <= {"train", "val", "test"}, "Unexpected K3 split"
    patient_sets = {
        split: set(df.loc[df["split"].eq(split), "patient_id"].astype(str))
        for split in ("train", "val", "test")
    }
    for a, b in combinations(patient_sets, 2):
        overlap = patient_sets[a] & patient_sets[b]
        assert not overlap, f"Patient overlap {a}-{b}: {sorted(overlap)[:10]}"
    if strict_expected:
        assert len(df) == EXPECTED_K3_TOTAL, f"Expected 8260 rows, got {len(df)}"
        split_counts = df["split"].value_counts().to_dict()
        assert split_counts == EXPECTED_K3_SPLITS, split_counts
        grade_counts = df["grade"].value_counts().sort_index().to_dict()
        assert grade_counts == EXPECTED_K3_GRADES, grade_counts
        patient_counts = {k: len(v) for k, v in patient_sets.items()}
        assert patient_counts == EXPECTED_K3_PATIENTS, patient_counts
        assert sum(patient_counts.values()) == 4130
        missing = CANONICAL_THREE - set(df["image_id"])
        assert not missing, f"Canonical IDs missing: {sorted(missing)}"
        assert (df["width"] == 224).all() and (df["height"] == 224).all()
        assert df["non_blank"].all(), "Blank/unreadable canonical K3 image found"


def write_split_ids(df: pd.DataFrame, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}
    for split in ("train", "val", "test"):
        part = df.loc[df["split"].eq(split), ["image_id", "patient_id", "side", "grade"]]
        path = out_dir / f"{split}_image_ids.csv"
        part.to_csv(path, index=False)
        reread = pd.read_csv(path, dtype={"image_id": str, "patient_id": str})
        assert reread["image_id"].tolist() == part["image_id"].tolist()
        outputs[split] = path
    return outputs


def feature_names(config: FeatureConfig = FeatureConfig()) -> list[str]:
    names = [f"hog_{i:05d}" for i in range(HOG_DIM)]
    names += [f"lbp_uniform_{i}" for i in range(10)]
    names += [f"glcm_{name}" for name in ("contrast", "correlation", "energy", "homogeneity")]
    names += [f"intensity_hist_{i:02d}" for i in range(16)]
    assert len(names) == config.expected_dim and len(set(names)) == len(names)
    return names


def load_grayscale_224(path: Path, size: int = 224) -> np.ndarray:
    # Preserve original extractor behaviour: PIL convert('L').resize((224,224)),
    # with no explicit resample argument, then divide by 255. Only 16-bit files
    # differ: to_gray8 scales them instead of clipping them to white.
    with Image.open(path) as image:
        resized = to_gray8(image).resize((size, size))
        return np.array(resized, dtype=np.float32) / 255.0


def extract_features(path: Path, config: FeatureConfig = FeatureConfig()) -> np.ndarray:
    """Extract exact 26,274 handcrafted features used by Member 1."""
    try:
        from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
    except ImportError as exc:
        raise ImportError(
            "scikit-image is required for exact feature extraction. "
            "Install requirements-member1.txt in Colab/your environment."
        ) from exc
    img = load_grayscale_224(path, config.image_size)
    if img.max() <= img.min():
        raise ValueError(f"Blank image after grayscale conversion: {path}")
    hog_features = hog(
        img,
        orientations=config.hog_orientations,
        pixels_per_cell=config.hog_pixels_per_cell,
        cells_per_block=config.hog_cells_per_block,
        block_norm=config.hog_block_norm,
    )
    img_uint = (img * 255).astype("uint8")
    lbp = local_binary_pattern(
        img_uint, P=config.lbp_points, R=config.lbp_radius, method=config.lbp_method
    )
    lbp_hist, _ = np.histogram(lbp, bins=10, range=(0, 10), density=True)
    glcm = graycomatrix(
        img_uint,
        distances=list(config.glcm_distances),
        angles=list(config.glcm_angles),
        levels=config.glcm_levels,
        symmetric=True,
        normed=True,
    )
    glcm_features = np.array(
        [graycoprops(glcm, prop)[0, 0] for prop in ("contrast", "correlation", "energy", "homogeneity")]
    )
    intensity_hist, _ = np.histogram(
        img, bins=config.histogram_bins, range=(0, 1), density=True
    )
    features = np.concatenate([hog_features, lbp_hist, glcm_features, intensity_hist])
    assert features.shape == (config.expected_dim,), features.shape
    assert np.isfinite(features).all(), f"Non-finite features for {path}"
    return features.astype(np.float32)


def save_feature_npz(path: Path, features: np.ndarray, labels: np.ndarray, image_ids: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    ids = np.asarray([str(x) for x in image_ids])
    assert features.ndim == 2
    assert len(features) == len(labels) == len(ids)
    assert np.isfinite(features).all()
    temporary = path.with_suffix(path.suffix + ".tmp.npz")
    np.savez_compressed(temporary, features=features, labels=labels, image_ids=ids)
    temporary.replace(path)


def verify_feature_npz(path: Path, manifest_slice: pd.DataFrame, expected_dim: int = FEATURE_DIM) -> dict:
    with np.load(path, allow_pickle=False) as data:
        assert set(data.files) >= {"features", "labels", "image_ids"}, data.files
        features, labels, ids = data["features"], data["labels"], data["image_ids"].astype(str)
    expected_ids = manifest_slice["image_id"].astype(str).to_numpy()
    expected_labels = manifest_slice["grade"].to_numpy(dtype=np.int64)
    assert features.shape == (len(manifest_slice), expected_dim), features.shape
    assert np.array_equal(ids, expected_ids), f"ID order mismatch in {path}"
    assert np.array_equal(labels, expected_labels), f"Label order mismatch in {path}"
    assert np.isfinite(features).all()
    return {"path": str(path), "shape": list(features.shape), "ids": len(ids)}


def extract_manifest_features(
    manifest: pd.DataFrame,
    image_root: Path,
    out_path: Path,
    extractor: Callable[[Path], np.ndarray] = extract_features,
    expected_dim: int = FEATURE_DIM,
) -> Path:
    features = []
    for image_id in manifest["image_id"]:
        features.append(extractor(image_root / image_id))
    matrix = np.vstack(features).astype(np.float32)
    save_feature_npz(out_path, matrix, manifest["grade"].to_numpy(), manifest["image_id"].tolist())
    verify_feature_npz(out_path, manifest, expected_dim=expected_dim)
    return out_path


def load_npz(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return data["features"], data["labels"], data["image_ids"].astype(str)


def fit_transform_artifacts(
    train_npz: Path,
    val_npz: Path,
    test_npz: Path,
    out_dir: Path,
    config: TransformConfig = TransformConfig(),
) -> dict:
    """Fit ANOVA -> StandardScaler -> PCA(187) on TRAIN ONLY.

    WARNING FOR CROSS-VALIDATION: these saved full-train objects must not be
    reused inside CV folds. For tuning/CV, refit selector/scaler/PCA (and SMOTE
    if used) inside each training fold with an sklearn Pipeline.
    """
    try:
        from sklearn.decomposition import PCA
        from sklearn.feature_selection import SelectKBest, f_classif
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        raise ImportError("scikit-learn is required for ANOVA/scaler/PCA artifacts.") from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    X_train, y_train, ids_train = load_npz(train_npz)
    X_val, y_val, ids_val = load_npz(val_npz)
    X_test, y_test, ids_test = load_npz(test_npz)
    assert X_train.shape[1] == FEATURE_DIM

    selector = SelectKBest(score_func=f_classif, k=config.anova_k)
    X_train_selected = selector.fit_transform(X_train, y_train)
    X_val_selected = selector.transform(X_val)
    X_test_selected = selector.transform(X_test)
    selected_indices = selector.get_support(indices=True)
    assert len(selected_indices) == config.anova_k
    assert len(set(selected_indices.tolist())) == config.anova_k

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_selected)
    X_val_scaled = scaler.transform(X_val_selected)
    X_test_scaled = scaler.transform(X_test_selected)

    pca = PCA(n_components=config.pca_components, random_state=config.random_state)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_val_pca = pca.transform(X_val_scaled)
    X_test_pca = pca.transform(X_test_scaled)
    variance = float(pca.explained_variance_ratio_.sum())
    assert variance >= config.pca_min_variance, variance

    names = feature_names()
    (out_dir / "feature_names.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    pd.DataFrame(
        {
            "selected_rank": np.arange(1, len(selected_indices) + 1),
            "feature_index": selected_indices,
            "feature_name": [names[i] for i in selected_indices],
            "anova_f_score": selector.scores_[selected_indices],
            "anova_p_value": selector.pvalues_[selected_indices],
        }
    ).to_csv(out_dir / "selected_feature_indices.csv", index=False)

    for filename, matrix, labels, ids in [
        ("selected_features_train.npz", X_train_selected, y_train, ids_train),
        ("selected_features_val.npz", X_val_selected, y_val, ids_val),
        ("selected_features_test.npz", X_test_selected, y_test, ids_test),
        ("scaled_features_train.npz", X_train_scaled, y_train, ids_train),
        ("scaled_features_val.npz", X_val_scaled, y_val, ids_val),
        ("scaled_features_test.npz", X_test_scaled, y_test, ids_test),
        ("pca_features_train.npz", X_train_pca, y_train, ids_train),
        ("pca_features_val.npz", X_val_pca, y_val, ids_val),
        ("pca_features_test.npz", X_test_pca, y_test, ids_test),
    ]:
        save_feature_npz(out_dir / filename, matrix, labels, ids)

    for filename, obj in [
        ("anova_selector.pkl", selector),
        ("standard_scaler.pkl", scaler),
        ("pca_model.pkl", pca),
    ]:
        with (out_dir / filename).open("wb") as handle:
            pickle.dump(obj, handle)

    metadata = {
        "fit_scope": "train_only",
        "cv_warning": "Refit selector/scaler/PCA/SMOTE inside each CV training fold; do not reuse full-train objects for CV.",
        "anova_k": config.anova_k,
        "pca_components": config.pca_components,
        "pca_explained_variance": variance,
        "shapes": {
            "train_selected": list(X_train_selected.shape),
            "val_selected": list(X_val_selected.shape),
            "test_selected": list(X_test_selected.shape),
            "train_pca": list(X_train_pca.shape),
            "val_pca": list(X_val_pca.shape),
            "test_pca": list(X_test_pca.shape),
        },
        "library_versions": library_versions(),
    }
    (out_dir / "transform_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def _dct_matrix(size: int) -> np.ndarray:
    n = np.arange(size)
    k = n[:, None]
    matrix = np.cos(np.pi * (2 * n + 1) * k / (2 * size))
    matrix[0, :] *= np.sqrt(1 / size)
    matrix[1:, :] *= np.sqrt(2 / size)
    return matrix


def phash_bits(path: Path, config: PHashConfig = PHashConfig()) -> np.ndarray:
    """DCT perceptual hash with imagehash.phash-compatible defaults.

    hash_size=8, highfreq_factor=4: resize grayscale to 32x32, 2-D DCT,
    keep top-left 8x8 low frequencies, threshold at their median.
    """
    size = config.hash_size * config.highfreq_factor
    with Image.open(path) as image:
        small = to_gray8(image).resize((size, size), Image.LANCZOS)
        pixels = np.asarray(small, dtype=np.float64)
    try:
        from scipy.fftpack import dct as scipy_dct
    except ImportError as exc:
        raise ImportError("scipy is required for imagehash-compatible pHash.") from exc
    transformed = scipy_dct(scipy_dct(pixels, axis=0), axis=1)
    low = transformed[: config.hash_size, : config.hash_size]
    return (low > np.median(low)).flatten()


def bits_to_hex(bits: np.ndarray) -> str:
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:0{len(bits)//4}x}"


def structural_similarity_224(a: Path, b: Path) -> float:
    try:
        from skimage.metrics import structural_similarity
    except ImportError as exc:
        raise ImportError("scikit-image is required for SSIM review values.") from exc
    return float(
        structural_similarity(load_grayscale_224(a), load_grayscale_224(b), data_range=1.0)
    )


def phash_cross_split_pairs(
    manifest: pd.DataFrame,
    image_root: Path,
    config: PHashConfig = PHashConfig(),
    compute_ssim: bool = True,
) -> pd.DataFrame:
    records = []
    for row in manifest.itertuples(index=False):
        bits = phash_bits(image_root / row.image_id, config)
        records.append({**row._asdict(), "phash": bits_to_hex(bits), "_bits": bits})
    pairs: list[dict] = []
    # Vectorised candidate search: 8,260 images => ~34M unordered pairs.
    # A Python pair loop would be too slow in Colab; compare bit matrices in chunks.
    bit_matrix = np.vstack([record["_bits"] for record in records]).astype(np.uint8)
    split_array = np.array([record["split"] for record in records])
    candidate_indices: list[tuple[int, int, int]] = []
    chunk_size = 256
    for start in range(0, len(records), chunk_size):
        end = min(start + chunk_size, len(records))
        distances = np.count_nonzero(
            bit_matrix[start:end, None, :] != bit_matrix[None, :, :], axis=2
        )
        for offset in range(end - start):
            i = start + offset
            js = np.flatnonzero(
                (distances[offset] <= config.candidate_max_distance)
                & (split_array != split_array[i])
            )
            for j in js:
                if j > i:
                    candidate_indices.append((i, int(j), int(distances[offset, j])))
    for i, j, distance in candidate_indices:
        a, b = records[i], records[j]
        first, second = sorted([a, b], key=lambda x: x["image_id"])
        ssim = (
            structural_similarity_224(image_root / first["image_id"], image_root / second["image_id"])
            if compute_ssim
            else float("nan")
        )
        pairs.append(
            {
                "image_id_a": first["image_id"],
                "image_id_b": second["image_id"],
                "split_a": first["split"],
                "split_b": second["split"],
                "patient_id_a": first["patient_id"],
                "patient_id_b": second["patient_id"],
                "grade_a": first["grade"],
                "grade_b": second["grade"],
                "phash_a": first["phash"],
                "phash_b": second["phash"],
                "hamming_distance": distance,
                "within_report_threshold_le4": distance <= config.report_distance,
                "ssim_224": ssim,
                "review_required": bool(distance <= config.report_distance or ssim >= config.ssim_review_threshold),
                "reviewer": "",
                "decision": "UNDECIDED",
                "rationale": "",
                "primary_policy": "TEAM_DECISION_REQUIRED",
                "sensitivity_policy": "Exclude val/test side of confirmed near-duplicates in sensitivity analysis.",
            }
        )
    columns = [
        "image_id_a", "image_id_b", "split_a", "split_b", "patient_id_a", "patient_id_b",
        "grade_a", "grade_b", "phash_a", "phash_b", "hamming_distance",
        "within_report_threshold_le4", "ssim_224", "review_required", "reviewer",
        "decision", "rationale", "primary_policy", "sensitivity_policy",
    ]
    result = pd.DataFrame(pairs, columns=columns)
    if not result.empty:
        assert not result.duplicated(["image_id_a", "image_id_b"]).any()
        assert (result["split_a"] != result["split_b"]).all()
    return result


def auto_test_patient_overlap(root: Path, canonical: pd.DataFrame) -> dict:
    """Count auto_test patients per K3 split. auto_test stays excluded."""
    folder = root / "auto_test"
    if not folder.is_dir():
        return {"auto_test_present": False}
    files = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    patients = {m.group(1) for p in files if (m := re.match(r"^(\d+)", p.name))}
    result = {
        "auto_test_present": True,
        "files": len(files),
        "unique_sha256": len({sha256_file(p) for p in files}),
        "patients": len(patients),
    }
    for split in ("train", "val", "test"):
        ids = set(canonical.loc[canonical["split"].eq(split), "patient_id"].astype(str))
        result[f"patients_shared_with_{split}"] = len(patients & ids)
    return result


def load_k4_flags(path: Path) -> tuple[list[str], list[str]]:
    """Read k4_flag_ids.csv -> (k3_near_duplicate ids, cross_grade_lookalike ids)."""
    flags = pd.read_csv(path, dtype=str).fillna("")
    known = {"k3_near_duplicate", "cross_grade_lookalike"}
    unknown = set(flags["flag_type"]) - known
    assert not unknown, f"Unknown flag_type values: {sorted(unknown)}"
    near = flags.loc[flags["flag_type"].eq("k3_near_duplicate"), "image_id"].tolist()
    lookalike = flags.loc[flags["flag_type"].eq("cross_grade_lookalike"), "image_id"].tolist()
    return near, lookalike


def parse_k4_grade(path: Path, root: Path) -> int:
    """Parse K4 grade only from known folder/filename grade tokens.

    Deliberately does not match a bare G<digit> inside arbitrary filenames
    (for example IMG2.png), because that can silently mislabel images.
    """
    relative = path.relative_to(root)
    names = {"normal": 0, "doubtful": 1, "mild": 2, "moderate": 3, "severe": 4}
    # 1) Grade folder component, e.g. 0Normal/, Normal/, 2/, Grade_2/
    for part in relative.parts[:-1]:
        lowered = part.lower()
        match = re.fullmatch(r"([0-4])(normal|doubtful|mild|moderate|severe)", lowered)
        if match:
            return int(match.group(1))
        if lowered in names:
            return names[lowered]
        match = re.fullmatch(r"(?:grade|kl)[_-]?([0-4])", lowered)
        if match:
            return int(match.group(1))
        if re.fullmatch(r"[0-4]", lowered):
            return int(lowered)
    # 2) Known filename prefix, e.g. NormalG0 (487).png, 0Normal_123.png
    filename = relative.name
    match = re.match(r"(Normal|Doubtful|Mild|Moderate|Severe)G([0-4])(?:\D|$)", filename, re.IGNORECASE)
    if match:
        return int(match.group(2))
    match = re.match(r"([0-4])(Normal|Doubtful|Mild|Moderate|Severe)(?:\D|$)", filename, re.IGNORECASE)
    if match:
        return int(match.group(1))
    raise ValueError(f"Cannot safely parse K4 grade from {relative}; inspect folder naming and update parser explicitly")


def pixel_hash(path: Path) -> str:
    with Image.open(path) as image:
        # Hash the native 16-bit values: two different 16-bit X-rays must never
        # look identical because of an 8-bit conversion.
        native = image.mode.startswith("I") or image.mode == "F"
        array = np.asarray(image if native else image.convert("L"))
    header = f"{array.shape}:{array.dtype}:".encode()
    return sha256_bytes(header + array.tobytes())


def scan_k4_expert(root: Path, expert: str) -> pd.DataFrame:
    rows = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        relative = path.relative_to(root).as_posix()
        width, height, mode, non_blank = image_metadata(path)
        rows.append(
            {
                "expert": expert,
                "image_id": relative,
                "filename": path.name,
                "grade": parse_k4_grade(path, root),
                "file_hash": sha256_file(path),
                "pixel_hash": pixel_hash(path),
                "width": width,
                "height": height,
                "mode": mode,
                "non_blank": non_blank,
            }
        )
    if not rows:
        raise ValueError(f"No K4 images found under {root}")
    return assign_copy_status(pd.DataFrame(rows), ["expert", "file_hash"])


def build_k4_manifest(
    expert_i: pd.DataFrame,
    expert_ii: pd.DataFrame,
    k3_manifest: Optional[pd.DataFrame] = None,
    proven_k3_near_duplicate_ids: Optional[Iterable[str]] = None,
    cross_grade_lookalike_ids: Optional[Iterable[str]] = None,
    strict_expected: bool = True,
) -> pd.DataFrame:
    """Build one-row-per-unique-Expert-I-image K4 manifest.

    Primary recommendation: one canonical copy per unique Expert-I SHA-256
    (1,633 before proven exclusions), Expert-I grade. Expert disagreement and
    look-alikes are flagged for sensitivity analysis, not silently removed
    from primary. Proven exact K3 overlap and cross-grade identical-pixel
    groups are excluded from primary with reasons.
    """
    if strict_expected:
        for frame, label in [(expert_i, "Expert-I"), (expert_ii, "Expert-II")]:
            assert len(frame) == 1650, (label, len(frame))
            assert frame["file_hash"].nunique() == 1633, label

    i_grades_by_hash = expert_i.groupby("file_hash")["grade"].agg(lambda x: sorted(set(x))).to_dict()
    ii_by_hash = expert_ii.groupby("file_hash")["grade"].agg(lambda x: sorted(set(x))).to_dict()
    ii_count = expert_ii["file_hash"].value_counts().to_dict()
    i_count = expert_i["file_hash"].value_counts().to_dict()
    canonical_i = expert_i.loc[expert_i["copy_status"].eq("canonical")].copy()
    k3_hashes = set(k3_manifest["file_hash"]) if k3_manifest is not None else set()
    near_ids = set(proven_k3_near_duplicate_ids or [])
    lookalike_ids = set(cross_grade_lookalike_ids or [])

    # A flag that matches nothing must stop the run, never be ignored silently.
    canonical_id_by_hash = dict(zip(canonical_i["file_hash"], canonical_i["image_id"]))
    hash_by_id = dict(zip(expert_i["image_id"], expert_i["file_hash"]))
    unmatched = sorted((near_ids | lookalike_ids) - set(hash_by_id))
    assert not unmatched, (
        "Flag IDs not found in Expert-I (use e.g. '3Moderate/ModerateG3 (72).png'): "
        f"{unmatched}"
    )
    near_ids = {canonical_id_by_hash[hash_by_id[x]] for x in near_ids}
    lookalike_ids = {canonical_id_by_hash[hash_by_id[x]] for x in lookalike_ids}
    blank = canonical_i.loc[~canonical_i["non_blank"].astype(bool), "image_id"].tolist()
    assert not blank, f"Blank K4 images after decoding: {blank}"

    rows = []
    for row in canonical_i.itertuples(index=False):
        grades_ii = ii_by_hash.get(row.file_hash, [])
        grade_ii = grades_ii[0] if len(grades_ii) == 1 else np.nan
        rows.append(
            {
                "image_id": row.image_id,
                "canonical_filename": row.filename,
                "sha256": row.file_hash,
                "pixel_hash": row.pixel_hash,
                "grade_I": int(row.grade),
                "grade_II": grade_ii,
                "expert_II_grades": ";".join(map(str, grades_ii)),
                "expert_I_grades": ";".join(map(str, i_grades_by_hash[row.file_hash])),
                "cross_grade_exact_duplicate_I": len(i_grades_by_hash[row.file_hash]) > 1,
                "cross_grade_exact_duplicate_II": len(grades_ii) > 1,
                "experts_agree": bool(len(grades_ii) == 1 and grades_ii[0] == row.grade),
                "copy_count_I": int(i_count[row.file_hash]),
                "copy_count_II": int(ii_count.get(row.file_hash, 0)),
                "is_canonical": True,
                "width": row.width,
                "height": row.height,
                "mode": row.mode,
                "in_k3_exact": row.file_hash in k3_hashes,
                "k3_near_duplicate_flag": row.image_id in near_ids,
                "cross_grade_lookalike_flag": row.image_id in lookalike_ids,
            }
        )
    manifest = pd.DataFrame(rows).sort_values(["grade_I", "image_id"], kind="mergesort").reset_index(drop=True)

    # Identical decoded pixels with conflicting Expert-I grades cannot have one
    # trustworthy primary label; exclude the whole group from primary.
    pixel_grade_counts = manifest.groupby("pixel_hash")["grade_I"].nunique()
    conflicting_pixels = set(pixel_grade_counts[pixel_grade_counts > 1].index)
    manifest["identical_pixel_conflict"] = manifest["pixel_hash"].isin(conflicting_pixels)
    # Same pixels saved as different files: SHA-256 is unique but the X-ray is
    # not. Flagged only; whether primary keeps one per group is a team decision.
    manifest["pixel_group_size"] = manifest.groupby("pixel_hash")["image_id"].transform("size")
    manifest["is_repeat_pixel_copy"] = manifest.duplicated("pixel_hash", keep="first")

    reasons_primary = []
    reasons_sensitivity = []
    for row in manifest.itertuples(index=False):
        primary = []
        if row.in_k3_exact:
            primary.append("proven_exact_k3_overlap")
        if row.identical_pixel_conflict:
            primary.append("cross_grade_identical_pixel_conflict")
        if row.cross_grade_exact_duplicate_I or row.cross_grade_exact_duplicate_II:
            primary.append("cross_grade_exact_duplicate_conflict")
        sensitivity = list(primary)
        if row.copy_count_I > 1:
            sensitivity.append("had_exact_copies_strict_singleton_only")
        if not row.experts_agree:
            sensitivity.append("expert_disagreement_or_unmatched")
        if row.k3_near_duplicate_flag:
            sensitivity.append("k3_near_duplicate_flag")
        if row.cross_grade_lookalike_flag:
            sensitivity.append("cross_grade_lookalike_flag")
        reasons_primary.append(";".join(primary))
        reasons_sensitivity.append(";".join(sensitivity))
    manifest["exclude_reason_primary"] = reasons_primary
    manifest["exclude_reason_sensitivity"] = reasons_sensitivity
    manifest["include_primary"] = manifest["exclude_reason_primary"].eq("")
    manifest["include_sensitivity_strict"] = manifest["exclude_reason_sensitivity"].eq("")
    manifest["feature_row"] = np.arange(len(manifest), dtype=int)
    manifest["identical_feature_group"] = ""
    manifest["cross_grade_feature_conflict"] = False
    manifest["feature_conflict_policy"] = "TEAM_DECISION_REQUIRED_IF_PRESENT"
    assert manifest["image_id"].is_unique and manifest["sha256"].is_unique
    if strict_expected:
        assert len(manifest) == 1633, len(manifest)
        # Guard against wrong roots/parsing passing silently.
        assert manifest["grade_II"].notna().mean() > 0.98, "Expert-I/II hash match rate unexpectedly low"
        singleton = manifest.loc[(manifest["copy_count_I"] == 1) & (manifest["copy_count_II"] == 1)]
        assert len(singleton) == 1618, len(singleton)
        assert int(singleton["experts_agree"].sum()) == 1607
    return manifest


def k4_agreement_stats(manifest: pd.DataFrame) -> dict:
    singleton = manifest.loc[(manifest["copy_count_I"] == 1) & (manifest["copy_count_II"] == 1)].copy()
    singleton = singleton.dropna(subset=["grade_II"])
    n = len(singleton)
    agree = int((singleton["grade_I"] == singleton["grade_II"]).sum())
    # Cohen kappa from observed/marginal agreement.
    po = agree / n if n else float("nan")
    pe = 0.0
    for grade in range(5):
        pe += (singleton["grade_I"].eq(grade).mean() * singleton["grade_II"].eq(grade).mean())
    kappa = (po - pe) / (1 - pe) if n and pe < 1 else float("nan")
    return {"singleton_hashes": n, "agree": agree, "disagree": n - agree,
            "agreement_rate": po, "cohen_kappa": float(kappa)}


def flag_identical_feature_conflicts(
    manifest: pd.DataFrame, feature_npz: Path, id_column: str = "image_id"
) -> pd.DataFrame:
    """Flag identical feature vectors; never collapse rows silently."""
    features, labels, ids = load_npz(feature_npz)
    by_id = {image_id: i for i, image_id in enumerate(ids)}
    out = manifest.copy()
    row_hashes = []
    for image_id in out[id_column].astype(str):
        if image_id not in by_id:
            row_hashes.append("")
        else:
            row = np.ascontiguousarray(features[by_id[image_id]], dtype=np.float32)
            row_hashes.append(sha256_bytes(row.tobytes()))
    out["feature_row_sha256"] = row_hashes
    valid = out["feature_row_sha256"].ne("")
    group_sizes = out.loc[valid].groupby("feature_row_sha256").size()
    duplicate_hashes = set(group_sizes[group_sizes > 1].index)
    grade_counts = out.loc[valid].groupby("feature_row_sha256")["grade_I"].nunique()
    conflict_hashes = set(grade_counts[grade_counts > 1].index)
    out["identical_feature_group"] = out["feature_row_sha256"].where(
        out["feature_row_sha256"].isin(duplicate_hashes), ""
    )
    out["cross_grade_feature_conflict"] = out["feature_row_sha256"].isin(conflict_hashes)
    # Strict sensitivity excludes whole conflict groups; primary policy remains
    # a documented team decision, so primary inclusion is not changed here.
    conflict = out["cross_grade_feature_conflict"]
    out.loc[conflict, "include_sensitivity_strict"] = False
    existing = out.loc[conflict, "exclude_reason_sensitivity"].fillna("")
    out.loc[conflict, "exclude_reason_sensitivity"] = [
        (value + ";" if value else "") + "cross_grade_identical_feature_conflict"
        for value in existing
    ]
    return out


def library_versions() -> dict[str, str]:
    versions = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}
    for module_name, label in [
        ("sklearn", "scikit-learn"),
        ("skimage", "scikit-image"),
        ("PIL", "Pillow"),
        ("scipy", "scipy"),
    ]:
        try:
            module = __import__(module_name)
            versions[label] = getattr(module, "__version__", "installed")
        except Exception:
            versions[label] = "NOT_INSTALLED"
    return versions


def artifact_destination(name: str) -> tuple[str, str]:
    lower = name.lower()
    if lower.endswith((".npz", ".pkl")):
        return "private_hf", "large_artifact"
    if lower in {"feature_names.txt", "selected_feature_indices.csv", "transform_metadata.json"}:
        return "github_data", "transform_metadata"
    if "manifest" in lower or "image_ids" in lower or "phash" in lower:
        return "github_data", "manifest_or_audit"
    if lower.endswith((".ipynb", ".py", ".md", ".txt", ".json", ".csv", ".png")):
        return "github_data", "proof_or_documentation"
    return "TO_CLASSIFY", ""


def build_inventory(entries: Sequence[dict], base_dir: Optional[Path] = None) -> pd.DataFrame:
    rows = []
    for entry in entries:
        path = Path(entry["path"])
        if base_dir is not None and not path.is_absolute():
            path = base_dir / path
        assert path.is_file() and path.stat().st_size > 0, f"Missing/empty artifact: {path}"
        rows.append(
            {
                "artifact_name": entry.get("artifact_name", path.name),
                "role": entry.get("role", artifact_destination(path.name)[1]),
                "destination": entry.get("destination", artifact_destination(path.name)[0]),
                "relative_path": entry.get("relative_path", path.name),
                "location": entry.get("location", "TO_FILL_AFTER_UPLOAD"),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "row_count": entry.get("row_count", ""),
                "shape": entry.get("shape", ""),
                "access": entry.get("access", "TO_FILL"),
                "library_versions": json.dumps(library_versions(), sort_keys=True),
            }
        )
    return pd.DataFrame(rows)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def command_k3(args: argparse.Namespace) -> None:
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = scan_k3(Path(args.k3_root))
    assert_raw_k3(raw, strict_expected=not args.no_strict)
    raw.to_csv(out / "split_manifest_all_files.csv", index=False)
    canonical = canonical_k3(raw)
    assert_canonical_k3(canonical, strict_expected=not args.no_strict)
    canonical.to_csv(out / "split_manifest.csv", index=False)
    write_split_ids(canonical, out)
    summary = {
        "raw_files": len(raw),
        "canonical_images": len(canonical),
        "split_counts": canonical["split"].value_counts().to_dict(),
        "grade_counts": {str(k): int(v) for k, v in canonical["grade"].value_counts().sort_index().items()},
        "patient_overlap": 0,
        "auto_test": "excluded from every split",
        "auto_test_overlap": auto_test_patient_overlap(Path(args.k3_root), canonical),
    }
    write_json(out / "k3_manifest_summary.json", summary)
    print(json.dumps(summary, indent=2))


def command_features(args: argparse.Namespace) -> None:
    manifest = pd.read_csv(args.manifest, dtype={"image_id": str, "patient_id": str})
    out = Path(args.output_dir)
    for split in ("train", "val", "test"):
        part = manifest.loc[manifest["split"].eq(split)].reset_index(drop=True)
        path = extract_manifest_features(part, Path(args.k3_root), out / f"kneeKL224_{split}_features.npz")
        print(split, verify_feature_npz(path, part))


def command_transform(args: argparse.Namespace) -> None:
    metadata = fit_transform_artifacts(
        Path(args.train_npz), Path(args.val_npz), Path(args.test_npz), Path(args.output_dir)
    )
    print(json.dumps(metadata, indent=2))


def command_phash(args: argparse.Namespace) -> None:
    manifest = pd.read_csv(args.manifest, dtype={"image_id": str, "patient_id": str})
    pairs = phash_cross_split_pairs(manifest, Path(args.k3_root))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(args.output, index=False)
    print(f"Cross-split pHash candidate pairs <=5: {len(pairs)}")
    print(f"Within report threshold <=4: {int(pairs['within_report_threshold_le4'].sum()) if len(pairs) else 0}")
    print("Decisions remain UNDECIDED until reviewer/team policy is recorded.")


def command_k4(args: argparse.Namespace) -> None:
    expert_i = scan_k4_expert(Path(args.expert_i_root), "MedicalExpert-I")
    expert_ii = scan_k4_expert(Path(args.expert_ii_root), "MedicalExpert-II")
    k3 = pd.read_csv(args.k3_manifest, dtype={"image_id": str}) if args.k3_manifest else None
    near_ids = []
    lookalike_ids = []
    if args.flag_ids_csv:
        near_ids, lookalike_ids = load_k4_flags(Path(args.flag_ids_csv))
    manifest = build_k4_manifest(
        expert_i, expert_ii, k3,
        proven_k3_near_duplicate_ids=near_ids,
        cross_grade_lookalike_ids=lookalike_ids,
        strict_expected=not args.no_strict,
    )
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    expert_i.to_csv(out / "k4_expert_i_all_files.csv", index=False)
    expert_ii.to_csv(out / "k4_expert_ii_all_files.csv", index=False)
    manifest.to_csv(out / "k4_manifest.csv", index=False)
    print(f"K4 unique Expert-I images: {len(manifest)}")
    print(f"Primary included: {int(manifest['include_primary'].sum())}")
    print(f"Strict sensitivity included: {int(manifest['include_sensitivity_strict'].sum())}")
    print("No K4 model evaluation was run.")


def command_inventory(args: argparse.Namespace) -> None:
    entries = []
    for item in args.files:
        path = Path(item)
        entries.append({"path": str(path), "artifact_name": path.name, "relative_path": path.name})
    inventory = build_inventory(entries)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    inventory.to_csv(args.output, index=False)
    print(inventory.to_string(index=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("k3-manifest")
    p.add_argument("--k3-root", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--no-strict", action="store_true", help="Synthetic/small fixture only")
    p.set_defaults(func=command_k3)

    p = sub.add_parser("features")
    p.add_argument("--k3-root", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--output-dir", required=True)
    p.set_defaults(func=command_features)

    p = sub.add_parser("transform")
    p.add_argument("--train-npz", required=True)
    p.add_argument("--val-npz", required=True)
    p.add_argument("--test-npz", required=True)
    p.add_argument("--output-dir", required=True)
    p.set_defaults(func=command_transform)

    p = sub.add_parser("phash")
    p.add_argument("--k3-root", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True)
    p.set_defaults(func=command_phash)

    p = sub.add_parser("k4-manifest")
    p.add_argument("--expert-i-root", required=True)
    p.add_argument("--expert-ii-root", required=True)
    p.add_argument("--k3-manifest")
    p.add_argument("--flag-ids-csv", help="CSV with image_id,flag_type,evidence; flag_type k3_near_duplicate/cross_grade_lookalike")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--no-strict", action="store_true", help="Synthetic/small fixture only")
    p.set_defaults(func=command_k4)

    p = sub.add_parser("inventory")
    p.add_argument("--output", required=True)
    p.add_argument("files", nargs="+")
    p.set_defaults(func=command_inventory)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())

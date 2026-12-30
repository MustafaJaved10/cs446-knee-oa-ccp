# CS446 data folder: Member 1, Data and Features

Amina Irfan (F2024266606). Coursework only, not for diagnosis.

This folder holds the code, manifests, audit tables and report for Task A. It does not hold the datasets.

## Results of the real-data run, 30 December 2026

| Item | Value |
|---|---:|
| K3 unique images | 8,260 |
| K3 train / validation / test | 5,778 / 826 / 1,656 |
| Patients shared between splits | 0 |
| Features per image | 26,274 |
| PCA components (95.08% variance) | 187 |
| K4 unique Expert-I images | 1,633 |
| K4 primary set, needs team approval | 1,627 |
| K4 strict subset | 1,587 |

Seven K4 look-alikes still need a team decision. If all are removed, the strict subset becomes 1,580. See Section 8 of the report.

## Folders

- `code/`: pipeline, upload script, synthetic smoke test and pinned requirements
- `notebooks/`: the three Colab notebooks with their real outputs
- this folder: manifests, split IDs and audit tables, listed below
- `report/`: report in Word, PDF and Markdown, with figures

## Data tables

| File | Content |
|---|---|
| `split_manifest.csv` | 8,260 K3 images used, with patient, grade, split and SHA-256 |
| `split_manifest_all_files.csv` | All 8,263 K3 files, including three extra copies |
| `train_image_ids.csv`, `val_image_ids.csv`, `test_image_ids.csv` | IDs in feature-row order |
| `k3_manifest_summary.json` | K3 counts |
| `k3_phash_cross_split_pairs.csv` | 222 K3 look-alike candidates, decisions still open |
| `k4_manifest.csv` | 1,633 unique K4 images with primary and strict flags |
| `k4_expert_i_all_files.csv`, `k4_expert_ii_all_files.csv` | All 1,650 files per expert |
| `k4_flag_ids.csv` | 19 K4 images flagged in review |
| `k4_near_duplicate_recheck.csv` | K4 look-alikes from correctly read images, decisions still open |
| `k4_16bit_check.csv` | Brightness check of the 80 16-bit files |
| `feature_names.txt`, `selected_feature_indices.csv`, `transform_metadata.json` | Feature and transform details |
| `artifact_inventory.csv`, `hf_upload_inventory.csv` | Sizes and SHA-256 values |

## Provenance

- Download dates, K3 archive name and archive SHA-256: not available
- K4 archives: `MedicalExpert-I.rar`, `MedicalExpert-II.rar`
- Split: the train, validation and test folders in `kneeKL224` were used as found. No new split was made, so there is no seed.

## Large files

The 16 feature and model files are in the private Hugging Face dataset `cs446-knee-oa-artifacts/member1-features`. Sizes and SHA-256 values are in `hf_upload_inventory.csv`.

## Datasets (CC BY 4.0)

- K3: Chen, P. Knee Osteoarthritis Severity Grading Dataset, V1. DOI 10.17632/56rmx5bjcr.1
- K4: Gornale, S., and Patravali, P. Digital Knee X-ray Images, V1. DOI 10.17632/t9ndx37v5h.1

## Rules for the team

- Do not upload dataset images or archives here.
- Do not tune or select models on K3 test or K4.
- Refit the selector, scaler, PCA and SMOTE inside each cross-validation fold.
- Do not use old K4 feature files. 80 K4 images are 16-bit and the old code damaged them.

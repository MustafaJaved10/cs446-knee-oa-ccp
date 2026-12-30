# CS446 Machine Learning — Section A: Data and Features (Member 1)

Knee osteoarthritis severity grading (KL 0 to 4) from X-rays  
CS446 project, Member 1 (Data and Feature Lead, Task A)  
Prepared by: Amina Irfan (F2024266606) | 30 December 2026

> **Status: checked on the real data, 30 December 2026.** The clean notebook ran from start to finish on the real K3 and K4 images, and every strict check passed. All 16 feature and model files are in the private Hugging Face repo, and each SHA-256 matches. The team still has to approve the K4 test set and review the look-alike pairs before the data are frozen.

## Summary

Counts, splits, features, ANOVA, scaling, PCA, pHash pairs and K4 lists come from the clean real-data run. Feature-selection scores, clustering, t-SNE, SMOTE and CLAHE come from the original notebook and were not rerun.

Task A gives the team one audited data definition, a patient-disjoint K3 split, and handcrafted features so models are compared fairly.

- K3 contains 8,263 files and 8,260 unique images after three exact duplicate `(1)` copies in test are excluded by canonical-copy policy.
- The earlier clean manifest was wrong: it kept the three `(1)` IDs and dropped canonical `9004184R.png`, `9810692L.png`, and `9967294L.png`; `test_image_ids_clean.csv` had 1,653 IDs. **Do not use those old clean files.** The corrected code rebuilds `split_manifest.csv` from canonical rows only and asserts 8,260 rows, test 1,656, no `(1)` IDs, and the canonical three present.
- K3 has 4,130 patients; train/validation/test patient counts are 2,889/413/828 with zero pairwise patient overlap in the supplied audit.
- Each image has 26,274 handcrafted features: HOG 26,244, LBP 10, GLCM 4, intensity histogram 16.
- The supplied train feature NPZ lacked embedded `image_ids`. Corrected feature files must contain `features`, `labels`, and `image_ids` in exact manifest order for train, validation, test, and K4.
- ANOVA/StandardScaler/PCA were fitted on train only in the supplied work; 187 PCs retained 95.082% variance. Saved full-train transformers must not be reused inside cross-validation folds.
- K4 Expert-I and Expert-II each contain 1,650 files and 1,633 unique SHA-256 images. Recommended primary external set: one copy per unique Expert-I image, minus 6 images whose identical pixels carry two different grades: 1,627 images. The strict sensitivity subset is 1,587, not the earlier 1,577. A later search suggests removing 7 more look-alikes, which would give 1,580 (Section 8).
- 80 of the 1,650 Expert-I files are 16-bit. The old code turned most of each picture white, so their old features were wrong. The clean run reads them correctly (Section 8).
- Preliminary Random Forest evaluations were already run on K3 test and K4. This is a protocol deviation/exposure: results are preliminary only and must not be used for tuning, preprocessing choices, thresholds, or model selection.

## 1. Datasets and provenance

K3 is the Knee Osteoarthritis Severity Grading Dataset by Pingjun Chen, organised from the Osteoarthritis Initiative (OAI), DOI `10.17632/56rmx5bjcr.1`. K4 is Digital Knee X-ray Images by Shivanand Gornale and Pooja Patravali, DOI `10.17632/t9ndx37v5h.1`, with Expert-I and Expert-II grades. Both Mendeley records were reported as CC BY 4.0 and checked on 29 December 2026.

**Download record.** The download dates, the K3 archive name and the archive SHA-256 values were not recorded. The files themselves are identified by the SHA-256 of every image in `split_manifest_all_files.csv` and the K4 all-files tables. The train, validation and test folders were used as found in `kneeKL224`; the notebooks contain no step that makes a new split.

The runs do show these: K3 folder `ClsKLData/kneeKL224`; K4 archives `MedicalExpert-I.rar` and `MedicalExpert-II.rar`; Python 3.13, NumPy 2.4.6, SciPy 1.16.3, scikit-image 0.25.2, scikit-learn 1.6.1, pandas 2.2.3, Pillow 13.0.0.

The K3 299x299 folder shares 9,786 filenames with the 224x224 folder, all with matching grades. It is part of K3, not an external test set, and must never be used as K4.

The extra `auto_test` folder is excluded because all 811 of its patients are also in the K3 test split (confirmed in the clean run). It shares no patients with train or validation. Its two reported counts are both correct: 1,533 files in the 224 folder, which include 7 exact extra copies, and 1,526 in the 299 folder.

![Figure 1. One K3 training image from each KL grade, 0 to 4. Image credit: Chen, Mendeley Data, CC BY 4.0.](figures/k3_sample_grades.png "15.5")

## 2. Data audit

| Check | K3 train/val/test | K4 Expert-I |
|---|---:|---:|
| Files found | 8,263 | 1,650 |
| Extra exact copies (SHA-256) | 3, all in test | 17, in 15 groups |
| Unique images | 8,260 | 1,633 |
| Unreadable files in supplied audit | 0 | 0 |
| Image size | 224x224 all files | 300x162 (1,455 unique images) and 640x161 (178) |
| Colour mode | Grayscale | RGB files of grey images (1,564) and 16-bit grayscale (69) |
| Patient ID in filename | Yes, with L/R side | No |
| Age/sex metadata | Not in download | Not in download |

K3 is imbalanced: KL0 is 39.4% and KL4 is 3.0%. Accuracy alone can therefore hide severe-case failure; QWK, MCC, balanced accuracy, and per-grade/KL4 recall must be reported by the evaluation lead.

## 3. Canonical K3 split and leakage checks

| Split | KL0 | KL1 | KL2 | KL3 | KL4 | Images | Patients |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 2,286 | 1,046 | 1,516 | 757 | 173 | 5,778 | 2,889 |
| Validation | 328 | 153 | 212 | 106 | 27 | 826 | 413 |
| Test | 639 | 296 | 447 | 223 | 51 | 1,656 | 828 |
| Total | 3,253 | 1,495 | 2,175 | 1,086 | 251 | 8,260 | 4,130 |

![Figure 2. K3 images per KL grade in each split, from the clean run. KL4 is rare in all three.](figures/k3_grades_by_split.png "15.5")

Canonical policy: for each SHA-256 group keep exactly one canonical filename, explicitly penalising `(1)` duplicate-copy names; never use row-order `drop_duplicates(keep='first')`. The corrected assertions require unique image IDs/hashes, no `(1)` IDs, canonical three present, exact split/grade/patient counts, and zero patient overlap.

Patient disjointness does not prove zero leakage. Near-duplicate images from different patients can still make validation/test easier. The pHash audit was therefore recomputed on the canonical manifest, and each pair must be decided.

### Near-duplicate audit and unresolved policy

The clean run found 222 cross-split pHash candidate pairs: train-test 125, train-validation 73, validation-test 24. Of these, 12 are at distance 2 and 210 at distance 4. The original run listed 223 because it still included the three extra `(1)` copies. The code used <=5 and the earlier report said <=4, but both give the same pairs: this hash always has 32 ones in 64 bits, so distances are always even.

26 pairs have SSIM of at least 0.80. The original notebook marked them all "Near-duplicate" with one line of code, with no note for each pair, while the earlier report called them look-alikes. No pair shares a patient. Each pair still needs a named reviewer, a decision and a reason.

Method used: DCT pHash, `hash_size=8`, `highfreq_factor=4` (32x32 resize, top-left 8x8 DCT, median threshold), candidate Hamming distance <=5; SSIM on 224x224 grayscale arrays with `data_range=1.0`. The pair CSV includes IDs, splits, patients, grades, hashes, distance, SSIM, reviewer, decision, rationale, primary policy, and sensitivity policy. **Team decision required before freeze:** keep patient-disjoint look-alikes in primary with limitation disclosed, remove validation/test side of confirmed near-duplicates, and/or report sensitivity analysis. Do not claim zero leakage from patient overlap alone.

Between K3 and K4, supplied SHA-256 checking found zero exact matches against all K3. Two K4 images were marked as K3 near-duplicates after visual review: `ModerateG3 (72)` against train `9076604L` (distance 2, SSIM 0.852) and `SevereG4 (24)` against validation `9127180L` (distance 0, SSIM 0.957). Both are now listed in `k4_flag_ids.csv`.

## 4. Preprocessing

Every image uses the same steps: convert to grayscale, resize to 224x224 with PIL, and divide by 255. 16-bit files are first scaled to 8 bits by their bit depth. K3 values do not change. CNN preprocessing must be documented consistently; any different CNN resize/normalisation must be justified and kept identical across splits.

CLAHE (clip limit 2.0, 8x8 tiles) was tested in supplied work; validation QWK of a logistic regression fell from 0.509 to 0.488, so CLAHE was not adopted. This is validation evidence only and must not be revisited using test/K4.

![Figure 3. A K3 image before and after CLAHE. CLAHE lowered validation QWK, so it was not used.](figures/clahe_example.png "10")

## 5. Handcrafted features

| Group | Settings | Values |
|---|---|---:|
| HOG | 9 orientations, 8x8 pixels/cell, 2x2 cells/block, L2-Hys | 26,244 |
| LBP | P=8, R=1, uniform, density histogram, 10 bins | 10 |
| GLCM | contrast/correlation/energy/homogeneity; distance 1, angle 0, levels 256, symmetric, normed | 4 |
| Intensity histogram | 16 bins, range [0,1], density | 16 |
| Total |  | 26,274 |

**Limitation — HOG dominance:** HOG is 26,244 of 26,274 values (99.89%). LBP/GLCM/histogram can be almost invisible unless selection/scaling/block weighting gives them influence. GLCM uses one distance/angle and LBP one radius, so texture is sampled narrowly. These choices are retained for comparability with supplied work, but the report must not claim balanced multi-scale texture representation. Any improvement must be chosen on train/validation only.

Schema of every new NPZ: `features` float32 `(n,26274)`, `labels` int64 `(n,)`, `image_ids` unicode `(n,)`, exact manifest order. The old train NPZ without IDs must not be “repaired” by assuming row order; regenerate or independently prove alignment, then verify IDs/labels against the canonical manifest.

The joint-space intensity profile is excluded from the final feature package. The notebook built two versions, both for train only: 32 values (16 horizontal and 16 vertical bands, the saved file) and later 16 values (8 and 8). Neither exists for validation, test or K4.

## 6. Scaling, feature selection, PCA, clustering

Supplied validation comparison: Random Forest selection + MinMaxScaler QWK 0.554; ANOVA + StandardScaler QWK 0.549. Both used a class-weighted logistic regression. The 0.005 gap is too small to call a real difference on one 826-image validation set. ANOVA k=500 was compared at fixed k across methods; no k-sensitivity curve was supplied, so k=500 is a pragmatic frozen choice, not a proven optimum.

![Figure 4. Validation QWK of each selection method and scaler. The dark bar is the frozen choice.](figures/feature_selection_qwk.png "13")

| Method | Scaler | Features | QWK | Macro-F1 | KL4 recall |
|---|---|---:|---:|---:|---:|
| Random forest | MinMax | 500 | 0.554 | 0.443 | 0.741 |
| ANOVA (used) | Standard | 500 | 0.549 | 0.430 | 0.593 |
| L1 logistic | Standard | 455 | 0.527 | 0.418 | 0.556 |
| Random forest | Standard | 500 | 0.525 | 0.455 | 0.667 |
| RFE | Standard | 250 | 0.523 | 0.420 | 0.593 |
| RFE | MinMax | 250 | 0.514 | 0.393 | 0.556 |
| ANOVA | MinMax | 500 | 0.509 | 0.400 | 0.593 |
| Mutual information | MinMax | 500 | 0.499 | 0.388 | 0.519 |
| Mutual information | Standard | 500 | 0.499 | 0.397 | 0.481 |
| L1 logistic | MinMax | 231 | 0.492 | 0.401 | 0.741 |

Corrected transform artifacts: ANOVA `SelectKBest(f_classif,k=500)`, `StandardScaler`, and `PCA(n_components=187, random_state=42)` fitted on train only; selected indices, feature names, ANOVA scores, metadata, and transformed NPZs with IDs are saved. 187 components keep 95.082% of the variance, the same as the original run. **Cross-validation rule:** refit selector/scaler/PCA and SMOTE inside each training fold; never reuse full-train fitted objects for CV estimates.

PCA/clustering supplied results: 149/187/274 components for about 90/95/99% variance; k-means/GMM ARI about 0.026-0.048, near chance. Clusters do not match KL grades. t-SNE used perplexity 30, PCA initialisation, automatic learning rate and seed 42. The first plot used 149 PCs and all 5,778 train images. t-SNE is a picture, not quantitative evidence.

![Figure 5. Cumulative PCA variance: 149 components reach 90% and 187 reach 95%.](figures/pca_cumulative_variance.png "10.5")

![Figure 6. First two principal components of the K3 training set. Higher grades lean left, but all grades overlap.](figures/pca_2d_visualization.png "11")

![Figure 7. t-SNE of the K3 training set. There are no separate KL-grade groups.](figures/tsne_visualization.png "11")

| Clustering on PCA features | 149 components, ARI | 187 components, ARI |
|---|---:|---:|
| K-means, 5 clusters | 0.027 | 0.026 |
| Gaussian mixture, 5 clusters | 0.048 | 0.027 |

**Two saved figures must not be used:** `PCA_first_two_components.png` and `TSNE_KL_grades.png` (notebook cells 461 and 462). Both passed unscaled features to a PCA fitted on scaled features. The t-SNE file also used only the first 2,000 rows, which are all KL0 because rows are ordered by grade. The earlier figures `pca_2d_visualization.png` and `tsne_visualization.png` (cells 46 and 47) do not have these faults.

## 7. Class imbalance

KL4 has only 173 training images. Balanced class weights reported from train are approximately KL0 0.506, KL1 1.105, KL2 0.762, KL3 1.527, KL4 6.680. Class weights are the main method. SMOTE was tested on train/validation in supplied work and must remain inside training folds if ever used; synthetic KL4 samples must never enter validation/test/K4.

| Class balancing on validation (logistic regression) | Accuracy | Macro-F1 | KL4 recall |
|---|---:|---:|---:|
| Class weights | 0.41 | 0.40 | 0.67 |
| SMOTE | 0.41 | 0.41 | 0.74 |

Validation has only 27 KL4 images, so this KL4 difference is about two images.

## 8. K4 external test definition

Expert-I and Expert-II each have 1,650 files and 1,633 unique SHA-256 images. On 1,618 singleton hashes in supplied audit, experts agreed on 1,607 (99.32%, kappa 0.9911); disagreements were Expert-I KL0 vs Expert-II KL1. K4 has no patient IDs, so patient-level independence and repeated-patient effects cannot be verified.

**16-bit image fault (fixed).** 80 of the 1,650 Expert-I files (69 unique images) store brightness as 16-bit numbers up to about 57,000. Pillow's `convert('L')` cuts everything above 255 to 255, so between 64% and 100% of each picture became white. Eight files became fully blank and looked "identical" across grades 0, 1 and 3; `NormalG0 (487)` and `ModerateG3 (212)` were removed from the old list for that reason. The clean run scales these files correctly. A check of all 80 gave normal brightness, and ten viewed examples clearly show the knee. All old K4 feature files must be replaced.

![Figure 8. Two 16-bit K4 images. Left: as the old code read them. Right: as the clean run reads them. Image credit: Gornale and Patravali, Mendeley Data, CC BY 4.0.](figures/k4_16bit_before_after.png "13")

**Filename fault in the 1,577 list.** Expert-I and Expert-II use different numbers for the same image: `DoubtfulG1 (48)` in Expert-II is `DoubtfulG1 (42)` in Expert-I. The 17 reviewed pairs were matched by filename across both folders, so 12 unrelated images were removed by mistake. Matched correctly, the pairs cover 17 unique images, not 29.

**Real grade conflicts still in the list.** Three pairs have identical features but different Expert-I grades: `NormalG0 (291)` and `DoubtfulG1 (330)`; `NormalG0 (433)` and `DoubtfulG1 (339)`; `NormalG0 (445)` and `DoubtfulG1 (335)`. The pair search skipped distance 0, so they were never reviewed. A fresh search on correctly read pictures found 22 K4 pairs with different grades, listed in `k4_near_duplicate_recheck.csv`.

| Strict subset | Images |
|---|---:|
| Singleton images in both expert folders | 1,618 |
| Expert disagreements | -11 |
| Images in the 17 reviewed pairs, not already removed | -14 |
| K3 near-duplicates | -2 |
| Identical pixels with two grades, not already removed | -4 |
| Strict subset, confirmed by the clean run | 1,587 |

**Look-alikes still in the strict subset.** The fresh search shows 7 images that are still in the 1,587 list although they closely match an image with a different grade:

| Image in the strict list | Matches | pHash distance | SSIM |
|---|---|---|---:|
| `MildG2 (112)` | `ModerateG3 (130)`, also in the list | 0 | 0.998 |
| `ModerateG3 (130)` | `MildG2 (112)`, also in the list | 0 | 0.998 |
| `MildG2 (220)` | `DoubtfulG1 (442)` | 0 | 0.998 |
| `DoubtfulG1 (337)` | `NormalG0 (316)` | 2 | 0.979 |
| `ModerateG3 (129)` | `MildG2 (146)` | 2 | 0.901 |
| `NormalG0 (489)` | `NormalG0 (496)`, graded KL1 by Expert-II | 2 | 0.868 |
| `NormalG0 (374)` | `DoubtfulG1 (339)` | 0 | 0.710 |

![Figure 9. MildG2 (112) and ModerateG3 (130): the same picture to the eye, graded KL2 and KL3.](figures/k4_same_xray_two_grades.png "10")

`MildG2 (112)` and `ModerateG3 (130)` look like the same X-ray under two grades. If the team confirms all 7, the strict subset becomes 1,580. The primary set stays at 1,627, because look-alikes are flagged there and not removed.

**Matches with K3.** The same search found no new K4 image that copies a K3 image. The two known ones, `ModerateG3 (72)` and `SevereG4 (24)`, were found again. Three weaker matches (SSIM 0.586 to 0.643) look like different knees.

![Figure 10. K3 validation image 9127180L and K4 image SevereG4 (24) in both expert folders. This K4 image is excluded from the strict subset.](figures/k3_k4_near_duplicate.png "12")

**Recommended primary external set:** one copy per unique Expert-I image with the Expert-I label, minus the 6 images in the three grade conflicts: 1,633 - 6 = 1,627, confirmed by the clean run. Expert disagreement and look-alike flags stay in primary and are analysed separately. The team or sir must approve this before final evaluation. 

**Repeated X-rays.** SHA-256 compares files, not pictures. The clean run found 54 files that repeat the exact picture of another "unique" file. The manifest marks them with `is_repeat_pixel_copy`. They stay in primary for now. The team must decide whether to keep one per group.

**Two knees in one image.** The 640x161 files are twice as wide. The two that were viewed, `MildG2 (211)` and `NormalG0 (509)`, show both knees under one grade. 178 unique images have this size. They should be checked, because K3 always shows one knee and resizing to 224x224 squeezes both together.

![Figure 11. MildG2 (211), a 640x161 file that shows both knees under one grade.](figures/k4_two_knees.png "11")

![Figure 12. Share of each KL grade in K3 and in the K4 primary set. K4 has far more KL1 and KL4, which affects external test scores.](figures/k3_k4_grade_share.png "13")

## 9. Preliminary test/K4 exposure disclosure

Member 1 already evaluated Random Forest variants on K3 test and K4 candidate/filtered lists. Reported preliminary values included K3 accuracy about 0.439 with KL4 recall 0 in one fresh run, and K4 accuracy about 0.171. The K4 list behind that figure contained damaged 16-bit images and the filename errors in Section 8, so it should not be quoted as a result. These numbers are **not final results**, are not a basis for model/preprocessing/threshold selection, and must be disclosed as protocol deviation/exposure. No further K3-test/K4 evaluation should be run until the final evaluation protocol is approved. Member 4 owns final benchmark/statistics/calibration/external evaluation.

| Preliminary K3 result (random forest, 300 trees) | Accuracy | Macro-F1 | KL4 recall |
|---|---:|---:|---:|
| Validation, 826 images | 0.437 | 0.184 | 0.000 |
| Test, 1,656 images | 0.439 | 0.188 | 0.000 |

| Actual grade, K3 test | Pred. KL0 | Pred. KL1 | Pred. KL2 | Pred. KL3 | Pred. KL4 |
|---|---:|---:|---:|---:|---:|
| KL0 | 602 | 0 | 37 | 0 | 0 |
| KL1 | 265 | 0 | 30 | 1 | 0 |
| KL2 | 321 | 0 | 124 | 2 | 0 |
| KL3 | 120 | 0 | 102 | 1 | 0 |
| KL4 | 14 | 0 | 36 | 1 | 0 |

This model predicts mostly KL0 and KL2, so its 44% accuracy hides that it misses every KL1 and KL4 case.

## 10. Fairness, ethics, limitations

Neither dataset contains age/sex, so subgroup fairness by age/sex cannot be reported. K3 patient number/side is not a fairness test. X-rays must not be redistributed in GitHub; share code, manifests/IDs, audit CSVs, figures, and private artifacts only. Models are coursework/research demo only, not diagnosis.

Key limitations: download dates and archive names not recorded; look-alike pairs not yet reviewed; 54 repeated K4 X-rays; wide K4 images that may show two knees; K4 patient independence unverifiable; K4 wide-crop resize may distort HOG geometry; one validation set for several choices; HOG dominance and narrow GLCM/LBP settings; preliminary test/K4 exposure.

## 11. Files for the team

The clean run created every file below in `CS446_M1/member1_outputs` on Google Drive. The Hugging Face files are uploaded and verified. The GitHub files go in the `data/` folder. `artifact_inventory.csv` holds the exact size and SHA-256 of each file.

| Purpose | File | Shared location |
|---|---|---|
| K3 canonical manifest | `split_manifest.csv` | GitHub `data/` via PR |
| K3 split IDs | `train_image_ids.csv`, `val_image_ids.csv`, `test_image_ids.csv` | GitHub `data/` via PR |
| K3 features with IDs | `kneeKL224_train_features.npz`, `kneeKL224_val_features.npz`, `kneeKL224_test_features.npz` | Private HF `cs446-knee-oa-artifacts/member1-features` |
| Transform metadata | `feature_names.txt`, `selected_feature_indices.csv`, `transform_metadata.json` | GitHub `data/` via PR |
| Transform artifacts | `anova_selector.pkl`, `standard_scaler.pkl`, `pca_model.pkl`, selected/scaled/PCA NPZs | Private HF |
| pHash audit | `k3_phash_cross_split_pairs.csv` with decisions | GitHub `data/` via PR |
| K4 manifest | `k4_manifest.csv`, `k4_flag_ids.csv` | GitHub `data/` via PR |
| K4 features | `K4_ExpertI_features.npz` in manifest order (old file must not be used) | Private HF |
| Inventory | `artifact_inventory.csv` with sizes/SHA-256/location/access | GitHub `data/` + private storage |

Do not use old `split_manifest_clean.csv` or `test_image_ids_clean.csv`. Do not upload raw K3/K4 images or dataset ZIP/RAR files to GitHub or public Hugging Face.

## Appendix: viva answers

**Why fit scaling/PCA/SMOTE inside training folds only?** If they see validation/test data, information leaks into training and scores become optimistic.

**What do HOG/LBP/GLCM measure?** HOG measures edge direction/bone shape; LBP compares pixels with neighbours for fine texture; GLCM counts grey-level pairs for smoothness/roughness.

**Why is KL4 hard?** It is only 3% of K3, so models see few severe examples; class weights and per-grade recall are essential.

**Internal vs external test?** K3 test is new patients from the same source; K4 is a different source/hospital mix and tests generalisation, but prior preliminary exposure must be disclosed.

## Clean run results, 30 December 2026

| Check | Original notebook | Clean real-data run |
|---|---|---|
| K3 files and unique images | 8,263 and 8,260 | 8,263 and 8,260 |
| Train, validation, test | 5,778, 826, 1,659 | 5,778, 826, 1,656 |
| `auto_test` patients also in test | 811 of 811 | 811 of 811 |
| Features per image | 26,274 | 26,274 |
| PCA components and variance | 187 and 95.082% | 187 and 95.082% |
| Cross-split pHash pairs | 223 | 222 |
| K4 unique Expert-I images | 1,633 | 1,633 |
| Expert agreement and kappa | 1,607 of 1,618, 0.9911 | 1,607 of 1,618, 0.9911 |
| K4 primary set | Not defined | 1,627 |
| K4 strict subset | 1,577, wrong | 1,587 |
| 16-bit files read correctly | 0 of 80 | 80 of 80 |
| Files verified on Hugging Face | None | 16 of 16 |

| Main file for Hugging Face | Rows x columns | Size |
|---|---|---:|
| `kneeKL224_train_features.npz` | 5,778 x 26,274 | 456.6 MB |
| `kneeKL224_val_features.npz` | 826 x 26,274 | 65.2 MB |
| `kneeKL224_test_features.npz` | 1,656 x 26,274 | 130.6 MB |
| `K4_ExpertI_features.npz` | 1,633 x 26,274 | 105.6 MB |

Two figures from the original notebook, `PCA_first_two_components.png` and `TSNE_KL_grades.png`, are wrong and must not be used (Section 6).

## Appendix: outputs of the real-data runs

These lines are copied from the Colab notebooks run on 30 December 2026. Drive folder paths and the long list of 16-bit filenames are left out.

**K3 manifest**

```
raw files 8263 canonical 8260
{'train': 5778, 'test': 1656, 'val': 826}
{0: 3253, 1: 1495, 2: 2175, 3: 1086, 4: 251}
auto_test (excluded): {'auto_test_present': True, 'files': 1533, 'unique_sha256': 1526, 'patients': 811, 'patients_shared_with_train': 0, 'patients_shared_with_val': 0, 'patients_shared_with_test': 811}
```

**Feature files**

```
extracting train ...
train {'path': 'kneeKL224_train_features.npz', 'shape': [5778, 26274], 'ids': 5778}
extracting val ...
val {'path': 'kneeKL224_val_features.npz', 'shape': [826, 26274], 'ids': 826}
extracting test ...
test {'path': 'kneeKL224_test_features.npz', 'shape': [1656, 26274], 'ids': 1656}
```

**Train-only transforms**

```
anova_k: 500
pca_components: 187
pca_explained_variance: 0.9508206248283386
fit_scope: train_only
```

**Cross-split pHash pairs**

```
candidate pairs <=5: 222
pairs <=4: 222
{('test', 'train'): 125, ('test', 'val'): 24, ('train', 'val'): 73}
```

**K4 manifest**

```
flags loaded: 2 K3 near-duplicates, 17 cross-grade look-alikes
unique Expert-I images 1633
primary included 1627
strict sensitivity included 1587
agreement {'singleton_hashes': 1618, 'agree': 1607, 'disagree': 11, 'agreement_rate': 0.9932014833127317, 'cohen_kappa': 0.9911002034682102}
K4 size/mode counts
{(300, 162, 'RGB'): 1398, (640, 161, 'RGB'): 166, (300, 162, 'I;16'): 57, (640, 161, 'I;16'): 12}
cross-grade identical-pixel conflict rows: 6
repeat copies of identical pixels (different files): 54
```

**Hugging Face upload**

```
Uploaded and verified 16 files: https://huggingface.co/datasets/cs446-knee-oa-artifacts/member1-features
HUGGING FACE UPLOAD: DONE, 16 files verified
```

## Next steps for the team

- Decide on the 7 K4 look-alikes in Section 8 and the 26 K3 look-alike pairs, with a name and reason for each.
- Get approval for the K4 primary set, the 54 repeated pictures and the wide images.

## References

[1] Chen, P. Knee Osteoarthritis Severity Grading Dataset, V1. Mendeley Data. DOI: 10.17632/56rmx5bjcr.1.  
[2] Gornale, S., & Patravali, P. Digital Knee X-ray Images, V1. Mendeley Data. DOI: 10.17632/t9ndx37v5h.1.

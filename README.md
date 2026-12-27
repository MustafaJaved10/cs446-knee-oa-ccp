# CS446 CCP — Knee Osteoarthritis Severity Classification

Predict Kellgren-Lawrence (KL) grade 0-4 from a knee X-ray image.

## Team and folders
| Member | Role | Main folder |
|---|---|---|
| Member 1 | Data and features (Task A) | `data/` |
| Member 2 | Classical models M-1 to M-6 (Task B) | `classical/` |
| Mustafa (Member 3) | Team lead + neural models M-7 to M-9 (Task C) | `neural/`, `demo/` |
| Member 4 | Evaluation and integration (Task D) | `evaluation/`, `report/` |

## Datasets
- K3 training/development: Mendeley DOI 10.17632/56rmx5bjcr.1
- K4 locked external test: Mendeley DOI 10.17632/t9ndx37v5h.1
- Do NOT upload the full X-ray datasets to GitHub. Download them from Mendeley.

## Golden rules
1. One frozen split from Member 1 for every model.
2. K3 test and K4 stay locked. Never train or tune on them.
3. Every model saves predictions in Member 4 format.
4. Pull before you start work. Push only your own folder.
5. Never upload passwords, datasets, or large model checkpoints.

## Start here
Read `CONTRIBUTING.md` first. It gives the exact daily Git commands.

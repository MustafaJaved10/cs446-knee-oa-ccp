# How every member uploads and accesses work

## One-time setup
1. Accept the GitHub collaborator invitation from Mustafa.
2. Clone the repository once:
   git clone <REPOSITORY_URL>
3. Enter the folder:
   cd cs446-knee-oa-ccp

## Every time you start work
git checkout main
git pull
git checkout -b memberX-short-task-name

Examples:
- member1-data-audit
- member2-svm-model
- member3-numpy-mlp
- member4-results-format

## After finishing work
git status
git add <only-your-files>
git commit -m "Member X: short clear message"
git push -u origin <your-branch-name>

Then open GitHub and create a Pull Request into main.
Mustafa checks and merges it. After merge, everyone runs git pull.

## Folder ownership
- Member 1 uploads only in data/
- Member 2 uploads only in classical/ and evaluation/predictions/
- Mustafa uploads only in neural/, demo/ and evaluation/predictions/
- Member 4 uploads only in evaluation/ and report/
- Shared files: ask Mustafa before changing README.md or another member folder.

## Predictions file naming
evaluation/predictions/M1_softmax_K3-test_predictions.csv
evaluation/predictions/M8_resnet18_K3-test_predictions.csv
evaluation/predictions/M8_resnet18_K4_predictions.csv

## Never upload
- Full K3/K4 X-ray datasets or ZIP files
- Passwords, tokens, .env files
- Large checkpoints (.pth, .h5, .ckpt) unless Mustafa approves
- Personal files not related to the project

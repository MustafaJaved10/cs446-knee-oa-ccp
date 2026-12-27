MEMBER 4 START GUIDE — CS446 KNEE OA PROJECT
Role: Evaluation and Integration Lead (Task D)

WHAT YOUR JOB IS
You do not train the main classical or neural models.
Your job is to check every model fairly, prove which model is best,
run the locked K4 external test, and join the final report/GitHub/demo.

WHY YOU START NOW
Member 2 and Mustafa need your file format before they train models.
If everyone saves results differently, fair comparison becomes very hard.

YOUR FIRST GATE — DO ONLY THIS FIRST
1. Create this folder in the GitHub project: evaluation/
2. Put these files inside evaluation/:
   - results_template.csv
   - predictions_template.csv
   - dummy_predictions.csv
   - evaluate_predictions.py
   - README_MEMBER4_START.txt
3. No extra install is needed. The starter code uses built-in Python only.
4. Run this command from inside the evaluation folder:
   python evaluate_predictions.py dummy_predictions.csv
5. Success means the program prints metrics and a confusion matrix.
   The dummy numbers are fake practice numbers, not project results.
6. Push the evaluation folder to GitHub.
7. Send Mustafa the GitHub commit link or a screenshot of the output.

WHAT EACH FILE MEANS
- results_template.csv: one row for every model experiment.
- predictions_template.csv: the exact format Member 2 and Mustafa must use.
- dummy_predictions.csv: small fake example for practice only.
- evaluate_predictions.py: reads predictions and calculates metrics.

PREDICTIONS FORMAT EVERY MODEL MUST FOLLOW
image_id,y_true,y_pred,prob_0,prob_1,prob_2,prob_3,prob_4,dataset
- y_true = real KL grade, 0 to 4
- y_pred = model predicted KL grade, 0 to 4
- prob_0 to prob_4 = probability for each grade; total should be about 1.0
- dataset = K3-test or K4

AFTER GATE 1 PASSES
Gate 2: Make benchmark table template for models M-1 to M-9.
Gate 3: Collect Member 2 classical predictions and Mustafa neural predictions.
Gate 4: Make confusion matrices, per-grade recall, ROC/PR curves.
Gate 5: Run McNemar, 5x2 CV, Friedman + Nemenyi statistical tests.
Gate 6: Check calibration with reliability diagram, Brier score and ECE.
Gate 7: Run top 3 models once on locked K4. Never train or tune on K4.
Gate 8: Select final model by QWK first, MCC second, then K4 result.
Gate 9: Write report Section D and assemble final report/GitHub/demo/video.

RULES
- Do not change Member 1 frozen split.
- Do not tune anything on K3 test or K4.
- Do not type benchmark results by hand; build them from CSV files.
- If a file format is wrong, send it back to that member to fix.

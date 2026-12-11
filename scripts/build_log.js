// Builds Project_Log.docx for MAJOR_PROJECT(FINAL).
// Content lives in the LOG object below; Claude updates it and regenerates the file.
const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType,
  ShadingType, HeadingLevel, AlignmentType, LevelFormat, BorderStyle, Footer, PageNumber,
} = require("docx");

const CONTENT_W = 9026; // A4 (11906) minus 2 x 1440 margins

const LOG = {
  title: "Project Log",
  subtitle: "Alzheimer's Disease Detection and Classification from MRI Brain Scans Using CNN",
  meta: [
    "CVR College of Engineering, Dept. of CSE, Major Project, AY 2026-27, Section H",
    "Team: Mogali Sri Charan (23B81A05GY), Almareddy Sriram Reddy (23B81A05GZ), Gujjula Yatin Reddy (23B81A05HE)",
    "Guide: Ms. Thatikonda Radhika",
    "Project folder: D:\\yatin new lappy\\23b81a05he\\MAJOR_PROJECT(FINAL)",
    "Last updated: 10 December 2026",
  ],

  status: {
    stage: "Phase 2: 5-fold cross-validation of the final model (folds 3-4 training on Kaggle) in parallel with building the new web app.",
    latest: "FINAL MODEL TRAINED: EfficientNetB3 (v4 recipe) on all 497 people (notebook 07). Expected accuracy on new people (5-fold, 720 visits): 77.4% four-stage, 83.3% dementia vs no dementia. Custom CNN baseline (fold 0): 63.0% vs 71.9% for EfficientNetB3 on the same people. Next: install model_final_all.keras in the app and verify.",
    next: "Finish folds 3 and 4 on Kaggle and compute pooled 5-fold metrics; retrain the final model on all data and install it in app/model/; add the Geoapify key to app/.env and test the hospital finder.",
    target: "Headline accuracy and macro-F1 of at least 80%, ideally 85%, measured on patients the model has never seen.",
  },

  commitments: [
    ["4 classes: Non, Very Mild, Mild, Moderate Demented", "Abstract", "In progress", "Kept. Moderate: 2 OASIS-1 + 3 OASIS-2 people = 5, one per fold."],
    ["CNN-based classification", "Abstract / title", "In progress", "All four models are CNNs."],
    ["Custom CNN", "Resume, Review-2", "Code ready", "Rebuilt deeper with batch normalisation."],
    ["EfficientNetB0 (transfer learning)", "Resume, Review-2", "Code ready", "Now fully fine-tuned (it was not before)."],
    ["Image preprocessing", "Abstract", "Code ready", "Resize to 192x384, grayscale to 3 channels."],
    ["Data augmentation", "Abstract", "Code ready", "Flip, rotation, zoom, shift, contrast, brightness (training only)."],
    ["Confidence scores", "Abstract", "Partly", "Model outputs class probabilities; shown in app later."],
    ["Grad-CAM heatmaps", "Abstract, resume", "Not started", "After the final model is chosen."],
    ["Python, TensorFlow/Keras, OpenCV, NumPy, Pandas, Flask", "Abstract", "In progress", "All models are in TensorFlow/Keras (no PyTorch)."],
    ["Real dataset (no synthetic data)", "Rejection reason 3", "Done", "OASIS-1 Kaggle slices + OASIS-2 slices from official raw scans."],
    ["Login, database, history, reports", "Rejection reason 2", "Later", "Yatin to share feature plans once the model is ready."],
  ],

  decisions: [
    ["6 Dec 2026", "Split by patient, not by image.", "The 99% results came from slices of the same brain landing in both train and test. Only a patient-level split is trustworthy to examiners."],
    ["6 Dec 2026", "Use the OASIS-1 Kaggle slice set (86,437 slices, 347 patients) instead of the 6,400-image set.", "It carries patient IDs, which the 6,400-image set does not, so a patient-level split is possible."],
    ["6 Dec 2026", "Keep all 4 classes.", "The abstract commits to 4 classes. Removing or merging Moderate would contradict it."],
    ["6 Dec 2026", "Add OASIS-2 (all ~150 people, not only the 3 Moderate ones) in a later step.", "Adds Moderate patients (2 to 5). Adding only Moderate people from OASIS-2 would let the model learn the image source instead of the disease."],
    ["6 Dec 2026", "Models: Custom CNN, EfficientNetB0, EfficientNetB3, ConvNeXt-Tiny.", "First two are committed on the resume and in reviews; B3 and ConvNeXt-Tiny are stronger CNNs. All are CNNs available in TensorFlow/Keras, matching the title and abstract."],
    ["6 Dec 2026", "Train model first, app later.", "No point building features around a model that does not meet the accuracy target."],
    ["6 Dec 2026", "Slices 100-160, every 2nd slice; Non-Demented uses one scan per patient, other classes use all repeat scans.", "Neighbouring slices are near-identical. Repeat scans are real separate acquisitions, so using them for minority classes reduces imbalance without copying images."],
    ["6 Dec 2026", "Validation and test use only each patient's first scan.", "Evaluation must treat every class the same way."],
    ["6 Dec 2026", "Report macro-F1, balanced accuracy, per-class recall and patient-level results, not just accuracy.", "With 79% Non-Demented images, plain accuracy hides failure on minority classes."],
    ["6 Dec 2026", "5-fold patient-level cross-validation for the final numbers.", "With so few Moderate patients, one fixed split cannot test each of them."],
    ["6 Dec 2026", "OASIS-3 access: Yatin applies himself (guide cannot).", "Optional bonus data; the plan does not depend on it."],
    ["6 Dec 2026", "Do not run B3 / ConvNeXt until the pipeline is fixed (notebook v2).", "v1 showed problems (overfitting, stage collapse to Very Mild) that a bigger model would repeat."],
    ["6 Dec 2026", "v2: tempered class sampling (patients ** 0.35), each patient equally likely within its class; no class weights.", "Raises Mild from 14% to 19% and Moderate from 1% to 7% of each batch, lowers Very Mild from 39% to 27%, and stops patients with many images dominating."],
    ["6 Dec 2026", "v2: fine-tune only the top 40% of the pretrained layers, lower learning rate (1e-5), stronger augmentation, mixup (alpha 0.2), dropout 0.5, weight decay 5e-4, earlier stopping.", "v1 reached 92% training accuracy while validation peaked at epoch 2 (overfitting)."],
    ["6 Dec 2026", "v2: crop each slice to the head before resizing to 224x352.", "About a quarter of each image was empty background; the brain now uses the whole input."],
    ["7 Dec 2026", "Prepare OASIS-2 on a Colab CPU runtime, streaming the archives and keeping only slices.", "No GPU needed, so the GPU shortage does not block it; nothing large touches the laptop; disk use stays around 1-2 GB instead of 18 GB."],
    ["7 Dec 2026", "Verify the slicing recipe against the Kaggle images before merging (threshold: correlation 0.95).", "If OASIS-2 slices were made differently from OASIS-1, the model could learn the source instead of the disease."],
    ["7 Dec 2026", "Label each OASIS-2 visit by its own CDR; keep all visits of a person in the same split.", "14 OASIS-2 people progressed from nondemented to demented between visits."],
    ["10 Dec 2026", "Custom design instead of a downloaded template; libraries and fonts stored inside the app.", "No medical template looked right, and a design built around the CDR scale and MRI viewing fits the project. Local files mean the viva demo does not depend on college Wi-Fi."],
    ["10 Dec 2026", "Proposed (awaiting Yatin's OK): final app model retrained once on all 497 people after the 5 folds (fixed epochs from the folds); report the cross-validation numbers as expected accuracy.", "Uses all the data for the deployed model while keeping honest evaluation numbers; fold models remain available for testing in the meantime."],
    ["10 Dec 2026", "App roles: Patient and Admin only; the admin also acts as the reviewing clinician (confirm or correct a result, add notes).", "Keeps the app simple while still showing a clinical review step."],
    ["10 Dec 2026", "Hospital finder uses Geoapify (free plan, 3,000 requests/day, no card) with OpenStreetMap map tiles; the key lives in app/.env, never in code.", "Google Places needs a billing account. There is no Alzheimer's-specific map category, so specialist centres are found by name and the psychiatry category."],
    ["10 Dec 2026", "The app uses exactly the training preprocessing (head crop at threshold 25, resize with padding to 224x352, slices k-2, k, k+2 as the 3 channels); several uploaded slices are averaged.", "Any mismatch between training and app preprocessing would silently lower accuracy in the demo."],
    ["10 Dec 2026", "Report final numbers on the pooled test predictions of all 5 folds (plus per-fold ranges).", "Each fold has one Moderate session, so per-fold macro-F1 swings by about 0.25; pooling gives 5 Moderate and about 50 Mild sessions for stable metrics."],
    ["10 Dec 2026", "Final model = v4 recipe; v5 not adopted; final model trained on all 497 people in two stages (A with validation, B on everyone with A's schedule); the app uses B, A is the fallback.", "v5 was 9 visits worse than v4 over folds 0-2 and raised more false alarms. Using all people gives the app model the most data; replaying A's schedule keeps the recipe exactly as cross-validated, so the 77.4% / 83.3% estimates still describe it."],
    ["10 Dec 2026", "Run v5 on all 5 folds; no ensemble (v4 + v5 averaged did not beat v5 alone on fold 0).", "v5 clearly beat v4 on fold 0 where it mattered (Mild, Very Mild, macro-F1); one fold is not proof, so the decision waits for folds 1-4. Report pooled metrics, not fold means."],
    ["10 Dec 2026", "Try v5 (whole-scan attention) after v4's 5 folds; keep v4 as the result unless v5 is clearly better on fold 0 and then over all 5 folds.", "Very Mild vs Mild is the main weakness and is spread across slices; v4 averages per-slice guesses. v4 stays a complete, honest fallback. v5 was designed before seeing folds 3-4."],
    ["9 Dec 2026", "Final recipe: v4 EfficientNetB3 alone (2.5D input, whole-network fine-tuning), evaluated with 5-fold cross-validation.", "Best balance across the 4 classes (the abstract commitment); ensembles added at most one session on fold 0, not worth doubling training time. ConvNeXt-Tiny (best binary) is kept as a reported comparison."],
    ["9 Dec 2026", "Train on Kaggle (one account), not by switching Google accounts on Colab.", "Colab's FAQ disallows using multiple accounts to work around usage limits; Kaggle gives a published weekly GPU quota and runs in the background."],
    ["8 Dec 2026", "Keep full training length for every run.", "Yatin's priority is the best accuracy; the notebook keeps the best epoch, so long runs cost time but cannot make the final model worse."],
    ["8 Dec 2026", "Next: try an ensemble of v3 B3 + v4 B3 from saved predictions, then ConvNeXt-Tiny with v4 settings, then 5-fold cross-validation of the chosen setup.", "Different models make different mistakes, so averaging usually helps; final numbers must come from 5 folds with the method fixed in advance (fold-0 test has only 17 Mild sessions)."],
    ["8 Dec 2026", "Run v4 with EfficientNetB3 directly (not B0).", "B3 clearly beat B0 on the same split (macro-F1 0.699 vs 0.437); limited GPU time is better spent on the strongest combination."],
    ["8 Dec 2026", "v4: 2.5D input (three neighbouring slices as the three channels).", "Very Mild vs Mild differ by subtle shrinkage that one 2D slice barely shows; neighbouring slices add depth at almost no cost."],
    ["8 Dec 2026", "v4: loosen regularisation (fine-tune everything, LR 3e-5, 25 epochs, mixup 0.1).", "With 2.4x more data, v3 under-fitted (training accuracy 67%, still improving at the epoch limit)."],
    ["8 Dec 2026", "To verify: whether OASIS-1's young healthy participants make the task easier than it really is.", "OASIS-2 test people (all 60+) scored much lower; an age-matched evaluation may be fairer and more defensible."],
    ["7 Dec 2026", "Combined folds stratified by each person's worst stage, over both datasets.", "Puts exactly one Moderate person in every fold's test set and mixes OASIS-1 and OASIS-2 people in every fold, so the model cannot use the source as a shortcut."],
    ["7 Dec 2026", "Report results per scan session and separately per source dataset.", "OASIS-2 people have several visits with their own labels; a big gap between sources would warn of a dataset shortcut."],
    ["7 Dec 2026", "Next lever is more data (OASIS-2), not more model tuning.", "v2 fixed overfitting and over-calling, but Mild recall stayed near 0 with only about 15 Mild training patients per fold."],
    ["6 Dec 2026", "v2: validation macro-F1 over classes present in validation only.", "Validation has no Moderate patient; v1 counted it as 0, distorting which epoch was kept."],
  ],

  results: [
    // [date, model, data/split, accuracy, macro-F1, valid?, note]
    ["Sep 2026", "Custom CNN (old project)", "Kaggle 4-class, random image split", "60.9%", "-", "Superseded", "Original rejected project"],
    ["Sep 2026", "EfficientNetB0 (old project)", "Kaggle 4-class, random image split", "59.5%", "-", "Superseded", "Never fine-tuned; shown on yatinreddy.com"],
    ["Dec 2026", "Custom CNN", "6,400-image set, pHash-group split", "99.06%", "0.993", "No: leakage", "Slices of the same brain in train and test"],
    ["Dec 2026", "VGG16", "6,400-image set, pHash-group split", "85.00%", "-", "No: leakage", "Same split problem"],
    ["Dec 2026", "EfficientNetB0", "6,400-image set, pHash-group split", "78.44%", "-", "No: leakage", "Frozen base"],
    ["6 Dec 2026", "EfficientNetB0 (v1 notebook)", "OASIS-1, patient split, fold 0 (69 test patients)", "70.0% slice / 71.0% patient", "0.362 slice / 0.343 patient", "Yes", "First honest baseline. Detects dementia well (all 16 demented test patients flagged) but cannot grade the stage: Mild and Moderate predicted as Very Mild. Overfits after fine-tune epoch 2."],
    ["7 Dec 2026", "EfficientNetB0 (v2 notebook)", "OASIS-1, patient split, fold 0 (69 test patients)", "74.8% slice / 78.3% patient", "0.356 slice / 0.361 patient", "Yes", "Binary (Non vs Demented, patient): 85.5% accuracy, sensitivity 87.5%, specificity 84.9%. Healthy over-calls fell from 14 to 8 patients. Mild and Moderate still 0% recall. Overfitting largely gone."],
    ["8 Dec 2026", "EfficientNetB0 (v3, notebook 04)", "OASIS-1 + OASIS-2, combined folds, fold 0 (100 people, 146 sessions)", "61.3% slice / 63.7% session", "0.424 slice / 0.437 session", "Yes", "Binary (session) 75.3%, sensitivity 76.5%, specificity 74.7%. Moderate found for the first time (session 1/1, slices 71%); Mild slices 22% (was 4%) but sessions 1/17. By source: OASIS-1 73.9% (binary 79.7%), OASIS-2 54.5% (binary 71.4%). Under-fitting: training accuracy 67%, still improving at the 15-epoch limit. Not directly comparable with v2 (harder, different test set)."],
    ["8 Dec 2026", "EfficientNetB3 (v3, notebook 04)", "OASIS-1 + OASIS-2, combined folds, fold 0 (100 people, 146 sessions)", "66.5% slice / 70.5% session", "0.590 slice / 0.699 session", "Yes", "Best so far. Mild: 6/17 sessions, 37% of slices; Moderate 1/1 session, slice precision 0.72 (B0: 0.12). Binary (session) 76.7%, sensitivity 66.7%, specificity 82.1%. By source: OASIS-1 76.8% (binary 79.7%), OASIS-2 64.9% (binary 74.0%). Validation macro-F1 still rising at the 15-epoch limit (0.571 at epoch 14)."],
    ["8 Dec 2026", "EfficientNetB3 (v4, notebook 05: 2.5D, whole-network fine-tune)", "OASIS-1 + OASIS-2, combined folds, fold 0 (100 people, 146 sessions)", "68.9% slice / 71.9% session", "0.650 slice / 0.697 session", "Yes", "New best. Binary (session) 79.5%, sensitivity 68.6%, specificity 85.3%. Moderate slices 30/31; Mild 6/17 sessions (11 called Very Mild). By source: OASIS-1 81.2% (binary 85.5%), OASIS-2 63.6% (binary 74.0%). Overfitting after about epoch 11 (training 92% vs validation 77%); best epoch kept. 139 min in total."],
    ["9 Dec 2026", "ConvNeXt-Tiny (v4, notebook 05, Kaggle)", "OASIS-1 + OASIS-2, combined folds, fold 0 (100 people, 146 sessions)", "70.0% slice / 72.6% session", "0.598 slice / 0.661 session", "Yes", "Best binary so far: session 82.2% (specificity 90.5%, sensitivity 66.7%). Moderate slices 31/31 (precision 0.58). Mild 4/17 sessions (B3 v4: 6/17). By source: OASIS-1 85.5% (binary 89.9%), OASIS-2 61.0% (binary 75.3%). More conservative than B3: better on healthy brains, weaker on Mild. Runtime 2 h 40 min on Kaggle T4 x2."],
    ["10 Dec 2026", "EfficientNetB3 (v4, final recipe), fold 1 (Kaggle)", "OASIS-1 + OASIS-2, combined folds, fold 1 (99 people, 144 sessions)", "69.1% slice / 73.6% session", "0.390 slice / 0.429 session", "Yes", "Binary (session) 79.9%, sensitivity 65.2%, specificity 86.7%. Mild 3/10 sessions; the single Moderate session was called Very Mild (Moderate recall 0, which alone pulls macro-F1 down by about 0.25). By source: OASIS-1 79.4% (binary 83.8%), OASIS-2 68.4% (binary 76.3%). Early stopping at fine-tune epoch 11 (best epoch 5); 1 h 16 min."],
    ["11 Dec 2026", "Custom CNN (ours, from scratch), v4 recipe, fold 0 (Kaggle)", "fold 0 (100 people, 146 sessions); same visits as v4 fold 0", "62.9% slice / 63.0% session", "0.438 slice / 0.589 session", "Yes", "Same data, recipe and test people as EfficientNetB3 (71.9%): transfer learning is worth about 9 points. Binary 74.0% (sensitivity 58.8%, specificity 82.1%); healthy 78/95, Very Mild 9/33 (B3 17/33), Mild 4/17 (B3 6/17), Moderate 1/1. OASIS-1 78.3% but OASIS-2 only 49.4%. 1.18 M parameters, best epoch 13 of 21, 75 min."],
    ["11 Dec 2026", "FINAL MODEL: EfficientNetB3 v4 recipe on all 497 people (notebook 07, Kaggle)", "Stage A: 88% of people (12% validation, no Moderate); Stage B: all 497 people, 720 visits, 43,431 images", "-", "Stage A val macro-F1 0.586 (present classes)", "No test (by design)", "Stage A best at head epoch 3 and fine-tune epoch 13; on its 76 validation visits 80.3% four-stage, 82.9% binary (slightly optimistic: same visits picked the epoch). Stage B replayed 3 + 13 epochs with A's learning rates, last-epoch training accuracy 90.6% (with mixup), agreement with A on validation visits 84.2%, reload check identical. Kaggle TF 2.21 / Keras 3.13. Expected accuracy on new people = cross-validation: 77.4% / 83.3%."],
    ["10 Dec 2026", "v5 whole-scan attention, fold 1 (Kaggle)", "fold 1 (99 people, 144 sessions); same visits as v4 fold 1", "64.1% slice head / 71.5% session", "0.361 slice / 0.412 session", "Yes", "v4 fold 1: 73.6% / 0.429. v5 3 visits worse: healthy 83/98 (v4 85), Very Mild 17/35 (18), Mild 3/10 (3), Moderate missed (both). Binary 79.2% (v4 79.9%). Attention still beats v5's own slice average (68.8%). Validation noisy; best fine-tune epoch 6."],
    ["10 Dec 2026", "v5 whole-scan attention, fold 2 (Kaggle)", "fold 2 (100 people, 150 sessions); same visits as v4 fold 2", "64.8% slice head / 72.0% session", "0.527 slice / 0.452 session", "Yes", "v4 fold 2: 78.7% / 0.735. v5 10 visits worse: 21 healthy visits called Very Mild (specificity 75.8% vs 92.9%), sensitivity 84.3% vs 62.7%, and the Moderate visit was called healthy. OASIS-2 59.8%. Over folds 0-2: v5 320/440 visits correct vs v4 329/440, so v5 is not adopted; folds 3-4 of v5 not run."],
    ["10 Dec 2026", "v5 whole-scan attention (EfficientNetB3 + gated attention), fold 0 (Kaggle)", "OASIS-1 + OASIS-2, combined folds, fold 0 (100 people, 146 sessions); same visits as v4 fold 0", "66.1% slice head / 74.7% session", "0.606 slice / 0.759 session", "Yes", "Beats v4 fold 0 (71.9%, 0.697): Mild 9/17 (v4 6/17), Very Mild 20/33 (17/33), Moderate 1/1, healthy 79/95 (81/95). Binary 80.8% (sens 76.5%, spec 83.2%) vs 79.5%. Inside v5 the attention answer beats averaging its own slice predictions (70.5%). By source: OASIS-1 82.6%, OASIS-2 67.5%. Best fine-tune epoch 11; about 1 h 50 min."],
    ["10 Dec 2026", "EfficientNetB3 (v4, final recipe), fold 4 (Kaggle)", "OASIS-1 + OASIS-2, combined folds, fold 4 (99 people, 136 sessions)", "76.4% slice / 80.9% session", "0.459 slice / 0.488 session", "Yes", "Binary 88.2%, sensitivity 96.2% (38/40 Very Mild caught), specificity 83.3% (14 healthy called Very Mild). Mild weak: 2/11 (9 called Very Mild); Moderate called Very Mild. By source: OASIS-1 83.3%, OASIS-2 78.1%. Best fine-tune epoch 7."],
    ["10 Dec 2026", "v4 POOLED over all 5 folds", "All 497 people, 720 visits, each predicted by the model that did not train on that person", "-", "0.622 session (pooled)", "Yes", "Accuracy 77.4%, balanced accuracy 56.2%, binary 83.3%, sensitivity 72.6%, specificity 89.0%. Recall: Non 89.0%, Very Mild 63.5%, Mild 32.3%, Moderate 40% (2/5, never called healthy). Confusion [[420,50,2,0],[60,115,6,0],[8,34,20,0],[0,2,1,2]]. OASIS-1 83.0% / binary 87.0%; OASIS-2 72.1% / binary 79.9%. Screening cut-off P(non) < 0.6: sensitivity 83.9%, specificity 81.1%."],
    ["10 Dec 2026", "EfficientNetB3 (v4, final recipe), fold 3 (Kaggle)", "OASIS-1 + OASIS-2, combined folds, fold 3 (99 people, 144 sessions)", "77.7% slice / 81.9% session", "0.482 slice / 0.520 session", "Yes", "Best fold so far. Binary (session) 86.8%, sensitivity 68.8%, specificity 95.8% (92/96 healthy cleared). Very Mild 21/36 sessions (13 called healthy); Mild 5/11; the single Moderate session was called Mild (26/31 slices Mild), so Moderate recall 0 and macro-F1 0.52. By source: OASIS-1 87.1% (binary 88.6%), OASIS-2 77.0% (binary 85.1%), best OASIS-2 so far. Best epoch: fine-tune epoch 17 (val macro-F1 0.638); training 94% vs validation 76%. 2 h 19 min."],
    ["10 Dec 2026", "EfficientNetB3 (v4, final recipe), fold 2 (Kaggle)", "OASIS-1 + OASIS-2, combined folds, fold 2 (100 people, 150 sessions)", "75.9% slice / 78.7% session", "0.679 slice / 0.735 session", "Yes", "Best fold so far. Binary (session) 82.7%, sensitivity 62.7%, specificity 92.9%. Moderate 1/1 session (slice precision 0.93); Mild 4/13 sessions. By source: OASIS-1 83.8% (binary 85.3%), OASIS-2 74.4% (binary 80.5%). Best epoch 12; about 1 h 55 min."],
  ],

  log: [
    {
      date: "6 December 2026 (Sunday)",
      items: [
        "Reviewed everything from scratch: both earlier chat threads, further_doc.docx (Threads 1-10), the abstract, Review-2 documents, old code and metrics.",
        "Confirmed the old project's real scores: Custom CNN 60.9%, EfficientNetB0 59.5% (models/metrics.json), and that it was first built on a synthetic demo dataset.",
        "Confirmed the abstract commits to 4 classes, CNNs, augmentation, confidence scores, Grad-CAM, and TensorFlow/Keras with Flask.",
        "Found that MAJOR_PROJECT UPGRADED already holds the OASIS-1 slice set with patient IDs: 86,437 slices, 347 patients (Non 266, Very Mild 58, Mild 21, Moderate 2).",
        "Checked OASIS-2 workbook: 3 Moderate (CDR 2) patients: OAS2_0087, OAS2_0120, OAS2_0164. Combined with OASIS-1 that gives 5 Moderate patients.",
        "Checked image format: every image is a raw axial slice (skull and eyes visible, not aligned between people), 496x248, slices 100-160, about 4 repeat scans per person.",
        "Created MAJOR_PROJECT(FINAL) with scripts/make_folds_and_package.py: 5 patient-level folds (StratifiedGroupKFold, seed 42); fold 0 contains one Moderate patient. Verified no patient appears in two folds.",
        "Built data/oasis1_package.zip (18,011 images, 273 MB) on the laptop and verified all entries and checksums.",
        "Wrote notebooks/01_train_fold.ipynb (Colab, T4 GPU): patient-level train/validation/test, augmentation, class weights, two-phase fine-tuning, best-epoch selection by validation macro-F1, slice-level and patient-level evaluation.",
        "Smoke-tested the full notebook code for all four models on dummy images: everything runs end to end.",
        "OASIS-3: Yatin will apply himself through NITRC with his college email.",
        "7 Dec: Colab had no GPU again until late afternoon. Found and fixed a bug: Colab now has a /kaggle/input folder, so the notebook wrongly thought it was on Kaggle; detection now uses the KAGGLE_KERNEL_RUN_TYPE environment variable.",
        "7 Dec: v2 run, EfficientNetB0 fold 0 (about 20 min). Patient accuracy 71.0% to 78.3%, slice accuracy 70.0% to 74.8%. Binary patient accuracy 85.5% (sensitivity 87.5%, specificity 84.9%). Healthy patients over-called as Very Mild: 14 to 8. Best validation macro-F1 0.693 (3 classes). Mild and Moderate still not recognised: all 4 Mild and the 1 Moderate test patient predicted Very Mild.",
        "7 Dec evening: Notebook 03 finished on a Colab CPU runtime (about 1 h 50 min). Recipe verified: match 0.9895 mean, 0.9877 minimum (threshold 0.95); recipe = axis 1, rotate 270 degrees, mirror, per-slice min-max scaling, JPEG quality 80. OASIS-2: 83,387 slices from 1,367 scans, all 373/373 visits and 150/150 people, every scan 256x256x128, nothing skipped. Visits: 206 Non, 123 Very Mild, 41 Mild, 3 Moderate. People by worst stage: 70 / 54 / 23 / 3. Saved on Drive in MAJOR_PROJECT_FINAL/oasis2 (with recipe_check.png for the report).",
        "8 Dec: The 7 Dec night run of notebook 04 got no GPU (GPU: []) although T4 was selected; 37 min per epoch on CPU. Stopped it, and added a check to notebooks 01, 02 and 04 that stops immediately when no GPU is attached.",
        "8 Dec morning (other desktop, Colab, spare account, T4): notebook 04 EfficientNetB0 fold 0 in about 31 min. Session accuracy 63.7%, binary 75.3%, macro-F1 0.437. Moderate recognised (1/1 session); Mild 22% of slices, 1/17 sessions (14 called Very Mild). OASIS-2 test people (all aged 60-96) are much harder than OASIS-1 ones.",
        "8 Dec: First B3 attempt got no GPU again; the new safety check stopped it within seconds. After Disconnect and delete runtime, the GPU was attached.",
        "8 Dec late morning: notebook 04 with EfficientNetB3, fold 0 (about 52 min). Session macro-F1 0.437 to 0.699, session accuracy 63.7% to 70.5%, Mild sessions 1/17 to 6/17, Moderate predictions now precise. Binary sensitivity fell to 66.7%, to watch. Still improving at the epoch limit.",
        "9 Dec: Colab refused a GPU for the spare account (usage limit). Checked Colab's FAQ: using multiple Google accounts to work around usage limits is disallowed, so training moves to Kaggle (one account; about 30 GPU hours a week, T4 x2, background runs). Laptop GPU checked: NVIDIA T1200 4 GB, too small and slow for these runs (estimated 8-12 h each), but fine for running the final model in the app.",
        "9 Dec: Downloaded OASIS-2 part 2 to the laptop and verified it (36,356/36,356 images, CRC OK, all readable; part 1 + part 2 = 83,387). Collected the 5 Kaggle files in MAJOR_PROJECT(FINAL)/kaggle_upload (1.7 GB) and created the private Kaggle dataset alzheimers-oasis-slices. Notebooks 04/05 updated to find images whether Kaggle keeps or unzips the zips (tested on a simulated Kaggle layout). On Kaggle: 101,398 images indexed, 2 GPUs, split identical to the Colab runs (train 30,287 images; test 100 people / 146 sessions).",
        "9 Dec: Started notebook 05 (v4) with ConvNeXt-Tiny, fold 0, as a background Kaggle version (GPU T4 x2); it queued for a while, then ran.",
        "9 Dec evening: Ensemble check on fold 0 from the saved predictions (files in MAJOR_PROJECT(FINAL)/results; two downloads were mislabelled and were identified by recomputing their accuracy against the SUMMARY values, then renamed). Session macro-F1: v4 B3 0.697, ConvNeXt 0.661, B3+ConvNeXt 0.673, v3 B3+v4 B3 0.717 (Mild 7/17), all three 0.700 (binary 80.1%). Gains are at most about one session, within single-fold noise, so no ensemble.",
        "9 Dec night: Started v4 EfficientNetB3, fold 1 as Kaggle Version #2 (background, GPU T4 x2).",
        "10 Dec, 2:05 pm: Fold 3 finished (Kaggle Version 4, 2 h 19 min): session accuracy 81.9%, binary 86.8% (sensitivity 68.8%, specificity 95.8%), macro-F1 0.520 (Moderate session called Mild). Mean of folds 0-3: 76.5% session accuracy, 82.2% binary, specificity 90.2%, sensitivity 66.3%. Best fine-tune epochs so far: fold 1 = 5, fold 2 = 12, fold 3 = 17 (needed to set the length of the final all-data run). Next: fold 4 (Version 5) and v5 fold 0 in a separate notebook.",
        "11 Dec, 10:40 am: Overnight runs finished. Custom CNN fold 0: 63.0% session accuracy, macro-F1 0.589, binary 74.0%, against 71.9% / 0.697 / 79.5% for EfficientNetB3 on the same 146 visits, which shows the value of ImageNet pre-training (and covers the custom CNN promised in the abstract with an honest number). Final model (notebook 07): Stage A val 80.3% / binary 82.9% on 76 visits; Stage B trained on all 497 people with A's schedule (3 head + 13 fine-tune epochs), reload check identical, 84.2% agreement with A. model_final_all.keras is the app model; model_stageA_val.keras is the fallback.",
        "11 Dec, 11:00 am: Installed the final model in the app. Renamed the Kaggle downloads: model_final_all -> app/model/model.keras, final_info -> app/model/final_info.json, model_stageA_val -> results/final_model_stageA_val.keras, histories -> results/final_history_stageA.csv and final_history_stageB.csv (moved, nothing deleted). Checked with the laptop's versions (TF 2.22 / Keras 3.16, model saved with Keras 3.13): loads in 2.6 s, 10.8 M parameters, Grad-CAM finds the efficientnetb3 backbone. The app's OpenCV preprocessing matches the training notebook's TensorFlow preprocessing (largest pixel difference 2 of 255, prediction difference 0.0003). Sample slices: OAS1_0001 Non-Demented 91.2%, OAS1_0028 Mild 90.7%, OAS1_0308 Moderate 96.0%, all correct (these people were in the training data, so this checks the plumbing, not accuracy). Heat maps sit on the ventricles and central brain. About 0.2-0.4 s per scan after warm-up. All 9 app tests pass with the real model.",
        "11 Dec, 11:10 am: Added auto-rotate to the app. Training slices (OASIS-1 and our OASIS-2 slices, 248 x 496) have the nose pointing right and a head height / width of 0.51-0.69; hospital images usually show the nose up (about 1.25). The app now turns an upload 90 degrees when the head is taller than wide, and stretches the width to 0.60 when the shape is outside 0.50-0.72; OASIS uploads are untouched (same predictions as before). Test with nose-up copies of the sample people: without it 0001 Non-Demented 60.7%, 0028 Very Mild 45.5% (wrong), 0308 Moderate 36.2%; with it Non-Demented 89.2%, Mild 88.2%, Moderate 94.3%. Nose-down copies also correct (83-89%, Mild 46.9% flagged for review). A note on the result page says when slices were turned. Upload page now shows an example axial slice and says the nose can point up or to the side. New test added; 10 of 10 tests pass.",
        "11 Dec, 11:20 am: Added OASIS-2 demo slices to app_test_samples (first person of each stage with slices 126-134: OAS2_0001, OAS2_0002, OAS2_0007, OAS2_0087; 20 files, now 40 in total). Final model with 5 slices: Non-Demented 96.1%, Very Mild 97.9%, Mild 64.5%, Moderate 96.0%, all correct. OASIS-1 demo people with 5 slices: 91.2% / 81.7% / 90.7% / 78.5%, all correct. Single slice _130: 7 of 8 correct; the OASIS-2 Mild slice alone is called Very Mild (92.6%), which shows why the app uses several slices. All demo people were in the final model's training data; the accuracy figure for new people stays the cross-validation result.",
        "11 Dec, 11:35 am: Sorted app_test_samples into one folder per person: OASIS-1 and OASIS-2, each with 1 Non-Demented, 2 Very Mild, 3 Mild and 4 Moderate folders named with the person ID (files moved, none deleted). Added a READ ME file listing the expected result for each folder and demo tips.",
        "11 Dec, 12:45 pm: Added Try a scan (/try): anyone can analyse slices without logging in and sees the full result (stage, confidence, CDR scale, Grad-CAM slider, hospital finder). Nothing is saved (no database row, no files); images are sent back inside the page. A banner invites guests to create an account to keep scans, follow changes, download PDF reports and get specialist review. Home page now leads with Try a scan; the top bar has a Try a scan link. Upload code shared by both pages (static/js/upload.js, uploaded_slices helper). Also fixed a double bracket in the result text. New test checks that a guest scan stores nothing; 11 of 11 tests pass. Checked in the browser on desktop and phone sizes with the real model (OAS1_0028: Mild 90.7%, 0 scans saved).",
        "11 Dec, 1:35 pm: Hospital finder made worldwide. Place suggestions and text search were limited to India (Geoapify countrycode:in filter), so typing Dallas only found Indian streets named Dallas. Removed the country filter and instead rank results by closeness to the map's current centre (Geoapify proximity bias), so Indian searches still show local places first while places anywhere in the world can be found. Suggestions raised from 6 to 8. Test updated (no country filter, bias sent); 11 of 11 tests pass. Live check to be done in the browser (the map service is not reachable from the test environment). The user confirmed it works.",
        "11 Dec, 2:00 pm: Added two result-page features. (1) Slice by slice: every uploaded slice (up to 12, evenly spread, always including the middle one) now gets its own prediction and its own Grad-CAM; the result page shows them as a strip with a vote summary, and clicking one shows it in the main viewer. Saved scans store them as s00_slice.png / s00_cam.png and slices.json in the scan folder; guest scans send them inside the page. Speed: 0.7-0.9 s for 5 slices, about 3 s for 40. Example: OAS2_0007 (Mild) has 4 slices voting Mild and 1 Very Mild. (2) What this result means: plain-language meaning of the stage and suggested next steps (from guidance.py), plus a not-a-diagnosis note, on the result pages and in the PDF; the PDF also gets a slice-by-slice table. Fixed a double bracket in the PDF. New test; 12 of 12 tests pass. Checked in the browser on desktop and phone, light and dark, and the PDF.",
        "11 Dec, 1:50-2:00 pm: About and Contact pages: removed the guide's name and the college address, team listed in roll-number order (GY, GZ, HE); Contact rebuilt like our old project's page with initials, email and phone cards.",
        "11 Dec, 5:30-7:00 pm: New front-end design across the whole app. The user found the purple design plain and picked a Pinterest reference (a modern green healthcare website). Built a home page mock-up first; replaced the drawn brain picture with a real OASIS slice and our model's real Grad-CAM (OAS1_0028, Mild 90.7%) and a real 5-slice example (OAS2_0007: 4 Mild, 1 Very Mild). After approval, restyled every page: forest green brand (#1D5C47) and deep green sidebar, pill buttons, 22 px rounded cards, Bricolage Grotesque headings (OFL, stored offline) with Atkinson Hyperlegible text, stage colours blue / amber / raspberry / plum (Non-Demented moved from green to blue so green never reads as a result), new logo and favicon, soft green upload area, PDF report in green, dark mode tuned. New home page: hero with floating result cards, four stage cards, clickable slice example, results strip (77.4%, 83.3%, 497 people, 43,431 images) with the cross-validation note, feature cards and a Try a scan banner. Checked 16 pages as patient and admin on desktop and phone, light and dark; no sideways scrolling on phones; 12 of 12 tests pass.",
        "11 Dec, 6:00 pm: Data sharing decision. Read the OASIS data use agreement again: it asks users not to identify participants, not to share data that could rebuild a face, and to credit OASIS. 2D slices cannot do either, so the demo slices and home images will go to the team's GitHub repo with an OASIS credit in the README. The 130 MB model goes in a GitHub Release (GitHub blocks files over 100 MB); .env stays out.",
        "11 Dec, 10:05 pm: Prepared the project for GitHub. New main README.md in the project folder with every setup command in order for teammates (clone, download model.keras from Releases, py -m venv, pip install, .env with a generated SECRET_KEY and the Geoapify key, create-admin, run, tests, git pull), how to use the demo slices, features, retraining notes and the OASIS citations. New .gitignore keeps out .env, .venv, the local database, *.keras (model goes in a Release), dataset zips, kaggle_upload and drive_backup. app/README.md now points to the main README and keeps developer notes. Admin command checked exactly as written.",
        "11 Dec, 10:20 pm: Team admin accounts shared through GitHub. The database stays local, so admins created on one laptop would not reach the others. Added app/team_admins.json (email, name and a one-way scrypt password hash, never the password) and alz_app/team.py: at startup the app creates any listed admin missing on that laptop and never changes existing accounts. New commands add-team-admin (password typed hidden, twice), list-team-admins and remove-team-admin. Rehearsed with two copies: an admin added on one copy logged in on a fresh copy straight away; the file holds no plain password. New test; 13 of 13 tests pass. README step 5 now says to log in with the shared team login.",
        "11 Dec, 10:15 pm: Fixed command-line prompts being interrupted: the background model loading now starts only when the website starts (run.py), not for flask commands, and TensorFlow's info messages are hidden. The user added Sri Charan and Sriram as team admins.",
        "11 Dec, 10:40 pm: Project published on GitHub at https://github.com/yatinreddyG/neuroscan-ad (public, 1 commit, 175 files, about 16 MB; no .env, database, venv, model or dataset zips). Model attached as Release v1.0 (model.keras, 124 MB). Checked from a fresh clone: 13 of 13 tests pass; the released model is byte-for-byte identical to ours (same SHA-256); with the cloned code and the released model, all 8 demo people give the same correct results as on our laptop. README updated with the real repository address.",
        "10 Dec, 10:10 pm: v5 folds 1 and 2 finished. Fold 1: 71.5% (v4 73.6%); fold 2: 72.0% (v4 78.7%), with many false alarms and the Moderate visit called healthy. Over folds 0-2 v5 got 320 of 440 visits right vs 329 for v4, so v4 stays the final model and v5 is reported as a tested idea (likely cause: about 1,000 whole-scan training examples instead of about 30,000 slices, and noisy epoch selection on about 73 validation visits). Built notebooks/07_final_model_all_data.ipynb (scripts/build_notebook_07.py): stage A = the exact cross-validated v4 procedure on all 497 people (12% of people, no Moderate, held out only to pick the best epoch); stage B = retrain from scratch on 100% of people replaying stage A's exact schedule (epochs and learning rate per epoch). Saves model_final_all.keras (for the app), model_stageA_val.keras (fallback), final_info.json (preprocessing, versions, schedule, expected accuracy) and both histories. Dry run on the simulated Kaggle layout passed: all 497 people / 720 visits used, schedule replay correct, reloaded model gives identical predictions.",
        "10 Dec, 5:15 pm: Fold 4 of v4 and fold 0 of v5 finished (they ran at the same time on Kaggle). All result files downloaded, renamed and verified by recomputing each accuracy. v4 pooled over 720 visits / 497 people: 77.4% four-stage, 83.3% binary, sensitivity 72.6%, specificity 89.0%, macro-F1 0.622. v5 fold 0 beat v4 fold 0 (74.7% vs 71.9%, macro-F1 0.759 vs 0.697, Mild 9/17 vs 6/17). v4 + v5 averaged was checked on fold 0 at no GPU cost: 50/50 gave 73.3% (worse than v5), 70% v5 gave the same as v5, so no ensemble. v5 folds 1 and 2 started together on Kaggle (Versions 2 and 3). App Model page and home page now show pooled results, the confusion matrix and the screening trade-off; study guide updated.",
        "10 Dec, 2:30 pm: Designed v5, a whole-scan attention model (notebooks/06_train_v5_wholescan.ipynb, built by scripts/build_notebook_06.py), while folds 3-4 of v4 train. One training example is one scan: 8 slices spread over slices 100-160 (all slices at test time), each prepared exactly as in v4 (2.5D, head crop, 224x352); a shared EfficientNetB3 reads every slice; a gated-attention layer (Ilse et al., 2018) with slice position as an extra input learns which slices matter and combines them; deep supervision keeps a per-slice prediction (loss weight 0.5). Same folds, split, sampling, schedule and test visits as v4, so results compare directly. 11.2 M parameters (v4: 10.8 M); 4 scans x 8 slices = 32 images per step, the same GPU load as v4. Checks: full notebook dry run on the simulated Kaggle layout (all 497 people, test set identical to v4: 146 visits, 100 people); variable slice counts (1, 5, 31); save and reload; and a toy task that needs counting across slices: whole-scan model 100% vs 49% for averaging slice predictions (chance 25%). Plan: run fold 0 and compare with v4 fold 0 (71.9% / macro-F1 0.697 / binary 79.5%); run folds 1-4 only if clearly better.",
        "10 Dec, 1:45 pm: Wrote Project_Study_Guide.docx (38 pages) for the team to study before reviews: medical background (Alzheimer's, MRI, CDR), why version 1 was rejected and what changed, datasets (OASIS-1, OASIS-2, how our OASIS-2 slices were made), preprocessing, splitting and metrics, CNN basics and the four models, the training recipe, all experiments and results, Colab / Kaggle / laptop, the full problems-and-solutions table, the web app (architecture, every library and why, roles, features, database tables, upload pipeline, Grad-CAM, hospital finder, security, folders, running and tests), the design, limitations and future work, about 45 likely reviewer questions with answers, a glossary, a timeline and references. Generated by scripts/guide/build_guide.js so it can be updated with the final 5-fold numbers.",
        "10 Dec, 1:30 pm: First run on Yatin's laptop (Python 3.14.3, TensorFlow 2.22 installed in app/.venv; the 'python' command is not on PATH, so the app is run with .venv\\Scripts\\python.exe). Geoapify key added to app/.env and working: Manikonda search found 15 hospitals. Improvements after testing: place suggestions appear while typing (Geoapify autocomplete, cached, 1 credit per request); neurology / memory / psychiatry centres are now searched up to 30 km with up to 200 candidates (previously only the nearest 40 places inside the chosen distance, which found none); if no dedicated centre exists, large multi-speciality hospitals are shown as likely to have a neurology department. College credit line removed from the footer at Yatin's request. 9/9 tests pass.",
        "10 Dec afternoon (later): Designed and built the app's own look instead of using a template: a 'radiology reading room' style with calm light pages, every MRI image on a black film panel, amethyst purple as the brand colour (the Alzheimer's awareness colour), and stage colours teal, amber, raspberry and plum. Signature element: each result is drawn on the CDR scale (0, 0.5, 1, 2) with the four probabilities as bars and a marker for the overall position. Added a sidebar layout after login, drag-and-drop upload tray with a film strip of the chosen slices, a slider to fade between the MRI slice and Grad-CAM, dark mode, phone layout and a matching PDF report. Font: Atkinson Hyperlegible (Braille Institute, designed for low-vision readers). All libraries and fonts are stored inside the app so the demo works without internet (except the hospital map). Tested in a real browser, including uploading 5 slices end to end; 7/7 tests pass.",
        "10 Dec afternoon: Built the new Flask app backend in MAJOR_PROJECT(FINAL)/app (41 files): patient and admin login with hashed passwords and CSRF protection; patient records with IDs; scan history, progression timeline and a warning when the stage worsens; single or multi-slice upload with the training preprocessing; confidence for all 4 stages; Grad-CAM; low-confidence 'needs specialist review' flag; check that rejects non-MRI images (24/24 screenshots rejected, 11/11 real slices accepted); side-by-side comparison; PDF report; admin dashboard with charts, patient search, review queue, user management and CSV export; hospital finder (Geoapify); model information page; dark mode. 7 automated end-to-end tests pass, using a stand-in model with the same architecture and random weights. Analysis takes about 0.4 s per scan after a one-time warm-up of a few seconds.",
        "10 Dec morning: Fold 2 finished: session accuracy 78.7%, binary 82.7%, macro-F1 0.735. Mean of folds 0-2: about 74.7% session accuracy and 80.7% binary. Pattern across folds: specificity 85-93% but sensitivity 63-69% (Very Mild often called healthy); plan to examine a sensitivity-favouring decision threshold on the pooled predictions.",
        "10 Dec early morning: Fold 1 finished in 1 h 16 min (early stopping). Session accuracy 73.6%, binary 79.9%, consistent with fold 0 (71.9%, 79.5%). Moderate missed in this fold. Decision: report final cross-validation metrics on the pooled predictions of all 5 folds (5 Moderate sessions in total), because each fold's macro-F1 swings with its single Moderate session.",
        "9 Dec evening: ConvNeXt-Tiny v4 fold 0 finished (2 h 40 min). Binary session accuracy 82.2%, the first result above the 80% target; session accuracy 72.6%, session macro-F1 0.661. B3 and ConvNeXt make different mistakes (ConvNeXt: specificity 90.5%; B3: more Mild found), so an ensemble is the next thing to check.",
        "8 Dec night (own laptop): notebook 05 (v4) with EfficientNetB3, fold 0, about 2 h 20 min (B3 + whole-network fine-tuning + 3 JPGs per sample + 600 steps + up to 25 epochs). Slice macro-F1 0.590 to 0.650, binary 76.7% to 79.5%, Moderate slices 97%; session macro-F1 unchanged (0.697). Mild vs Very Mild remains the main weakness. Yatin asked to keep full-length settings for all runs (no shortcuts for speed).",
        "8 Dec: Built notebooks/05_train_combined_v4.ipynb (v4): 3-slice 2.5D input (channels = slices k-2, k, k+2 of the same scan, same head crop), whole network fine-tuned, learning rate 3e-5, up to 25 epochs, mixup 0.1, 600 steps per epoch. Smoke-tested; on the real OASIS-1 package 96.8% of slices have both neighbours (only slices 100 and 160 lack one).",
        "7 Dec night: Moved the project to the spare Google account (uploaded drive_backup contents; main-account copy deleted). Re-ran notebook 03 there on a CPU runtime: recipe and part 1 skipped automatically, part 2 rebuilt in 60.5 min (596 scans, 164 visits, 68 people). Final OASIS-2 set: 83,387 slices, 373/373 visits, 150/150 people, nothing missing; both zips now saved.",
        "7 Dec night: Main Google Drive was 98% full (14.78 of 15 GB), so oasis2_part2_slices.zip was never saved (the small CSV files were). Downloaded the Drive folder to the laptop (MAJOR_PROJECT(FINAL)/drive_backup) and verified part 1: 47,031 of 47,031 images present, matching its manifest, every image passed the CRC check (209 visits, 82 people). Plan: move the project to Yatin's spare Google account and rebuild only part 2 there with notebook 03 (recipe and part 1 are skipped automatically).",
        "7 Dec evening: Created combined patient-level folds (scripts/make_combined_folds.py -> data/folds_combined.csv): 497 people, stratified by worst stage; each fold has exactly 1 Moderate and 8-9 Mild people, and 27-32 OASIS-2 people.",
        "7 Dec evening: Built notebooks/04_train_combined.ipynb: the v2 method on OASIS-1 + OASIS-2, per-visit labels, person-level splits, sampling unit = (person, class), evaluation per scan session and per source dataset. Smoke-tested end to end on dummy data for all 497 people; fold 0 test set has 100 people / 146 sessions including 17 Mild sessions (was 4).",
        "7 Dec: Built notebooks/03_prepare_oasis2.ipynb (CPU runtime). Phase A recreates the Kaggle slicing recipe from official OASIS-1 raw scans (disc 1, subject OAS1_0001) by testing every orientation and brightness scaling, and stops unless the match (correlation) is at least 0.95. Phase B streams OAS2_RAW_PART1 (10 GB) and PART2 (8 GB), cuts slices 100-160 of every scan, labels each visit by its own CDR, and saves zips + manifest to Drive. Tested end to end on synthetic archives: it recovered a hidden recipe exactly (correlation 0.999) and skips finished parts on rerun.",
        "7 Dec: Checked OASIS-2 workbook: 150 people, 373 visits. By worst CDR: 70 Non, 54 Very Mild, 23 Mild, 3 Moderate. Merging would take Mild from 21 to about 44 patients and Moderate from 2 to 5.",
        "Built notebook v2 (notebooks/02_train_fold_v2.ipynb) with the five fixes listed under Decisions; smoke-tested for Custom CNN and EfficientNetB0, and checked the head crop on real slices. Uses the same Drive data as v1; results save to results/v2_<model>_fold<k>.",
        "Night: first honest run, EfficientNetB0 fold 0 on Colab (about 20 min). Slice accuracy 70.0%, macro-F1 0.362; patient accuracy 71.0%. As a yes/no dementia detector it is far better: 90.5% of demented slices and all 16 demented patients flagged, but 28% of healthy patients over-called as Very Mild. Mild recall 11%, Moderate 0%. Found a validation-metric flaw: macro-F1 counted the absent Moderate class as 0 in validation (true 3-class value about 0.69).",
        "Evening: Colab had no free GPU (\"Failed to assign a backend\"). Updated the notebook to also run on Kaggle (free T4, 30 h/week), reading the public imagesoasis dataset directly so only package_files.csv needs uploading. Tested the Kaggle data path on a simulated layout. Plan: retry Colab in about an hour, otherwise use Kaggle.",
      ],
    },
  ],

  background: [
    ["Original project (rejected)", "Flask website: upload an MRI, get a 4-class prediction with Grad-CAM. Custom CNN + EfficientNetB0. Live demo on yatinreddy.com."],
    ["Rejection reason 1", "Predictions were not accurate."],
    ["Rejection reason 2", "Only one feature (upload and predict); other teams had login, database and more."],
    ["Rejection reason 3", "Built and tested on a synthetic demo dataset instead of real data."],
    ["Rejection reason 4", "Accuracy too low (about 60%)."],
    ["Early Dec 2026 (2 days before 6 Dec)", "Tried the 6,400-image Kaggle set with pHash grouping: 99.06% / 85% / 78.4%. Investigation showed near-identical slices from the same brains across splits, so these numbers are not trustworthy."],
    ["Key lesson", "Split by patient. High accuracy on a leaky split is worse than an honest lower number, because examiners who know these datasets will catch it."],
  ],

  files: [
    ["scripts/make_folds_and_package.py", "Creates patient-level folds and the training package from dataset_manifest.csv."],
    ["scripts/build_notebook.py", "Generates the Colab notebook."],
    ["scripts/build_log.js", "Generates this log."],
    ["data/folds.csv", "Each patient's class and fold (0-4)."],
    ["data/package_files.csv", "Every image in the package with patient, class, fold, scan and slice."],
    ["data/oasis1_package.zip", "18,011 training images (upload to Google Drive)."],
    ["notebooks/01_train_fold.ipynb", "v1 training notebook (Colab or Kaggle). Kept for the record."],
    ["notebooks/02_train_fold_v2.ipynb", "v2 training notebook: balanced sampling, less overfitting, head crop, binary results."],
    ["scripts/build_notebook_v2.py", "Generates the v2 notebook."],
    ["notebooks/03_prepare_oasis2.ipynb", "Recreates the Kaggle slicing recipe and builds OASIS-2 slices (CPU runtime)."],
    ["scripts/build_notebook_03.py", "Generates notebook 03."],
    ["scripts/make_combined_folds.py", "Creates combined OASIS-1 + OASIS-2 folds."],
    ["data/folds_combined.csv", "Each person's source, worst stage and fold (0-4); also embedded in notebook 04."],
    ["notebooks/04_train_combined.ipynb", "Training on OASIS-1 + OASIS-2 (GPU)."],
    ["scripts/build_notebook_04.py", "Generates notebook 04."],
    ["notebooks/05_train_combined_v4.ipynb", "v4: combined data with 3-slice (2.5D) input and looser regularisation (GPU)."],
    ["scripts/build_notebook_05.py", "Generates notebook 05."],
    ["results/", "Fold-0 test predictions of v3 B0, v3 B3, v4 B3 and v4 ConvNeXt (used for the ensemble check)."],
    ["kaggle_upload/", "The 5 files uploaded as the private Kaggle dataset alzheimers-oasis-slices (oasis1_package.zip, oasis2_part1/part2_slices.zip, package_files.csv, oasis2_manifest.csv)."],
    ["drive_backup/MAJOR_PROJECT_FINAL", "Laptop copy of the Drive folder (OASIS-2 part 1 verified complete; part 2 missing)."],
    ["Google Drive (spare account): MAJOR_PROJECT_FINAL/", "Working copy used by Colab: oasis1_package.zip, package_files.csv, oasis2/ (both slice zips, manifests, recipe)."],
    ["Drive: MAJOR_PROJECT_FINAL/oasis2/", "OASIS-2 slices (two zips), manifest, recipe.json, recipe_check.png (made by notebook 03)."],
    ["data/oasis2_labels.csv", "OASIS-2 visit labels (CDR, age, sex) from the demographics workbook; also embedded in notebook 03."],
    ["notebooks/07_final_model_all_data.ipynb", "Final model on all 497 people (stage A + stage B); outputs model_final_all.keras for the app. Built by scripts/build_notebook_07.py."],
    ["notebooks/06_train_v5_wholescan.ipynb", "v5 whole-scan attention model (GPU, Kaggle); built by scripts/build_notebook_06.py."],
    ["Project_Study_Guide.docx", "Full explanation of the project and likely reviewer questions with answers (study material for the team)."],
    ["scripts/guide/", "Generates Project_Study_Guide.docx (build_guide.js plus content in part1-4.js)."],
    ["app/", "New web app (Flask). Start: see app/README.md. The trained model goes in app/model/model.keras; the Geoapify key goes in app/.env (copy .env.example)."],
    ["app/model/model_info.json", "Numbers shown on the app's Model page; update with the final pooled 5-fold results."],
    ["app/tools/make_standin_model.py", "Builds a random-weight model with the training architecture, for software testing only."],
    ["app_test_samples/", "20 OASIS-1 slices (5 consecutive slices from one person per class) for trying the app. Local only; do not publish."],
    ["Source data", "D:\\...\\MAJOR_PROJECT UPGRADED\\dataset\\Data and dataset_manifest.csv (unchanged)."],
  ],

  next: [
    "Finish folds 3 and 4 on Kaggle; save v4_b3_fold3/4_test_predictions.csv in results/.",
    "Compute pooled 5-fold metrics, confusion matrix and a sensitivity-favouring threshold check; put them in app/model/model_info.json.",
    "Choose the model for the app (best fold or retrain on all data) and download model.keras from Kaggle Output into app/model/.",
    "Add the Geoapify key to app/.env and test the hospital finder.",
    "Update Project_Study_Guide.docx and app/model/model_info.json with the final pooled 5-fold numbers.",
    "Then deployment and the final report/presentation material.",
  ],
};

// ---------------- helpers ----------------
const FONT = "Arial";
const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const borders = { top: border, bottom: border, left: border, right: border };
const p = (text, opts = {}) => new Paragraph({ spacing: { after: 100 }, ...opts, children: [new TextRun({ text, font: FONT, size: 21, ...(opts.run || {}) })] });
const h1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const h2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const bullet = (t) => new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 60 }, children: [new TextRun({ text: t, font: FONT, size: 21 })] });
const numbered = (t) => new Paragraph({ numbering: { reference: "numbers", level: 0 }, spacing: { after: 60 }, children: [new TextRun({ text: t, font: FONT, size: 21 })] });
const labelLine = (label, text) => new Paragraph({ spacing: { after: 100 }, children: [
  new TextRun({ text: label + ": ", bold: true, font: FONT, size: 21 }), new TextRun({ text, font: FONT, size: 21 })] });

function table(headers, rows, widths) {
  const scale = CONTENT_W / widths.reduce((a, b) => a + b, 0);
  const w = widths.map((x) => Math.floor(x * scale));
  w[w.length - 1] += CONTENT_W - w.reduce((a, b) => a + b, 0);
  const cell = (text, i, head) => new TableCell({
    borders, width: { size: w[i], type: WidthType.DXA },
    shading: head ? { fill: "1F3864", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({ children: [new TextRun({ text, font: FONT, size: 18, bold: head, color: head ? "FFFFFF" : "000000" })] })],
  });
  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA }, columnWidths: w,
    rows: [new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, i, true)) }),
      ...rows.map((r) => new TableRow({ children: r.map((c, i) => cell(String(c), i, false)) }))],
  });
}

// ---------------- document ----------------
const children = [
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun(LOG.title)] }),
  new Paragraph({ spacing: { after: 160 }, children: [new TextRun({ text: LOG.subtitle, font: FONT, size: 26, bold: true, color: "1F3864" })] }),
  ...LOG.meta.map((m) => p(m, { spacing: { after: 40 }, run: { size: 19, color: "404040" } })),
  new Paragraph({ border: { bottom: { style: BorderStyle.SINGLE, size: 8, color: "1F3864", space: 4 } }, spacing: { after: 200 }, children: [] }),

  h1("1. Current Status"),
  labelLine("Stage", LOG.status.stage),
  labelLine("Latest", LOG.status.latest),
  labelLine("Next step", LOG.status.next),
  labelLine("Target", LOG.status.target),

  h1("2. Commitments Checklist (Abstract and Resume)"),
  table(["Commitment", "Source", "Status", "Notes"], LOG.commitments, [30, 15, 13, 42]),

  h1("3. Decisions and Reasons"),
  p("Every key choice and why we made it. Use this section to answer reviewers' \"why did you do X?\" questions."),
  table(["Date", "Decision", "Reason"], LOG.decisions, [12, 38, 50]),

  h1("4. Results Table"),
  p("Every model run. Only rows marked \"Yes\" under Valid are trustworthy results for the report."),
  table(["Date", "Model", "Data / split", "Accuracy", "Macro-F1", "Valid?", "Note"], LOG.results, [10, 17, 22, 10, 10, 12, 19]),

  h1("5. Dated Log"),
];
for (const day of LOG.log) {
  children.push(h2(day.date));
  day.items.forEach((t) => children.push(bullet(t)));
}
children.push(
  h1("6. Background So Far"),
  table(["Topic", "Summary"], LOG.background, [25, 75]),
  h1("7. Files in This Folder"),
  table(["File", "Purpose"], LOG.files, [35, 65]),
  h1("8. Next Steps"),
  ...LOG.next.map(numbered),
);

const doc = new Document({
  styles: {
    default: { document: { run: { font: FONT, size: 21 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: FONT, size: 44, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 0, after: 80 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 28, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 320, after: 140 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 24, bold: true, color: "2E5496" }, paragraph: { spacing: { before: 200, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
    { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [
      new TextRun({ text: "Project Log  |  Page ", font: FONT, size: 16, color: "808080" }),
      new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 16, color: "808080" })] })] }) },
    children,
  }],
});

Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(process.argv[2] || "Project_Log.docx", buf); console.log("written"); });

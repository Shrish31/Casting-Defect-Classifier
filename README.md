# Casting Defect Classifier

Rule-based Python CLI tool built with `NumPy` and `pandas` to classify common metal casting defects, assign confidence scores, identify root causes, and recommend corrective remedies.

## Supported Defects
- Porosity
- Shrinkage
- Cold Shut
- Blowhole
- Sand Inclusion
- Hot Tear

## Features
- Weighted symptom matching (`Shape`: +2, `Location`: +2, `Process_Flag`: +1)
- Low-confidence and tied-score escalation flags (`Needs_Review`)
- Batch CSV diagnosis (`sample_inspections.csv` → `defect_diagnosis_report.csv`)
- Interactive single-sample inspection mode

## Run
```bash
pip install -r requirements.txt
python casting_defect_classifier.py
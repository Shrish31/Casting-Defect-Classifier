import os
import numpy as np
import pandas as pd

defect_table = pd.DataFrame({
    "Defect": [
        "Porosity",
        "Shrinkage",
        "Cold Shut",
        "Blowhole",
        "Sand Inclusion",
        "Hot Tear",
    ],
    "Shape": [
        "round pinhole",
        "jagged cavity",
        "seam or line",
        "large smooth cavity",
        "irregular embedded",
        "jagged crack",
    ],
    "Location": [
        "surface or top",
        "thick section",
        "thin wall",
        "internal or subsurface",
        "near surface",
        "sharp corner or junction",
    ],
    "Process_Flag": [
        "high moisture",
        "poor feeding",
        "low temp",
        "poor venting",
        "weak mold sand",
        "high constraint",
    ],
    "Root_Cause": [
        "Trapped gases from high sand moisture or dissolved gases in melt",
        "Metal contraction without sufficient liquid feeding from risers",
        "Low pouring temperature preventing two metal streams from fusing",
        "Entrapped air/gas pockets due to inadequate mold or core venting",
        "Loose sand particles washed into the cavity during pouring",
        "Tensile stresses during cooling where mold resists contraction",
    ],
    "Remedy": [
        "Reduce sand moisture, degas melt, and maintain pouring temperature",
        "Increase riser size or add chills for directional solidification",
        "Increase pouring temperature and widen/smooth gating channels",
        "Improve mold and core venting, bake cores properly, dry molds",
        "Increase sand strength, improve ramming, and clean mold cavity",
        "Add fillets to sharp corners, use collapsible cores, control cooling",
    ],
})

MIN_CONFIDENCE_SCORE = 3


def normalize_text(text):
    return " ".join(str(text).strip().lower().replace("_", " ").replace("-", " ").split())


def classify_defect(shape, location, flags=None):
    if flags is None:
        flags = []

    shape_clean = normalize_text(shape)
    loc_clean = normalize_text(location)
    flags_clean = {normalize_text(f) for f in flags if str(f).strip()}

    scores = np.zeros(len(defect_table), dtype=float)

    for i in range(len(defect_table)):
        if shape_clean == normalize_text(defect_table.loc[i, "Shape"]):
            scores[i] += 2
        if loc_clean == normalize_text(defect_table.loc[i, "Location"]):
            scores[i] += 2
        if normalize_text(defect_table.loc[i, "Process_Flag"]) in flags_clean:
            scores[i] += 1

    max_score = float(np.max(scores))
    top_indices = np.where(scores == max_score)[0]

    if max_score < MIN_CONFIDENCE_SCORE:
        return {
            "Predicted_Defect": "Uncertain - Manual Inspection Required",
            "Confidence": f"{int(max_score)}/5 (Low)",
            "Root_Cause": "Insufficient matching symptoms for automated classification",
            "Recommended_Remedy": "Escalate to quality inspector for visual/NDT verification",
            "Needs_Review": True,
        }

    if len(top_indices) > 1:
        candidates = ", ".join(defect_table.iloc[top_indices]["Defect"].tolist())
        return {
            "Predicted_Defect": f"Ambiguous ({candidates}) - Manual Review",
            "Confidence": f"{int(max_score)}/5 (Tied)",
            "Root_Cause": "Multiple defects match equally with the given observations",
            "Recommended_Remedy": "Verify additional process logs or inspect part section",
            "Needs_Review": True,
        }

    best = defect_table.iloc[int(top_indices[0])]
    return {
        "Predicted_Defect": best["Defect"],
        "Confidence": f"{int(max_score)}/5",
        "Root_Cause": best["Root_Cause"],
        "Recommended_Remedy": best["Remedy"],
        "Needs_Review": False,
    }


def diagnose_csv(input_path, output_path="defect_diagnosis_report.csv"):
    df = pd.read_csv(input_path)
    results = []

    for _, row in df.iterrows():
        raw_flag = "" if pd.isna(row.get("process_flag", "")) else str(row.get("process_flag", ""))
        flags = [f.strip() for f in raw_flag.split(";") if f.strip()]

        diagnosis = classify_defect(
            shape=row.get("shape", ""),
            location=row.get("location", ""),
            flags=flags,
        )
        diagnosis["Sample"] = row.get("sample_id", "Unknown")
        results.append(diagnosis)

    cols = ["Sample", "Predicted_Defect", "Confidence", "Needs_Review", "Root_Cause", "Recommended_Remedy"]
    report_df = pd.DataFrame(results)[cols]
    report_df.to_csv(output_path, index=False)

    print(f"\nProcessed {len(report_df)} samples -> saved report to '{output_path}'\n")
    print(report_df[["Sample", "Predicted_Defect", "Confidence", "Needs_Review"]].to_string(index=False))
    return report_df


def interactive_check():
    print("\n--- Casting Defect Classifier (Interactive Mode) ---")
    print("Valid shapes   :", ", ".join(defect_table["Shape"].tolist()))
    print("Valid locations:", ", ".join(defect_table["Location"].tolist()))
    print("Valid flags    :", ", ".join(defect_table["Process_Flag"].tolist()))

    sample_id = input("\nSample ID (e.g., Cast-10): ").strip() or "Sample-01"
    shape = input("Observed shape: ").strip()
    location = input("Defect location: ").strip()
    flag_input = input("Process flag(s), optional (semicolon-separated): ").strip()
    flags = [f.strip() for f in flag_input.split(";") if f.strip()]

    res = classify_defect(shape, location, flags)
    print(f"\nResult for {sample_id}:")
    for key, val in res.items():
        print(f"  {key}: {val}")


if __name__ == "__main__":
    print("Casting Defect Classifier")
    print("1. Run batch diagnosis from CSV (sample_inspections.csv)")
    print("2. Enter a single inspection case manually")
    choice = input("Choose option [1/2, default=1]: ").strip() or "1"

    if choice == "2":
        interactive_check()
    else:
        csv_file = "sample_inspections.csv"
        if os.path.exists(csv_file):
            diagnose_csv(csv_file)
        else:
            demo_samples = [
                ("Cast-01", "round pinhole", "surface or top", ["high moisture"]),
                ("Cast-02", "jagged cavity", "thick section", ["poor feeding"]),
                ("Cast-03", "seam or line", "thin wall", ["low temp"]),
                ("Cast-04", "large smooth cavity", "internal or subsurface", ["poor venting"]),
                ("Cast-05", "unknown mark", "side wall", []),
            ]
            rows = []
            for sid, shape, loc, flg in demo_samples:
                r = classify_defect(shape, loc, flg)
                r["Sample"] = sid
                rows.append(r)
            out_df = pd.DataFrame(rows)[["Sample", "Predicted_Defect", "Confidence", "Needs_Review", "Root_Cause", "Recommended_Remedy"]]
            print("\n" + out_df[["Sample", "Predicted_Defect", "Confidence", "Needs_Review"]].to_string(index=False))
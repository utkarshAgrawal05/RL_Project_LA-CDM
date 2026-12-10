"""Convert a raw MIMIC-IV-Ext-CDM PhysioNet download into per-condition pickles.

This reproduces the conversion step from the official MIMIC-CDM repository
(https://github.com/paulhager/MIMIC-Clinical-Decision-Making-Dataset,
``ConvertPhysionet.py``), which LA-CDM's own ``scripts/split_dataset.py``
expects to have already been run. It merges the flat per-table CSVs shipped
on PhysioNet into one ``hadm_info`` record per admission, then splits those
records into the four condition-specific pickles
(``<condition>_hadm_info_first_diag.pkl``) using ``pathology_ids.json``.

Usage:
    python scripts/convert_physionet.py \\
        --data_dir /path/to/mimic-iv-ext-cdm-raw \\
        --output_dir /path/to/output
"""

import argparse
import json
import pickle
from pathlib import Path

import pandas as pd

CONDITIONS = ["appendicitis", "cholecystitis", "diverticulitis", "pancreatitis"]


def _update_hadm(data_dir: Path, filename: str, hadm_info: dict, key: str, hadm_name: str, is_list: bool = False) -> None:
    df = pd.read_csv(data_dir / filename)
    for _, row in df.iterrows():
        _id = row["hadm_id"]
        if _id not in hadm_info:
            continue
        if is_list:
            hadm_info[_id].setdefault(hadm_name, []).append(row[key])
        else:
            hadm_info[_id][hadm_name] = row[key]


def convert(data_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    hadm_info: dict[int, dict] = {}
    hpi_df = pd.read_csv(data_dir / "history_of_present_illness.csv")
    for _id in hpi_df["hadm_id"].to_list():
        hadm_info[_id] = {}

    _update_hadm(data_dir, "history_of_present_illness.csv", hadm_info, "hpi", "Patient History")
    _update_hadm(data_dir, "physical_examination.csv", hadm_info, "pe", "Physical Examination")

    lab_events_df = pd.read_csv(data_dir / "laboratory_tests.csv")
    for _, row in lab_events_df.iterrows():
        _id = row["hadm_id"]
        entry = hadm_info[_id]
        entry.setdefault("Laboratory Tests", {})
        entry.setdefault("Reference Range Lower", {})
        entry.setdefault("Reference Range Upper", {})
        entry["Laboratory Tests"][row["itemid"]] = row["valuestr"]
        entry["Reference Range Lower"][row["itemid"]] = row["ref_range_lower"]
        entry["Reference Range Upper"][row["itemid"]] = row["ref_range_upper"]

    microbiology_df = pd.read_csv(data_dir / "microbiology.csv")
    for _, row in microbiology_df.iterrows():
        _id = row["hadm_id"]
        entry = hadm_info[_id]
        entry.setdefault("Microbiology", {})
        entry.setdefault("Microbiology Spec", {})
        entry["Microbiology"][row["test_itemid"]] = row["valuestr"]
        entry["Microbiology Spec"][row["test_itemid"]] = row["spec_itemid"]

    radiology_df = pd.read_csv(data_dir / "radiology_reports.csv")
    for _, row in radiology_df.iterrows():
        _id = row["hadm_id"]
        hadm_info[_id].setdefault("Radiology", []).append({
            "Note ID": row["note_id"],
            "Modality": row["modality"],
            "Region": row["region"],
            "Exam Name": row["exam_name"],
            "Report": row["text"],
        })

    _update_hadm(data_dir, "discharge_diagnosis.csv", hadm_info, "discharge_diagnosis", "Discharge Diagnosis")
    _update_hadm(data_dir, "icd_diagnosis.csv", hadm_info, "icd_diagnosis", "ICD Diagnosis", is_list=True)
    _update_hadm(data_dir, "discharge_procedures.csv", hadm_info, "discharge_procedure", "Procedures Discharge", is_list=True)

    icd_procedures_df = pd.read_csv(data_dir / "icd_procedures.csv")
    for _, row in icd_procedures_df.iterrows():
        _id = row["hadm_id"]
        entry = hadm_info[_id]
        entry.setdefault("Procedures ICD9", [])
        entry.setdefault("Procedures ICD9 Title", [])
        entry.setdefault("Procedures ICD10", [])
        entry.setdefault("Procedures ICD10 Title", [])
        if row["icd_version"] == 9:
            entry["Procedures ICD9"].append(row["icd_code"])
            entry["Procedures ICD9 Title"].append(row["icd_title"])
        else:
            entry["Procedures ICD10"].append(row["icd_code"])
            entry["Procedures ICD10 Title"].append(row["icd_title"])

    with open(data_dir / "pathology_ids.json") as f:
        patho_ids = json.load(f)

    for condition in CONDITIONS:
        condition_hadm_info = {_id: hadm_info[_id] for _id in patho_ids[condition]}
        out_path = output_dir / f"{condition}_hadm_info_first_diag.pkl"
        with open(out_path, "wb") as f:
            pickle.dump(condition_hadm_info, f)
        print(f"{condition}: {len(condition_hadm_info)} patients -> {out_path}")

    lab_test_mapping_df = pd.read_csv(data_dir / "lab_test_mapping.csv")
    lab_test_mapping_dst = output_dir / "lab_test_mapping.csv"
    lab_test_mapping_df.to_csv(lab_test_mapping_dst, index=False)
    print(f"Copied lab test mapping -> {lab_test_mapping_dst}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a raw MIMIC-IV-Ext-CDM PhysioNet download into per-condition pickles.")
    parser.add_argument("--data_dir", type=str, required=True, help="Directory with the extracted PhysioNet CSVs.")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to write the condition pickles + lab_test_mapping.csv into.")
    args = parser.parse_args()
    convert(Path(args.data_dir), Path(args.output_dir))


if __name__ == "__main__":
    main()

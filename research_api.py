
from flask import Blueprint, jsonify
from pathlib import Path
import json
import csv

# ==========================================================
# SENTINELFL - RESEARCH DATA API
# Integrates existing CSV and JSON research files with Flask.
# ==========================================================

research_bp = Blueprint("research_api", __name__)

BASE_DIR = Path(__file__).resolve().parent


# ==========================================================
# FILE DISCOVERY
# Finds files by name inside the project, excluding .git.
# ==========================================================

def find_file(filename):
    matches = []

    for path in BASE_DIR.rglob(filename):
        if ".git" in path.parts or "__pycache__" in path.parts:
            continue

        if path.is_file():
            matches.append(path)

    if not matches:
        return None

    # Prefer a file inside results/ when duplicate names exist.
    matches.sort(
        key=lambda path: (
            "results" not in path.parts,
            len(path.parts)
        )
    )

    return matches[0]


def file_location(path):
    if path is None:
        return None

    try:
        return str(path.relative_to(BASE_DIR))
    except ValueError:
        return str(path)


# ==========================================================
# JSON READER
# ==========================================================

def load_json(filename):
    path = find_file(filename)

    if path is None:
        return {
            "available": False,
            "file": filename,
            "data": None,
            "error": "File not found"
        }

    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        return {
            "available": True,
            "file": file_location(path),
            "data": data,
            "error": None
        }

    except Exception as e:
        return {
            "available": False,
            "file": file_location(path),
            "data": None,
            "error": str(e)
        }


# ==========================================================
# CSV READER
# ==========================================================

def load_csv(filename):
    path = find_file(filename)

    if path is None:
        return {
            "available": False,
            "file": filename,
            "rows": [],
            "row_count": 0,
            "columns": [],
            "error": "File not found"
        }

    try:
        with path.open(
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as f:

            reader = csv.DictReader(f)
            rows = list(reader)
            columns = reader.fieldnames or []

        return {
            "available": True,
            "file": file_location(path),
            "rows": rows,
            "row_count": len(rows),
            "columns": columns,
            "error": None
        }

    except Exception as e:
        return {
            "available": False,
            "file": file_location(path),
            "rows": [],
            "row_count": 0,
            "columns": [],
            "error": str(e)
        }


def json_data(filename):
    result = load_json(filename)
    return result["data"] if result["available"] else None


def csv_rows(filename):
    result = load_csv(filename)
    return result["rows"] if result["available"] else []


# ==========================================================
# 1. RESEARCH SUMMARY
# ==========================================================

@research_bp.route("/api/research/summary")
def research_summary():

    federated = json_data("federated_results.json")
    model_comparison = json_data("model_comparison.json")
    final_comparison = json_data("final_comparison.json")

    energy_comparison = load_csv("comparison_summary.csv")
    energy_summary = load_csv("energy_summary.csv")

    final_metrics = {}

    if isinstance(federated, dict):
        final_metrics = federated.get("final_metrics", {})

    return jsonify({
        "status": "success",
        "project": "SentinelFL",

        "federated": {
            "algorithm": federated.get("algorithm")
                if federated else None,

            "model": federated.get("model")
                if federated else None,

            "clients": federated.get("client_count")
                if federated else None,

            "rounds": federated.get("rounds")
                if federated else None,

            "training_samples": federated.get("training_samples")
                if federated else None,

            "test_samples": federated.get("test_samples")
                if federated else None,

            "accuracy": final_metrics.get("accuracy"),
            "precision": final_metrics.get("precision"),
            "recall": final_metrics.get("recall"),
            "f1_score": final_metrics.get("f1_score"),
            "specificity": final_metrics.get("specificity"),
            "false_positive_rate": final_metrics.get("false_positive_rate"),
            "false_negative_rate": final_metrics.get("false_negative_rate"),
            "loss": final_metrics.get("loss")
        },

        "model_comparison": model_comparison,
        "final_comparison": final_comparison,

        "energy_comparison": energy_comparison["rows"],
        "energy_summary": energy_summary["rows"],

        "sources": {
            "federated_results": federated is not None,
            "model_comparison": model_comparison is not None,
            "final_comparison": final_comparison is not None,
            "energy_comparison": energy_comparison["available"],
            "energy_summary": energy_summary["available"]
        }
    })


# ==========================================================
# 2. MODEL COMPARISON
# ==========================================================

@research_bp.route("/api/research/comparison")
def research_comparison():

    return jsonify({
        "status": "success",

        "model_comparison": load_json(
            "model_comparison.json"
        ),

        "final_comparison": load_json(
            "final_comparison.json"
        ),

        "centralized_nn": load_json(
            "centralized_nn_results.json"
        ),

        "rf_without_number": load_json(
            "rf_without_number_results.json"
        ),

        "redundancy_ablation": load_json(
            "redundancy_ablation_results.json"
        )
    })


# ==========================================================
# 3. FEDERATED LEARNING
# ==========================================================

@research_bp.route("/api/research/federated")
def research_federated():

    federated = load_json("federated_results.json")

    return jsonify({
        "status": "success",
        "federated_results": federated,
        "iid_results": load_json(
            "iid_vs_noniid_results.json"
        ),
        "noniid_without_number": load_json(
            "iid_vs_noniid_no_number_results.json"
        ),
        "federated_rounds": load_csv(
            "energy_federated_rounds.csv"
        )
    })


# ==========================================================
# 4. IID VS NON-IID
# ==========================================================

@research_bp.route("/api/research/iid-noniid")
def research_iid_noniid():

    return jsonify({
        "status": "success",

        "iid_noniid": load_json(
            "iid_vs_noniid_results.json"
        ),

        "iid_noniid_rounds": load_csv(
            "iid_vs_noniid_round_results.csv"
        ),

        "iid_noniid_no_number": load_json(
            "iid_vs_noniid_no_number_results.json"
        ),

        "iid_noniid_no_number_rounds": load_csv(
            "iid_vs_noniid_no_number_round_results.csv"
        )
    })


# ==========================================================
# 5. ENERGY ANALYSIS
# ==========================================================

@research_bp.route("/api/research/energy")
def research_energy():

    return jsonify({
        "status": "success",

        "energy_summary": load_csv(
            "energy_summary.csv"
        ),

        "energy_round_results": load_csv(
            "energy_round_results.csv"
        ),

        "energy_federated_rounds": load_csv(
            "energy_federated_rounds.csv"
        ),

        "comparison_summary": load_csv(
            "comparison_summary.csv"
        ),

        "participation": load_csv(
            "participation.csv"
        ),

        "round_metrics": load_csv(
            "round_metrics.csv"
        )
    })


# ==========================================================
# 6. COMMUNICATION EFFICIENCY
# ==========================================================

@research_bp.route("/api/research/communication")
def research_communication():

    return jsonify({
        "status": "success",

        "communication_efficiency": load_json(
            "communication_efficiency_results.json"
        ),

        "client_computational_cost": load_csv(
            "client_computational_cost.csv"
        )
    })


# ==========================================================
# 7. DATASET ANALYSIS
# ==========================================================

@research_bp.route("/api/research/dataset")
def research_dataset():

    return jsonify({
        "status": "success",

        "dataset_audit": load_json(
            "dataset_audit.json"
        ),

        "client_distribution": load_csv(
            "client_distribution.csv"
        ),

        "preprocessing_verification": load_csv(
            "preprocessing_verification_report.csv"
        )
    })


# ==========================================================
# 8. FEATURE AUDITS
# ==========================================================

@research_bp.route("/api/research/audits")
def research_audits():

    return jsonify({
        "status": "success",

        "feature_leakage": load_json(
            "feature_leakage_audit.json"
        ),

        "feature_relationships": load_json(
            "feature_relationship_audit.json"
        ),

        "metadata_audit": load_json(
            "group_metadata_audit.json"
        ),

        "feature_label_correlations": load_csv(
            "feature_label_correlations.csv"
        ),

        "feature_pair_correlations": load_csv(
            "feature_pair_correlations.csv"
        ),

        "feature_correlation_report": load_csv(
            "feature_correlation_report.csv"
        ),

        "redundancy_ablation": load_json(
            "redundancy_ablation_results.json"
        )
    })


# ==========================================================
# 9. RESEARCH FILE STATUS
# ==========================================================

@research_bp.route("/api/research/files-status")
def research_files_status():

    expected_files = [
        "federated_results.json",
        "model_comparison.json",
        "final_comparison.json",
        "centralized_nn_results.json",
        "iid_vs_noniid_results.json",
        "iid_vs_noniid_no_number_results.json",
        "communication_efficiency_results.json",
        "dataset_audit.json",
        "feature_leakage_audit.json",
        "feature_relationship_audit.json",
        "group_metadata_audit.json",
        "redundancy_ablation_results.json",
        "energy_summary.csv",
        "energy_round_results.csv",
        "energy_federated_rounds.csv",
        "comparison_summary.csv",
        "participation.csv",
        "round_metrics.csv",
        "client_distribution.csv",
        "preprocessing_verification_report.csv",
        "client_computational_cost.csv",
        "feature_label_correlations.csv",
        "feature_pair_correlations.csv",
        "feature_correlation_report.csv"
    ]

    files = []

    for filename in expected_files:
        path = find_file(filename)

        files.append({
            "filename": filename,
            "available": path is not None,
            "location": file_location(path)
        })

    available_count = sum(
        1 for item in files if item["available"]
    )

    return jsonify({
        "status": "success",
        "total_checked": len(files),
        "available": available_count,
        "missing": len(files) - available_count,
        "files": files
    })

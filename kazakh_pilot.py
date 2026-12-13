"""Validate Kazakh corpus provenance and independently audit saved model results."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import unicodedata

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "kazakh_pilot"


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def validate(records: list[dict], manifest: dict) -> dict:
    """Check structural constraints and synthetic-data provenance."""
    errors: list[str] = []
    expected_labels = manifest["intent_labels"]
    wrappers = {entry["wrapper_id"]: entry for entry in manifest["wrappers"]}
    required = set(manifest["record_fields"])
    ids: list[str] = []
    base_texts: list[str] = []
    paired_texts: list[str] = []
    for row_number, record in enumerate(records, 1):
        tag = record.get("item_id", f"row {row_number}")
        if set(record) != required:
            errors.append(f"{tag}: unexpected or missing fields")
            continue
        if any(not isinstance(value, str) for value in record.values()):
            errors.append(f"{tag}: all record fields must be strings")
            continue
        ids.append(record["item_id"])
        if not re.fullmatch(r"kk-\d{4}", record["item_id"]):
            errors.append(f"{tag}: invalid item ID")
        if record["intent"] not in expected_labels:
            errors.append(f"{tag}: unknown intent")
        base, conversational = record["base_kk"], record["conversational_kk"]
        for name, text in (("base_kk", base), ("conversational_kk", conversational)):
            if not text.strip() or "\n" in text or text != text.strip():
                errors.append(f"{tag}: empty, multiline or untrimmed {name}")
            if text.startswith(("=", "+", "-", "@")):
                errors.append(f"{tag}: spreadsheet formula prefix in {name}")
            if not re.search(r"[А-Яа-яӘәҒғҚқҢңӨөҰұҮүҺһІі]", text):
                errors.append(f"{tag}: no Cyrillic text in {name}")
        base_texts.append(normalized(base))
        paired_texts.append(normalized(conversational))
        wrapper = wrappers.get(record["wrapper_id"])
        if not wrapper or conversational != wrapper["prefix"] + base + wrapper["suffix"]:
            errors.append(f"{tag}: conversational text does not match its recorded wrapper")
        if record["origin"] != "llm_generated":
            errors.append(f"{tag}: synthetic provenance must be retained")
        if record["generator_batch"] != manifest["batch_id"]:
            errors.append(f"{tag}: generation batch mismatch")
    counts = Counter(record.get("intent") for record in records)
    if len(records) != manifest["expected_pairs"]:
        errors.append("Pair count differs from the draft design")
    if set(counts) != set(expected_labels) or any(counts[label] != 20 for label in expected_labels):
        errors.append("Draft must contain 20 pairs for each of its ten intents")
    if len(ids) != len(set(ids)):
        errors.append("Duplicate item IDs")
    if len(base_texts) != len(set(base_texts)):
        errors.append("Duplicate normalized base texts")
    if len(paired_texts) != len(set(paired_texts)):
        errors.append("Duplicate normalized conversational texts")
    if set(base_texts).intersection(paired_texts):
        errors.append("A conversational text is identical to a base text")
    if errors:
        raise ValueError("\n".join(errors))
    return {
        "pairs": len(records),
        "texts": 2 * len(records),
        "intent_counts": dict(sorted(counts.items())),
        "wrapper_counts": dict(sorted(Counter(row["wrapper_id"] for row in records).items())),
        "origins": dict(Counter(row["origin"] for row in records)),
        "unique_normalized_base_texts": len(set(base_texts)),
        "checks": "structural and provenance checks only; not Kazakh fluency or semantic validation",
    }


def audit_directory(directory: Path, evaluation: bool = False) -> dict:
    manifest = json.loads((directory / "generation.json").read_text(encoding="utf-8"))
    stem = "evaluation_pairs" if evaluation else "pairs"
    raw = (directory / f"{stem}.jsonl").read_bytes()
    records = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line]
    result = validate(records, manifest)
    csv_raw = (directory / f"{stem}.csv").read_bytes()
    csv_rows = list(csv.DictReader(io.StringIO(csv_raw.decode("utf-8-sig"))))
    if csv_rows != records:
        raise ValueError("CSV rows differ from JSONL records")
    known = json.loads((ROOT / "data" / "categories.json").read_text(encoding="utf-8"))
    if not set(manifest["intent_labels"]).issubset(known):
        raise ValueError("Pilot uses an intent absent from BANKING77")
    hashes = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
              for name in (f"{stem}.jsonl", f"{stem}.csv")}
    reference = manifest
    if evaluation:
        reference = json.loads((directory / "review.json").read_text(encoding="utf-8"))
        if reference["source_sha256"] != manifest["sha256"]:
            raise ValueError("Review metadata refers to a different generated draft")
        if any(hashlib.sha256((directory/name).read_bytes()).hexdigest() != expected
               for name, expected in manifest["sha256"].items()):
            raise ValueError("The original generated draft was modified")
        originals = [json.loads(line) for line in (directory / "pairs.jsonl").read_text(encoding="utf-8").splitlines()]
        for original, record in zip(originals, records, strict=True):
            for key in ("item_id", "intent", "base_kk", "conversational_kk", "origin"):
                if original[key] != record[key]:
                    raise ValueError("The evaluation snapshot must preserve original text and labels")
        if result["pairs"] != reference["evaluated_pairs"]:
            raise ValueError("Evaluation corpus size differs from its metadata")
    if hashes != reference["sha256"]:
        raise ValueError("Data hashes differ from their provenance manifest")
    content = [{key: row[key] for key in ("item_id", "intent", "base_kk", "conversational_kk")} for row in records]
    content_hash = hashlib.sha256(json.dumps(content, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    review = manifest["review"]
    if evaluation and (reference["content_sha256"] != content_hash or
                       any(reference.get(k) != value for k, value in review.items())):
        raise ValueError("Evaluation snapshot and source review differ")
    reviewed_count = review["human_reviewed_pairs"]
    outcomes = review["outcomes"]
    if (set(outcomes) != {"accepted_without_changes", "revise", "reject"} or
            any(type(n) is not int or n < 0 for n in outcomes.values()) or
            sum(outcomes.values()) != reviewed_count or not 0 <= reviewed_count <= result["pairs"]):
        raise ValueError("Invalid human review totals")
    status = "human_reviewed" if reviewed_count == result["pairs"] else (
        "partially_reviewed" if reviewed_count else "unreviewed")
    if review["status"] != status:
        raise ValueError("Review status differs from reviewed count")
    return {"status": "passed", "human_review_status": status,
            "human_reviewed_pairs": reviewed_count,
            "pairs_awaiting_review": result["pairs"] - reviewed_count,
            **result, "sha256": hashes, "content_sha256": content_hash}


def audit_results(directory: Path, data: Path) -> dict:
    """Independently recompute reported counts, F1, risk and tie-aware AURC."""
    source = [json.loads(line) for line in (data / "evaluation_pairs.jsonl").read_text(encoding="utf-8").splitlines()]
    ids = [row["item_id"] for row in source]
    gold_labels = [row["intent"] for row in source]
    represented = set(gold_labels)
    all_labels = set(json.loads((ROOT / "data" / "categories.json").read_text(encoding="utf-8")))
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    review = json.loads((data / "review.json").read_text(encoding="utf-8"))
    if summary["review"] != review or summary["protocol"] != review["frozen_evaluation_design"]:
        raise ValueError("Stale review metadata in benchmark summary")
    checked = {}
    for name in ("bge", "qwen3", "embeddinggemma", "jina-v5"):
        folder = directory / name
        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        if metrics != summary["models"][name] or metrics["human_review_status"] != review["status"]:
            raise ValueError(f"Summary differs from model metrics: {name}")
        with (folder / "predictions.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != 400:
            raise ValueError(f"Unexpected prediction row count: {name}")
        for variant in ("base", "conversational"):
            part = [row for row in rows if row["variant"] == variant]
            if [row["item_id"] for row in part] != ids or [row["gold"] for row in part] != gold_labels:
                raise ValueError(f"Broken pair IDs or labels: {name}/{variant}")
            for classifier, report in metrics["variants"][variant]["classification"].items():
                predictions = [row[classifier] for row in part]
                if not set(predictions).issubset(all_labels):
                    raise ValueError("Prediction outside the 77 allowed labels")
                correct = sum(first == second for first, second in zip(predictions, gold_labels))
                assert correct == report["correct"]
                assert math.isclose(correct / 200, report["accuracy"], abs_tol=1e-12)
                class_f1 = []
                for label in represented:
                    tp = sum(p == label and g == label for p, g in zip(predictions, gold_labels))
                    fp = sum(p == label and g != label for p, g in zip(predictions, gold_labels))
                    fn = sum(p != label and g == label for p, g in zip(predictions, gold_labels))
                    class_f1.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0)
                assert math.isclose(sum(class_f1) / 10, report["macro_f1_10_gold_classes"], abs_tol=1e-12)
                assert math.isclose(sum(class_f1) / 77, report["macro_f1_all_77_classes"], abs_tol=1e-12)
                assert sum(p not in represented for p in predictions) == report["predictions_outside_10_gold_classes"]
            errors = [row["fusion"] != row["gold"] for row in part]
            for policy, threshold in metrics["thresholds"].items():
                scores = [float(row[policy]) for row in part]
                accepted = [threshold is not None and value >= threshold for value in scores]
                assert accepted == [row[f"{policy}_auto"] == "1" for row in part]
                count, mistakes = sum(accepted), sum(a and e for a, e in zip(accepted, errors))
                report = metrics["variants"][variant]["routing"][policy]
                assert (count, mistakes) == (report["accepted"], report["errors"])
                assert math.isclose(count / 200, report["coverage"], abs_tol=1e-12)
                assert (mistakes / count if count else None) == report["risk"]
                groups = {}
                for score, error in zip(scores, errors):
                    groups.setdefault(score, []).append(error)
                before, cumulative, risks = 0, 0, []
                for score in sorted(groups, reverse=True):
                    tied = groups[score]
                    average_error = sum(tied) / len(tied)
                    risks.extend((cumulative + j * average_error) / (before + j) for j in range(1, len(tied) + 1))
                    before += len(tied)
                    cumulative += sum(tied)
                assert math.isclose(sum(risks) / 200, report["aurc"], abs_tol=1e-12)
        checked[name] = {"prediction_rows": 400, "routing_operating_points": 10,
                         "counts_accuracy_macro_f1_risk_aurc": "passed",
                         "english_reconstruction": metrics["english_reconstruction"]}
    return {"status": "passed", "models": checked,
            "method": "independent standard-library recomputation from saved row predictions"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--evaluation", action="store_true", help="Validate the frozen synthetic evaluation snapshot")
    parser.add_argument("--audit", type=Path, help="Optional path for a structural validation summary")
    parser.add_argument("--results", type=Path, help="Also audit saved Kazakh benchmark results")
    args = parser.parse_args()
    result = audit_directory(args.data, evaluation=args.evaluation)
    if args.results:
        result["results_audit"] = audit_results(args.results, args.data)
    if args.audit:
        args.audit.parent.mkdir(parents=True, exist_ok=True)
        args.audit.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

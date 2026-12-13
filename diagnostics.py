"""Paired representation changes and a controlled label-space diagnostic."""

import csv
import json

import numpy as np
from threadpoolctl import threadpool_limits

from kazakh_benchmark import load_pilot, encode_pilot
from prepare import ROOT, load_split
from robustness_benchmark import MODELS, source_vectors, split_indices, upper_bound_threshold
from run_experiment import group_key, risk_at_threshold, threshold_at_risk


def pilot_calibration(predictions, gold):
    """Split by paired item, fit thresholds only, and evaluate on the other half."""
    rng = np.random.default_rng(42)
    cal = np.concatenate([rng.permutation(np.flatnonzero(gold == label))[:10]
                          for label in np.unique(gold)])
    test = np.setdiff1d(np.arange(len(gold)),cal)
    score = np.array([float(r["learned_gate"]) for r in predictions])
    errors = np.array([r["fusion"] != r["gold"] for r in predictions])
    empirical = threshold_at_risk(score[cal],errors[cal])
    bound, _ = upper_bound_threshold(score[cal],errors[cal])
    results = {}
    for method,threshold in (("empirical",empirical),("bound",bound)):
        results[method] = {"threshold":threshold,
                           "calibration":risk_at_threshold(score[cal],errors[cal],threshold),
                           "test":risk_at_threshold(score[test],errors[test],threshold)}
    return results


def nearest(query, bank, labels):
    return labels[(query @ bank.T).argmax(axis=1)]


def main():
    train, labels = load_split("train")
    groups = np.asarray([group_key(x) for x in train])
    numeric = np.searchsorted(np.unique(labels), labels)
    fit, _, _ = split_indices(numeric, groups, 42)
    records, audit = load_pilot()
    gold = np.array([row["intent"] for row in records])
    restricted_fit = fit[np.isin(labels[fit], np.unique(gold))]
    texts = {"base":[row["base_kk"] for row in records],
             "conversational":[row["conversational_kk"] for row in records]}
    results = {"seed":42,"index_size":len(fit),"restricted_index_size":len(restricted_fit),
               "local_calibration":"Conversational only, 10 random pairs per intent to fit thresholds, 10 to evaluate. English-fitted fusion and three-signal gate.",
               "kazakh_content_sha256":audit["content_sha256"],"models":{}}
    for model in MODELS:
        vectors = source_vectors(model, legacy=True)
        cos = np.sum(vectors["original"] * vectors["held_test"], axis=1)
        row = {"paired_cosine_english":{"mean":float(cos.mean()),"median":float(np.median(cos)),
                                        "p10":float(np.quantile(cos, .1))}}
        kk, _ = encode_pilot(model, texts, audit["content_sha256"], 4)
        with (ROOT / "results" / "kazakh_pilot" / model / "predictions.csv").open(encoding="utf8",newline="") as stream:
            saved = list(csv.DictReader(stream))
        for variant, query in kk.items():
            part = [r for r in saved if r["variant"]==variant]
            assert [r["item_id"] for r in part] == [r["item_id"] for r in records]
            full = nearest(query,vectors["train"][fit],labels[fit])
            np.testing.assert_array_equal(full, [r["cosine_1nn"] for r in part])
            limited = nearest(query,vectors["train"][restricted_fit],labels[restricted_fit])
            row[variant] = {"n":len(gold),"correct_77":int((full==gold).sum()),
                            "correct_10":int((limited==gold).sum()),
                            "outside_10":int((~np.isin(full,np.unique(gold))).sum())}
            if variant == "conversational":
                row["local_calibration"] = pilot_calibration(part,gold)
        results["models"][model] = row
        print(model,row,flush=True)
    (ROOT / "results" / "diagnostics.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()

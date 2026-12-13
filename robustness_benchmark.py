"""Repeat the held-out wrapper experiment with paired grouped splits and risk bounds."""

import argparse
import json

import numpy as np
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from kazakh_benchmark import POLICIES, scores
from prepare import CACHE, ROOT, embedding_path, load_split, with_wrappers
from robustness_inputs import new_inputs
from run_experiment import (RISK_TARGET, curve, group_key, lexical_model, model_scores,
                            risk_at_threshold, semantic_model, threshold_at_risk, write_csv)

OUT = ROOT / "results" / "robustness"
MODELS = ("bge", "embeddinggemma", "jina-v5", "qwen3")
ADAPTATION_MODELS = ("bge","embeddinggemma")
SEEDS = tuple(range(42, 50))
GRID = np.linspace(0, 1, 51)
ALPHAS = np.linspace(0, 1, 11)

def split_indices(labels, groups, seed):
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    fit, held = next(outer.split(groups, labels, groups))
    inner = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
    dev, cal = next(inner.split(held, labels[held], groups[held]))
    dev, cal = held[dev], held[cal]
    if any(set(groups[a]) & set(groups[b]) for a,b in ((fit,dev),(fit,cal),(dev,cal))):
        raise ValueError("A normalized message crossed a training partition")
    return fit, dev, cal

def read_data():
    train, labels = load_split("train")
    original, gold = load_split("test")
    classes = np.unique(labels)
    texts = dict(train=train, original=original, **new_inputs())
    return ({k: np.asarray(v) for k,v in texts.items()}, np.searchsorted(classes,labels),
            np.searchsorted(classes,gold), np.asarray(list(map(group_key, train))))

def partitions(values, fit, dev, cal, augmented):
    def training_rows(idx):
        if augmented:
            return np.concatenate((values["train"][idx], values["seen_train"][idx]))
        return values["train"][idx]
    return training_rows(fit), {
        "dev":training_rows(dev), "source_cal":values["train"][cal],
        "seen_cal":values["seen_train"][cal], **{k:values[k] for k in
        ("original","held_test","cleaned_test","cleaned_original")}}

def train_labels(labels, indices, augmented):
    return np.tile(labels[indices], 2 if augmented else 1)

def lexical_cache(seed, augmented):
    return CACHE / "robustness_heads" / f"lexical-{seed}-{'aug' if augmented else 'original'}.npz"

def precompute_lexical(seed, augmented, texts, labels, split):
    path = lexical_cache(seed, augmented)
    if path.is_file():
        return
    fit, dev, cal = split
    train, queries = partitions(texts, fit, dev, cal, augmented)
    head = lexical_model().fit(train, train_labels(labels, fit, augmented))
    probabilities = {key:head.predict_proba(x) for key,x in queries.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, **probabilities)
    temp.replace(path)

def source_vectors(model, legacy=False):
    if model == "bge":
        v = {k:np.load(embedding_path(s)) for k,s in (("train","train"),("original","test"))}
        if legacy:
            v["held_test"] = np.load(embedding_path("test",wrapped=True))
    else:
        meta = json.loads((ROOT / "results" / "modern" / model / "encoder.json").read_text())
        base = CACHE / model / meta["cache_signature"]
        v = {k:np.load(base / f"{k}.npy") for k in ("train","original")}
        if legacy:
            v["held_test"] = np.load(base / "wrapped.npy")
    return v

def load_vectors(model, texts):
    v = source_vectors(model)
    meta = json.loads((OUT / "encoders" / f"{model}.json").read_text())
    folder = CACHE / "robustness" / model / meta["cache_signature"]
    for key in ("seen_train","held_test","cleaned_test"):
        v[key] = np.load(folder / f"{key}.npy")
    v["cleaned_original"] = v["original"].copy()
    changed = texts["original"] != texts["cleaned_original"]
    if changed.any():
        v["cleaned_original"][changed] = np.load(folder / "cleaned_original.npy")
    return v

def upper_bound_threshold(score, errors):
    # Fixed grid independent of calibration. The family comprises all five gates
    # and all 51 candidates for a given fitted encoder and calibration condition.
    accept = score[:,None] >= GRID
    counts = accept.sum(axis=0)
    wrong = (accept & errors[:,None]).sum(axis=0)
    upper = np.ones(len(GRID))
    valid = counts > wrong
    upper[valid] = beta.isf(.05 / (len(GRID) * len(POLICIES)), wrong[valid]+1, counts[valid]-wrong[valid])
    eligible = np.flatnonzero((counts > 0) & (upper <= RISK_TARGET))
    if not len(eligible):
        return None, None
    i = eligible[0]
    return float(GRID[i]), float(upper[i])

def legacy_cache(seed):
    return CACHE / "robustness_heads" / f"legacy-{seed}.npz"

def legacy_probabilities(seed, texts, labels, split):
    path = legacy_cache(seed)
    if path.is_file():
        return
    fit, dev, cal = split
    head = lexical_model().fit(texts["train"][fit], labels[fit])
    queries = {"dev":texts["train"][dev], "source_cal":texts["train"][cal],
               "original":texts["original"],"held_test":with_wrappers(texts["original"])}
    temporary = path.with_suffix(".tmp.npz")
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez(temporary,**{k:head.predict_proba(x) for k,x in queries.items()})
    temporary.replace(path)

def evaluate(seed, model, augmented, vectors, labels, gold, split, legacy=False):
    fit, dev, cal = split
    if legacy:
        train = vectors["train"][fit]
        queries = {"dev":vectors["train"][dev], "source_cal":vectors["train"][cal],
                   "original":vectors["original"],"held_test":vectors["held_test"]}
        path = legacy_cache(seed)
    else:
        train, queries = partitions(vectors, fit, dev, cal, augmented)
        path = lexical_cache(seed, augmented)
    target_dev = train_labels(labels, dev, augmented)
    semantic = semantic_model().fit(train, train_labels(labels,fit,augmented))
    bank, bank_labels = vectors["train"][fit], labels[fit]
    with np.load(path) as lexical:
        dense = semantic.predict_proba(queries["dev"])
        sparse = lexical["dev"]
        grid = [np.mean((a*sparse + (1-a)*dense).argmax(1) == target_dev) for a in ALPHAS]
        a = float(ALPHAS[np.argmax(grid)])
        def mix(key):
            return a * lexical[key] + (1-a)*semantic.predict_proba(queries[key])
        probs = a*sparse + (1-a)*dense
        features = model_scores(probs, queries["dev"], bank, bank_labels)
        correct = probs.argmax(1) == target_dev
        def gate(x):
            return make_pipeline(StandardScaler(), LogisticRegression(C=1)).fit(x, correct)
        full, reduced = gate(features), gate(features[:,:2])
        scored = {}
        for key, query in queries.items():
            if key == "dev":
                continue
            prob = mix(key)
            target = labels[cal] if key.endswith("_cal") else gold
            errors = prob.argmax(1) != target
            scored[key] = errors, scores(model_scores(prob, query, bank, bank_labels), full, reduced)
    configs = ([("augmentation","seen_cal","original","held_test")] if augmented else [
        ("source","source_cal","original","held_test"), ("strip","source_cal","cleaned_original","cleaned_test"),
        ("wrapped_cal","seen_cal","original","held_test")])
    if legacy:
        configs = [("source","source_cal","original","held_test")]
    rows = []
    for strategy, calibration, orig_key, test_key in configs:
        cal_errors, cal_scores = scored[calibration]
        for policy, cal_score in cal_scores.items():
            cp, upper = upper_bound_threshold(cal_score,cal_errors)
            empirical = threshold_at_risk(cal_score,cal_errors)
            for method, t, u in (("empirical",empirical,None),("bound",cp,upper)):
                mask = cal_score >= t if t is not None else np.zeros(len(cal),bool)
                for variant, key in (("original",orig_key),("held_out",test_key)):
                    errors, all_scores = scored[key]
                    score = all_scores[policy]
                    operating = risk_at_threshold(score, errors, t)
                    rows.append(dict(seed=seed,model=model,strategy=strategy,policy=policy,method=method,
                                     variant="six_wrappers" if legacy and variant=="held_out" else variant,
                                     alpha=a,threshold=t,cal_upper=u,cal_n=len(cal),
                                     cal_accepted=int(mask.sum()),cal_errors=int((mask & cal_errors).sum()),
                                     fit_n=len(fit),dev_n=len(dev),test_n=len(gold),
                                     test_correct=int((~errors).sum()),accuracy=float(np.mean(~errors)),
                                     aurc=float(curve(score, errors).mean()),accepted=operating["accepted"],
                                     errors=operating["errors"],coverage=operating["coverage"],risk=operating["risk"]))
    return rows

def run(args):
    texts, labels, gold, groups = read_data()
    splits = {s:split_indices(labels,groups,s) for s in args.seeds}
    for seed in args.seeds:
        if args.legacy:
            print(f"Six-template replication: lexical head, seed {seed}",flush=True)
            legacy_probabilities(seed,texts,labels,splits[seed])
            continue
        for aug in (False, True):
            print(f"Lexical heads: seed {seed}, augmentation {aug}",flush=True)
            precompute_lexical(seed,aug,texts,labels,splits[seed])
    if args.lexical_only:
        return
    models = args.models or (MODELS if args.legacy else ADAPTATION_MODELS)
    for model in models:
        vectors = source_vectors(model,True) if args.legacy else load_vectors(model,texts)
        for seed in args.seeds:
            path = OUT / ("legacy" if args.legacy else "runs") / f"{model}-{seed}.csv"
            if args.resume and path.is_file():
                continue
            print(f"Evaluating {model}, seed {seed}",flush=True)
            rows = []
            for aug in ((False,) if args.legacy else (False,True)):
                rows.extend(evaluate(seed,model,aug,vectors,labels,gold,splits[seed],args.legacy))
            path.parent.mkdir(parents=True,exist_ok=True)
            temp = path.with_suffix(".tmp")
            write_csv(temp,rows)
            temp.replace(path)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS)
    parser.add_argument("--legacy", action="store_true", help="Repeat the original six-template ablation across all four encoders")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--lexical-only", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Keep completed per-seed result files")
    args = parser.parse_args()
    with threadpool_limits(limits=args.threads):
        run(args)

if __name__ == "__main__":
    main()

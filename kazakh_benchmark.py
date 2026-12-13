"""Evaluate English-fitted classifiers and routers on the synthetic Kazakh pilot."""

import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from kazakh_pilot import DATA as PILOT_DATA, audit_directory
from modern_benchmark import MODELS, TOKEN_LIMIT, empty_kv_cache, save_array
from prepare import CACHE, MODEL_FILES, MODEL_REVISION, ROOT, embedding_path, load_split, sha256
from run_experiment import (
    SEED, curve, group_key, lexical_model, model_scores, nearest_neighbor_probabilities,
    paired, risk_at_threshold, semantic_model, threshold_at_risk, write_csv,
)

OUTPUT = ROOT / "results" / "kazakh_pilot"
REPLICATES = 10_000
POLICIES = ("max_prob", "prob_margin", "neighbors", "score_only_gate", "learned_gate")


def load_pilot():
    audit = audit_directory(PILOT_DATA, evaluation=True)
    records = [json.loads(line) for line in (PILOT_DATA / "evaluation_pairs.jsonl").read_text(encoding="utf-8").splitlines()]
    return records, audit


def encode_pilot(name, texts_by_variant, data_hash, threads, namespace="kazakh_pilot"):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    if name == "bge":
        spec = {"name": "BGE-small", "revision": MODEL_REVISION, "files": MODEL_FILES,
                "prefix": "", "dimensions": 384, "pad_id": 0, "pad_token": "[PAD]",
                "output": "last_hidden_state", "batch": 32, "pooling": "CLS"}
        folder = CACHE
        assets = {file: folder / Path(file).name for file in spec["files"]}
    else:
        spec = {**MODELS[name], "pooling": "exported sentence_embedding" if name == "embeddinggemma" else "last non-padding token"}
        folder = CACHE / name
        assets = {file: folder / file for file in spec["files"]}
    for file, asset in assets.items():
        if not asset.is_file() or sha256(asset) != spec["files"][file]:
            raise ValueError(f"Missing or changed model asset {asset}; run the existing preparation script")
    config = {"encoder": spec, "max_tokens": TOKEN_LIMIT, "data_content_sha256": data_hash}
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:20]
    destination = CACHE / namespace / name / signature
    destination.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(assets["tokenizer.json"]))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    statistics = {}
    for variant, texts in texts_by_variant.items():
        lengths = [len(item.ids) for item in tokenizer.encode_batch([spec["prefix"] + text for text in texts])]
        statistics[variant] = {"rows": len(texts), "maximum_tokens": max(lengths),
                               "rows_over_token_limit": sum(length > TOKEN_LIMIT for length in lengths)}
    metadata = {**config, "cache_signature": signature, "token_statistics": statistics,
                "l2_normalized": True, "precision": "int8 ONNX", "threads": threads}
    if all((destination / f"{variant}.npy").is_file() for variant in texts_by_variant):
        return {variant: np.load(destination / f"{variant}.npy", allow_pickle=False) for variant in texts_by_variant}, metadata

    tokenizer.enable_truncation(max_length=TOKEN_LIMIT)
    tokenizer.enable_padding(pad_id=spec["pad_id"], pad_token=spec["pad_token"], direction="right")
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    model_path = assets["onnx/model_quantized.onnx"]
    session = ort.InferenceSession(model_path.read_bytes() if name == "bge" else str(model_path),
                                   sess_options=options, providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    required = {item.name for item in inputs}
    for variant, texts in texts_by_variant.items():
        if (destination / f"{variant}.npy").is_file():
            continue
        result = np.empty((len(texts), spec["dimensions"]), dtype=np.float32)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        started = perf_counter()
        for offset in range(0, len(texts), spec["batch"]):
            indices = order[offset:offset + spec["batch"]]
            block = offset // (128 * spec["batch"])
            checkpoint = destination / f"{variant}-{block}.npy"
            block_start = block * 128 * spec["batch"]
            block_end = min(block_start + 128 * spec["batch"], len(texts))
            if checkpoint.exists():
                if offset == block_start:
                    result[order[block_start:block_end]] = np.load(checkpoint, allow_pickle=False)
                continue
            batch = tokenizer.encode_batch([spec["prefix"] + texts[i] for i in indices])
            mask = np.asarray([item.attention_mask for item in batch], dtype=np.int64)
            fields = {"input_ids": np.asarray([item.ids for item in batch], dtype=np.int64),
                      "attention_mask": mask,
                      "token_type_ids": np.asarray([item.type_ids for item in batch], dtype=np.int64),
                      "position_ids": np.maximum(mask.cumsum(axis=1) - 1, 0)}
            fields.update(empty_kv_cache(inputs, len(indices)))
            hidden = session.run([spec["output"]], {key: fields[key] for key in required})[0]
            if spec["pooling"] == "CLS":
                vectors = hidden[:, 0, :]
            elif spec["output"] == "sentence_embedding":
                vectors = hidden
            else:
                vectors = hidden[np.arange(len(indices)), mask.sum(axis=1) - 1]
            vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
            result[indices] = vectors
            if namespace != "kazakh_pilot" and offset + len(indices) == block_end:
                save_array(checkpoint, result[order[block_start:block_end]])
            if offset % 512 == 0:
                print(f"{name}/{variant}: {min(offset+len(indices),len(texts))}/{len(texts)} ({perf_counter()-started:.1f}s)",flush=True)
        if not np.isfinite(result).all():
            raise ValueError("Non-finite Kazakh vectors")
        save_array(destination / f"{variant}.npy", result)
    del session
    return {variant: np.load(destination / f"{variant}.npy", allow_pickle=False) for variant in texts_by_variant}, metadata


def english_context():
    train, raw = load_split("train")
    classes = np.unique(raw)
    targets = np.searchsorted(classes, raw)
    groups = np.asarray([group_key(text) for text in train])
    fit, held = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(train,targets,groups))
    dev_idx, cal_idx = next(StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=SEED).split(held,targets[held],groups[held]))
    dev, cal = held[dev_idx], held[cal_idx]
    lexical = lexical_model().fit(np.asarray(train)[fit], targets[fit])
    lexical_scores = {key: lexical.predict_proba(np.asarray(train)[indices]) for key,indices in (("dev",dev),("cal",cal))}
    return classes, targets, fit, dev, cal, lexical, lexical_scores


def scores(features, gate, score_gate):
    return {"max_prob":features[:,0], "prob_margin":features[:,1], "neighbors":features[:,2],
            "score_only_gate":score_gate.predict_proba(features[:,:2])[:,1],
            "learned_gate":gate.predict_proba(features)[:,1]}


def stratified_draws(gold):
    rng = np.random.default_rng(SEED)
    indices = [np.flatnonzero(gold == label) for label in np.unique(gold)]
    return np.concatenate([rng.choice(index, size=(REPLICATES,len(index)), replace=True) for index in indices],axis=1)


def interval(values):
    return np.percentile(values,[2.5,97.5]).tolist()


def check_encoding(threads):
    """Compare fresh English vectors with identical original quantization batches."""
    texts,_=load_split('train')
    original_order=sorted(range(len(texts)),key=lambda i:len(texts[i]))
    result={}
    for name in ['bge',*MODELS]:
        batch=32 if name=='bge' else MODELS[name]['batch']
        starts=sorted({(original_order.index(i)//batch)*batch for i in [0,71,417]})
        indices=[i for start in starts for i in original_order[start:start+batch]]
        if name=='bge':
            expected=np.load(embedding_path('train'),allow_pickle=False)[indices]
        else:
            metadata=json.loads((ROOT/'results'/'modern'/name/'encoder.json').read_text(encoding='utf-8'))
            expected=np.load(CACHE/name/metadata['cache_signature']/'train.npy',allow_pickle=False)[indices]
        probe_texts=[texts[i] for i in indices]
        signature=hashlib.sha256(json.dumps(probe_texts).encode()).hexdigest()
        vectors,_=encode_pilot(name,{'english_probe':probe_texts},signature,threads)
        cosine=np.sum(expected*vectors['english_probe'],axis=1)
        if np.any(cosine<0.9999):
            raise ValueError(f'Fresh encoder does not match original batches: {name}, {cosine.min()}')
        result[name]={'english_train_rows':indices,'batch_size':batch,
                      'batch_context':'same complete length-sorted batches as original training cache',
                      'minimum_cosine_to_original_cached_vectors':float(cosine.min()),
                      'maximum_cosine_to_original_cached_vectors':float(cosine.max())}
    OUTPUT.mkdir(parents=True,exist_ok=True)
    (OUTPUT/'encoding_parity.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print('Fresh encoder parity checks passed for all four encoders',flush=True)


def evaluate_model(name, context, records, audit, threads):
    directory = OUTPUT / name
    directory.mkdir(parents=True, exist_ok=True)
    classes, target, fit, dev, cal, lexical, lexical_scores = context
    if name == "bge":
        previous_dir = ROOT / "results"
        train_vectors = np.load(embedding_path("train"),allow_pickle=False)
        original_vectors = np.load(embedding_path("test"),allow_pickle=False)
    else:
        previous_dir = ROOT / "results" / "modern" / name
        encoder = json.loads((previous_dir / "encoder.json").read_text(encoding="utf-8"))
        existing_cache = CACHE / name / encoder["cache_signature"]
        train_vectors = np.load(existing_cache / "train.npy",allow_pickle=False)
        original_vectors = np.load(existing_cache / "original.npy",allow_pickle=False)
    previous = json.loads((previous_dir / "metrics.json").read_text(encoding="utf-8"))
    texts = {"base":[row["base_kk"] for row in records], "conversational":[row["conversational_kk"] for row in records]}
    vectors, encoding = encode_pilot(name,texts,audit["content_sha256"],threads)
    print(f"{name}: restoring the English-fit heads and gates",flush=True)
    semantic = semantic_model().fit(train_vectors[fit],target[fit])
    alpha = previous["fusion_weight"]
    mix = lambda sparse,dense: alpha*sparse+(1-alpha)*dense
    features = lambda prob,vec: model_scores(prob,vec,train_vectors[fit],target[fit])
    dev_prob = mix(lexical_scores["dev"],semantic.predict_proba(train_vectors[dev]))
    dev_features = features(dev_prob,train_vectors[dev])
    dev_correct = dev_prob.argmax(axis=1) == target[dev]
    gate = make_pipeline(StandardScaler(),LogisticRegression(C=1)).fit(dev_features,dev_correct)
    score_gate = make_pipeline(StandardScaler(),LogisticRegression(C=1)).fit(dev_features[:,:2],dev_correct)
    cal_prob = mix(lexical_scores["cal"],semantic.predict_proba(train_vectors[cal]))
    cal_features = features(cal_prob,train_vectors[cal])
    cal_scores = scores(cal_features,gate,score_gate)
    thresholds = previous["thresholds"]
    for policy,values in cal_scores.items():
        recalculated = threshold_at_risk(values,cal_prob.argmax(axis=1)!=target[cal])
        if thresholds[policy] is None or recalculated is None:
            assert thresholds[policy] == recalculated
        else:
            np.testing.assert_allclose(recalculated,thresholds[policy],rtol=1e-6,atol=1e-7)
    # Verify reconstruction against saved English predictions before using Kazakh results.
    english_texts,_ = load_split("test")
    english_prob = mix(lexical.predict_proba(english_texts),semantic.predict_proba(original_vectors))
    english_features = features(english_prob,original_vectors)
    english_scores = scores(english_features,gate,score_gate)
    with (previous_dir / "predictions.csv").open(encoding="utf-8",newline="") as stream:
        saved = [row for row in csv.DictReader(stream) if row["variant"]=="original"]
    np.testing.assert_array_equal(classes[english_prob.argmax(axis=1)],[row["fusion"] for row in saved])
    for policy,values in english_scores.items():
        np.testing.assert_allclose(values,[float(row[policy]) for row in saved],rtol=1e-5,atol=1e-6)
        np.testing.assert_array_equal(values>=thresholds[policy] if thresholds[policy] is not None else np.zeros(len(saved),bool),
                                      [row[f"{policy}_auto"]=="1" for row in saved])
    gold = np.searchsorted(classes,[row["intent"] for row in records])
    represented = np.unique(gold)
    draws = stratified_draws(gold)
    metrics={"model":name,"encoder_name":encoding["encoder"]["name"],"seed":SEED,
             "pairs":len(records),"human_review_status":audit["human_review_status"],
             "fusion_weight":alpha,"thresholds":thresholds,
             "english_reconstruction":{"all_3080_fused_labels_match":True,"all_five_score_arrays_match":True,"all_acceptance_decisions_match":True},
             "data_sha256":audit["sha256"],"data_content_sha256":audit["content_sha256"],
             "bootstrap":{"replicates":REPLICATES,"unit":"paired item_id","stratified_by":"ten gold intents","seed":SEED},
             "variants":{},"paired_accuracy_change":{}}
    rows=[]
    curves=[]
    correct={}
    routing_scores={}
    fusion_errors={}
    for variant in texts:
        sparse = lexical.predict_proba(texts[variant])
        dense = semantic.predict_proba(vectors[variant])
        prob = mix(sparse,dense)
        nearest = nearest_neighbor_probabilities(vectors[variant],train_vectors[fit],target[fit],len(classes))
        predicted = {key:values.argmax(axis=1) for key,values in {"tfidf":sparse,"semantic":dense,"cosine_1nn":nearest,"fusion":prob}.items()}
        correct[variant] = {key:pred==gold for key,pred in predicted.items()}
        fusion_errors[variant] = ~correct[variant]["fusion"]
        routing_scores[variant] = scores(features(prob,vectors[variant]),gate,score_gate)
        metric={"classification":{},"routing":{},"per_intent_fusion":{}}
        for classifier,pred in predicted.items():
            acc=correct[variant][classifier]
            metric["classification"][classifier]={"correct":int(acc.sum()),"accuracy":float(acc.mean()),
                "accuracy_ci95":interval(acc[draws].mean(axis=1)),
                "macro_f1_10_gold_classes":float(f1_score(gold,pred,labels=represented,average="macro",zero_division=0)),
                "macro_f1_all_77_classes":float(f1_score(gold,pred,labels=np.arange(len(classes)),average="macro",zero_division=0)),
                "predictions_outside_10_gold_classes":int(np.sum(~np.isin(pred,represented)))}
        for policy,values in routing_scores[variant].items():
            rc = curve(values,fusion_errors[variant])
            metric["routing"][policy]={**risk_at_threshold(values,fusion_errors[variant],thresholds[policy]),"aurc":float(rc.mean())}
            curves.extend({"variant":variant,"policy":policy,"coverage":i/len(records),"risk":float(value)} for i,value in enumerate(rc,1))
        for label in represented:
            subset=gold==label
            metric["per_intent_fusion"][classes[label]]={"rows":int(subset.sum()),"correct":int(correct[variant]["fusion"][subset].sum())}
        for i,record in enumerate(records):
            row={"item_id":record["item_id"],"variant":variant,"gold":record["intent"],
                 **{key:classes[pred[i]] for key,pred in predicted.items()}}
            for policy,values in routing_scores[variant].items():
                row[policy]=float(values[i])
                row[f"{policy}_auto"]=int(thresholds[policy] is not None and values[i]>=thresholds[policy])
            rows.append(row)
        metrics["variants"][variant]=metric
    for classifier in correct["base"]:
        difference=correct["conversational"][classifier].astype(int)-correct["base"][classifier]
        metrics["paired_accuracy_change"][classifier]={"estimate":float(difference.mean()),"ci95":interval(difference[draws].mean(axis=1)),
            "mcnemar_conversational_vs_base":paired(correct["conversational"][classifier],correct["base"][classifier])}
    metrics["neighbor_ablation"]={}
    for variant,all_scores in routing_scores.items():
        first,second = all_scores["learned_gate"],all_scores["score_only_gate"]
        errors=fusion_errors[variant]
        first_accept=first>=thresholds["learned_gate"] if thresholds["learned_gate"] is not None else np.zeros(len(records),bool)
        second_accept=second>=thresholds["score_only_gate"] if thresholds["score_only_gate"] is not None else np.zeros(len(records),bool)
        delta=first_accept.astype(int)-second_accept
        bootstrap_aurc=np.empty(REPLICATES)
        for i,index in enumerate(draws):
            bootstrap_aurc[i]=curve(first[index],errors[index]).mean()-curve(second[index],errors[index]).mean()
        metrics["neighbor_ablation"][variant]={
            "coverage_delta":{"estimate":float(delta.mean()),"ci95":interval(delta[draws].mean(axis=1))},
            "aurc_delta":{"estimate":float(curve(first,errors).mean()-curve(second,errors).mean()),"ci95":interval(bootstrap_aurc)}}
    write_csv(directory / "predictions.csv",rows)
    write_csv(directory / "risk_coverage.csv",curves)
    (directory / "encoder.json").write_text(json.dumps(encoding,indent=2)+'\n',encoding='utf-8')
    (directory / "metrics.json").write_text(json.dumps(metrics,indent=2)+'\n',encoding='utf-8')
    print(f"{name}: saved Kazakh results; base/conversational fusion accuracy "
          f"{metrics['variants']['base']['classification']['fusion']['accuracy']:.3f}/"
          f"{metrics['variants']['conversational']['classification']['fusion']['accuracy']:.3f}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=['all','bge',*MODELS],default='all')
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--check-encoding',action='store_true',help='Audit fresh encoding against the original English cache, without fitting models')
    args=parser.parse_args()
    if args.threads<1:
        parser.error('--threads must be positive')
    if args.check_encoding:
        check_encoding(args.threads)
        return
    records,audit=load_pilot()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    review=json.loads((PILOT_DATA/'review.json').read_text(encoding='utf-8'))
    with threadpool_limits(limits=args.threads):
        print('Fitting the original English lexical baseline',flush=True)
        context=english_context()
        for name in ['bge',*MODELS] if args.model=='all' else [args.model]:
            evaluate_model(name,context,records,audit,args.threads)
            gc.collect()
    if all((OUTPUT/name/'metrics.json').is_file() for name in ['bge',*MODELS]):
        models={name:json.loads((OUTPUT/name/'metrics.json').read_text(encoding='utf-8')) for name in ['bge',*MODELS]}
        summary={'protocol':review['frozen_evaluation_design'],'review':review,'models':models}
        (OUTPUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()

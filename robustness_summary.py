"""Audit complete repeated runs and summarize split variability on the fixed test set."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "robustness"
MODELS = ("bge","embeddinggemma","jina-v5","qwen3")
ADAPTATION_MODELS = ("bge","embeddinggemma")
SEEDS = tuple(range(42,50))
STRATEGIES = ("source","strip","wrapped_cal","augmentation")

def stats(values):
    return {"mean": mean(values) if values else None,
            "sd": stdev(values) if len(values)>1 else None, "n": len(values)}

def cost_analysis(cells):
    """Find the lower envelope of measured costs at fixed operating points."""
    results = {}
    for model in ADAPTATION_MODELS:
        lines = {"defer_all":(1.,0.)}
        for strategy in STRATEGIES:
            for method in ("bound","empirical"):
                runs = cells[(model,strategy,"learned_gate",method,"held_out")].values()
                lines[f"{strategy}_{method}"] = (mean(1-r["coverage"] for r in runs),
                                                  mean(r["error_fraction"] for r in runs))
                lines[f"{strategy}_all"] = (0.,mean(1-r["accuracy"] for r in runs))
        intersections = {1.,100.}
        for a,b in lines.values():
            for c,d in lines.values():
                if b != d and 1 < (c-a)/(b-d) < 100:
                    intersections.add((c-a)/(b-d))
        points = sorted(intersections)
        regimes = []
        for left,right in zip(points,points[1:]):
            midpoint = (left+right)/2
            best = min(lines,key=lambda k:lines[k][0]+midpoint*lines[k][1])
            if regimes and regimes[-1]["policy"] == best:
                regimes[-1]["until"] = right
            else:
                regimes.append({"from":left,"until":right,"policy":best})
        results[model] = {"lines":lines,"regimes":regimes}
    return results

def summarize():
    cells = defaultdict(dict)
    protocols = [("legacy", m, 20) for m in MODELS] + [("runs", m, 80) for m in ADAPTATION_MODELS]
    for folder, model, expected_rows in protocols:
        for seed in SEEDS:
            path = OUT / folder / f"{model}-{seed}.csv"
            with path.open(newline="",encoding="utf8") as f:
                rows = list(csv.DictReader(f))
            if len(rows) != expected_rows:
                raise ValueError(f"Incomplete run: {path}")
            for row in rows:
                assert row["model"] == model and int(row["seed"]) == seed
                key = (model,row["strategy"],row["policy"],row["method"],row["variant"])
                values = {k:float(row[k]) if row[k] else None for k in
                          ("threshold","cal_upper","coverage","risk","accuracy","alpha","aurc")}
                n, accepted, errors = (int(row[k]) for k in ("test_n","accepted","errors"))
                assert n == 3080 and 0 <= errors <= accepted <= n
                assert values["coverage"] == accepted/n
                assert values["risk"] == (errors/accepted if accepted else None)
                assert values["accuracy"] == int(row["test_correct"])/n
                cal_count = int(row["cal_accepted"])
                cal_errors = int(row["cal_errors"])
                assert 0 <= cal_errors <= cal_count <= int(row["cal_n"])
                assert (values["threshold"] is None) == (cal_count == 0)
                assert cal_errors <= .05 * cal_count
                if row["method"] == "bound" and cal_count:
                    # Independently invert the binomial tail at the stored CP bound.
                    u = values["cal_upper"]
                    tail = math.fsum(math.comb(cal_count,j) * u**j * (1-u)**(cal_count-j)
                                     for j in range(cal_errors+1))
                    assert math.isclose(tail,.05/255,rel_tol=1e-8)
                    assert math.isclose(50*values["threshold"],round(50*values["threshold"]),abs_tol=1e-10)
                values["error_fraction"] = errors/n
                assert int(row["fit_n"]) + int(row["dev_n"]) + int(row["cal_n"]) == 10003
                if seed in cells[key]:
                    # Both suites share the source classifier and original condition.
                    assert key[1] == "source" and key[-1] == "original" and values == cells[key][seed]
                    continue
                if key[3] == "bound":
                    if values["threshold"] is None:
                        assert not accepted and values["cal_upper"] is None
                    else:
                        assert 0 <= values["cal_upper"] <= .05 and int(row["cal_accepted"])>0
                cells[key][seed] = values
    if len(cells) != len(MODELS)*20 + len(ADAPTATION_MODELS)*70 or any(set(rows)!=set(SEEDS) for rows in cells.values()):
        raise ValueError("Missing repeat or comparison cell")
    summary = []
    for key, by_seed in sorted(cells.items()):
        entries = list(by_seed.values())
        summary.append(dict(zip(("model","strategy","policy","method","variant"),key)) |
                       {metric:stats([r[metric] for r in entries if r[metric] is not None])
                        for metric in ("accuracy","coverage","risk","aurc")} |
                       {"seeds_above_target":sum(r["risk"] is not None and r["risk"]>.05 for r in entries)})
    ablations = {}
    for model in MODELS:
        def deltas(metric):
            gates = [cells[(model,"source",g,"empirical","six_wrappers")]
                     for g in ("learned_gate","score_only_gate")]
            return [gates[0][s][metric]-gates[1][s][metric] for s in SEEDS]
        d = deltas("aurc")
        count, negative = sum(x!=0 for x in d), sum(x<0 for x in d)
        tail = sum(math.comb(count,i) for i in range(min(negative,count-negative)+1)) / 2**count
        ablations[model] = {"delta_aurc":stats(d),"delta_coverage":stats(deltas("coverage")),
                             "negative_aurc_deltas":negative,"nonzero_deltas":count,
                             "p_sign":min(1,2*tail)}
    ordered = sorted(ablations, key=lambda m:ablations[m]["p_sign"])
    previous = 0
    for i,m in enumerate(ordered):
        previous = max(previous,min(1,(len(ordered)-i)*ablations[m]["p_sign"]))
        ablations[m]["p_holm"] = previous
    changes = {}
    for model in ADAPTATION_MODELS:
        base = cells[model,"source","learned_gate","bound","held_out"]
        augmented = cells[model,"augmentation","learned_gate","bound","held_out"]
        delta = [augmented[s]["accuracy"] - base[s]["accuracy"] for s in SEEDS]
        changes[model] = {"accuracy_delta":stats(delta),"higher_accuracy_splits":sum(d>0 for d in delta)}
    result = {"seeds":list(SEEDS), "test_rows":3080, "summaries":summary, "augmentation":changes,
              "paired_ablations":ablations,"cost":cost_analysis(cells)}
    return result

def update_readme(result, check=False):
    lookup = {(r["model"],r["strategy"],r["policy"],r["method"],r["variant"]):r
              for r in result["summaries"]}
    names = {"bge":"BGE-small","embeddinggemma":"EmbeddingGemma","jina-v5":"Jina v5 Nano","qwen3":"Qwen3"}
    labels = dict(source="Original training and calibration",strip="Strip social phrases",
                  wrapped_cal="Wrapped calibration",augmentation="Augmented training and wrapped calibration")
    def number(stat, factor=100):
        if stat["mean"] is None:
            return "undefined"
        if stat["sd"] is None:
            return f"{factor*stat['mean']:.2f}"
        return f"{factor*stat['mean']:.2f} ± {factor*stat['sd']:.2f}"
    lines = ["## Routing on unseen conversational templates","",
             "BGE-small and EmbeddingGemma use 12 templates for training and calibration and 12 different templates for the paired official test. "
             "Each of eight grouped splits refits both classifiers, the lexical probability weight (0–1), both learned gates and all thresholds. "
             "Training augmentation adds one wrapped copy per fit example. The nearest-neighbor index uses only original fit examples.","",
             "Results below use the gate with neighbors and one-sided Clopper–Pearson bounds on a predetermined threshold grid. "
             "Bonferroni correction covers 51 candidates and five gates per fitted encoder and calibration condition. "
             "Eligible thresholds have upper bounds at most 5%. Certification assumptions concern independent calibration draws from a matching population. "
             "Test errors under new templates are measured separately. Values are mean ± sample SD across splits on the same 3,080 requests.","",
             "| Encoder | Strategy | Held-out accuracy (%) | Coverage (%) | Accepted risk (%) |",
             "| --- | --- | ---: | ---: | ---: |"]
    for m in ADAPTATION_MODELS:
        for strategy in STRATEGIES:
            r=lookup[m,strategy,"learned_gate","bound","held_out"]
            lines.append(f"| {names[m]} | {labels[strategy]} | {number(r['accuracy'])} | {number(r['coverage'])} | {number(r['risk'])} |")
    lines += ["", "For each of the four encoders we also refit the original classifier and both gates on the same eight splits. "
              "The following table compares thresholds on original messages using the gate with neighbors.","",
              "| Encoder | Empirical coverage (%) | Upper-bound coverage (%) | Empirical risk (%) | Upper-bound risk (%) | Splits above 5% (bound) |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for m in MODELS:
        a,b=(lookup[m,"source","learned_gate",method,"original"] for method in ("empirical","bound"))
        lines.append(f"| {names[m]} | {number(a['coverage'])} | {number(b['coverage'])} | {number(a['risk'])} | {number(b['risk'])} | {b['seeds_above_target']}/{b['risk']['n']} |")
    lines += ["","Paired comparison of the source gate with vs. without neighbors on the initial six-template stress test. Negative Δ AURC favors adding neighbors. "
              "The two-sided sign test uses paired split differences, with Holm adjustment for four encoders.","",
              "| Encoder | Δ AURC × 1,000 | Δ empirical coverage (pp) | Lower AURC (splits) | Holm p |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for m in MODELS:
        a=result["paired_ablations"][m]
        lines.append(f"| {names[m]} | {number(a['delta_aurc'],1000)} | {number(a['delta_coverage'])} | {a['negative_aurc_deltas']}/8 | {a['p_holm']:.4f} |")
    lines += ["", "Per-split counts, calibration bounds and all five scores are available in the "
              "[results directory](results/robustness/). The testing framework follows "
              "[Angelopoulos et al.](https://arxiv.org/abs/2110.01052)."]
    start,end="<!-- robustness:begin -->","<!-- robustness:end -->"
    path=ROOT/"README.md"
    text=path.read_text(encoding="utf8")
    if start in text:
        before,body=text.split(start,1)
        _,after=body.split(end,1)
    else:
        before,after=text.split("## Results\n",1)
        after="\n\n## Results\n"+after
    updated = before+start+"\n"+"\n".join(lines)+"\n"+end+after
    if check:
        if text != updated:
            raise ValueError("README tables differ from the saved results")
    else:
        path.write_text(updated,encoding="utf8")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true",help="Check archived tables without changing files")
    args = parser.parse_args()
    summary = summarize()
    path = OUT / "summary.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf8")) != json.loads(json.dumps(summary)):
            raise ValueError("Saved summary differs from per-split measurements")
    else:
        path.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8")
    update_readme(summary, args.check)

#!/usr/bin/env python3
"""Paired matched-seed retrieval analysis for JIMC-0029-2026 revision.
Reads existing evaluation JSON only. No training or model selection.
"""
from __future__ import annotations
import argparse,csv,itertools,json,math,statistics
from pathlib import Path

SEEDS=(7,123,2025)
METHODS=("random","alignment","quality")
BENCHMARKS=("internal","msrvtt")
DIRECTIONS=("text_to_video","video_to_text")
METRICS=("R@1","R@5","R@10","MedianRank","MeanRank")
RECALL={"R@1","R@5","R@10"}
COMPARISONS=(("quality","random"),("quality","alignment"),("alignment","random"))
T_CRIT_95_DF2=4.302652729911275

def filename(method,seed,benchmark):
    suffix="epoch5_internal" if benchmark=="internal" else "msrvtt"
    return f"rev26c_{method}_seed{seed}_{suffix}.json"
def write_csv(path,data,fields):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data)
def mean_sd(values):
    return statistics.mean(values),statistics.stdev(values) if len(values)>1 else 0.
def ci95_t(values):
    m,s=mean_sd(values);n=len(values)
    margin=T_CRIT_95_DF2*s/math.sqrt(n)
    return m-margin,m+margin
def exact_signflip_p(diffs):
    """Exact two-sided mean-magnitude sign-flip p, including observed pattern."""
    observed=abs(statistics.mean(diffs))
    distribution=[abs(statistics.mean(s*x for s,x in zip(signs,diffs)))
                  for signs in itertools.product((-1,1),repeat=len(diffs))]
    return sum(v>=observed-1e-10 for v in distribution)/len(distribution)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--evaluation-dir",type=Path,default=Path("results/evaluation"))
    p.add_argument("--output-dir",type=Path,default=Path("results/revision_2026/statistics"))
    a=p.parse_args()
    a.output_dir.mkdir(parents=True,exist_ok=True)
    data={};missing=[]
    for benchmark,method,seed in itertools.product(BENCHMARKS,METHODS,SEEDS):
        f=a.evaluation_dir/filename(method,seed,benchmark)
        if not f.is_file():missing.append(str(f));continue
        raw=json.loads(f.read_text(encoding="utf-8"))
        if int(raw.get("pairs",-1))!=1000:
            raise ValueError(f"Unexpected evaluation length in {f}")
        if not all(d in raw and all(k in raw[d] for k in METRICS) for d in DIRECTIONS):
            raise ValueError(f"Missing metric/direction in {f}")
        # Manifest filenames and source run naming are checked for each result.
        expected_input="internal_eval_1k.csv" if benchmark=="internal" else "msrvtt_test_1k.csv"
        if Path(raw.get("input","")).name.lower()!=expected_input:
            raise ValueError(f"Unexpected evaluation manifest in {f}: {raw.get('input')}")
        if str(raw.get("run_name",""))!=f.stem:
            raise ValueError(f"Run-name mismatch in {f}")
        data[benchmark,method,seed]=raw
    if missing:
        raise SystemExit("MISSING EVALUATION JSONS; no partial result written:\n"+"\n".join(missing))
    individual=[];aggregate=[];paired=[]
    for benchmark,direction,metric in itertools.product(BENCHMARKS,DIRECTIONS,METRICS):
        for method in METHODS:
            v=[float(data[benchmark,method,seed][direction][metric]) for seed in SEEDS]
            m,s=mean_sd(v);lo,hi=ci95_t(v)
            aggregate.append(dict(benchmark=benchmark,direction=direction,metric=metric,
                method=method,n=3,mean=round(m,5),sample_sd=round(s,5),
                t_ci95_low=round(lo,5),t_ci95_high=round(hi,5),units="percent" if metric in RECALL else "rank"))
            for seed,x in zip(SEEDS,v):
                individual.append(dict(benchmark=benchmark,direction=direction,metric=metric,
                                       method=method,seed=seed,value=round(x,6)))
        for method,baseline in COMPARISONS:
            differences=[float(data[benchmark,method,seed][direction][metric])
                        -float(data[benchmark,baseline,seed][direction][metric]) for seed in SEEDS]
            m,s=mean_sd(differences);lo,hi=ci95_t(differences)
            paired.append(dict(benchmark=benchmark,direction=direction,metric=metric,
                 comparison=method+"_minus_"+baseline,
                 seed7=round(differences[0],5),seed123=round(differences[1],5),
                 seed2025=round(differences[2],5),n=3,
                 paired_mean=round(m,5),paired_sample_sd=round(s,5),
                 paired_t_ci95_low=round(lo,5),paired_t_ci95_high=round(hi,5),
                 exact_two_sided_signflip_p=round(exact_signflip_p(differences),6),
                 units="percentage_points" if metric in RECALL else "rank_units"))
    write_csv(a.output_dir/"individual_metrics.csv",individual,
              ["benchmark","direction","metric","method","seed","value"])
    write_csv(a.output_dir/"aggregate_metrics.csv",aggregate,
              ["benchmark","direction","metric","method","n","mean","sample_sd","t_ci95_low","t_ci95_high","units"])
    write_csv(a.output_dir/"paired_comparisons.csv",paired,
              ["benchmark","direction","metric","comparison","seed7","seed123","seed2025","n","paired_mean","paired_sample_sd",
               "paired_t_ci95_low","paired_t_ci95_high","exact_two_sided_signflip_p","units"])
    summary={"matched_seeds":list(SEEDS),"methods":list(METHODS),"benchmarks":list(BENCHMARKS),
        "evaluation_json_files":len(data),"aggregate_rows":len(aggregate),"paired_rows":len(paired),
        "test":"exact 2-sided sign-flip test on three paired seed differences (8 possible sign combinations)",
        "confidence_interval":"Descriptive Student t 95% interval, df=2, critical value 4.30265; assumes independent approximately normal paired differences; n=3 makes this fragile",
        "limitations":["Three seeds have low power; minimum attainable two-sided exact sign-flip p is 0.25.",
                       "Optimization-seed variation on fixed manifests does not estimate random-subset sampling variation.",
                       "Paired seeds control shared RNG labels, not all sources of data-dependent stochasticity.",
                       "Intervals are across training runs, not query-level resampling uncertainty.",
                       "One-caption MSR-VTT results are not standard multi-caption MSR-VTT benchmark results.",
                       "Multiple comparisons are descriptive; no multiple-testing adjusted discovery claims."]}
    (a.output_dir/"analysis_metadata.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print("Validated 18 evaluations: 3 methods x 3 seeds x 2 benchmarks")
    print("Paired Quality minus Random, text-to-video Recall@1/5/10:")
    for r in paired:
        if r["comparison"]=="quality_minus_random" and r["direction"]=="text_to_video" and r["metric"] in RECALL:
            print(f"  {r['benchmark']} {r['metric']}: mean {r['paired_mean']:+.3f} pp, "
                  f"95% t CI [{r['paired_t_ci95_low']:+.3f}, {r['paired_t_ci95_high']:+.3f}], "
                  f"exact sign-flip p={r['exact_two_sided_signflip_p']:.3f}")
    print("Saved:",a.output_dir)
if __name__=="__main__":main()

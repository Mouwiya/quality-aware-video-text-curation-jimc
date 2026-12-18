#!/usr/bin/env python3
"""Post-hoc near-duplicate sensitivity on frozen internal 1K.

Re-embeds all original examples, checks FULL metrics against an existing result,
then excludes predeclared query AND gallery IDs. Never edits original splits,
checkpoints, or evaluation JSONs. Screening candidates are NOT confirmed leaks.
"""
from __future__ import annotations
import argparse,csv,json,hashlib,time
from datetime import datetime,timezone
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import XCLIPModel,XCLIPProcessor
from evaluate_retrieval import choose_device,load_rows,sample_video,preprocess_batch,metrics

DEFAULT_FLAGGED=("1011599516","4890218")
METRICS=("R@1","R@5","R@10","MedianRank","MeanRank")

def sha256(path):
 h=hashlib.sha256()
 with path.open("rb") as f:
  for block in iter(lambda:f.read(1048576),b""):h.update(block)
 return h.hexdigest()

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--method",choices=["random","alignment","quality","pretrained"],required=True)
 p.add_argument("--seed",type=int,choices=[7,123,2025],default=123)
 p.add_argument("--manifest",type=Path,default=Path("data/splits/internal_eval_1k.csv"))
 p.add_argument("--evaluation-dir",type=Path,default=Path("results/evaluation"))
 p.add_argument("--output-dir",type=Path,default=Path("results/revision_2026/duplicate_sensitivity"))
 p.add_argument("--exclude-ids",nargs="+",default=list(DEFAULT_FLAGGED))
 p.add_argument("--batch-size",type=int,default=4)
 p.add_argument("--device",choices=["auto","cuda","cpu"],default="auto")
 p.add_argument("--tolerance",type=float,default=0.025,help="Max absolute recall/rank discrepancy versus original full-evaluation JSON")
 a=p.parse_args()
 if len(set(a.exclude_ids))!=len(a.exclude_ids):p.error("Duplicate exclusion IDs")
 if not a.manifest.is_file():p.error("Missing manifest")
 run=(f"rev26c_{a.method}_seed{a.seed}_epoch5_internal" if a.method!="pretrained" else "pretrained_xclip")
 old=a.evaluation_dir/f"{run}.json"
 if not old.is_file():p.error(f"Cannot find pre-existing full-evaluation JSON: {old}")
 original=json.loads(old.read_text(encoding="utf-8"))
 if original.get("run_name")!=run or int(original.get("pairs",-1))!=1000:p.error("Original evidence mismatch")
 if Path(original.get("input","")).name.lower()!=a.manifest.name.lower():p.error("Original evaluation manifest mismatch")
 if int(original.get("num_frames",-1))!=8:p.error("Original inference frame count mismatch")
 model_id=("microsoft/xclip-base-patch32" if a.method=="pretrained" else
           f"results/checkpoints/rev26c_{a.method}_10k_fixedsubset_trainseed{a.seed}/final")
 if a.method!="pretrained" and not (Path(model_id)/"config.json").is_file():p.error("Missing checkpoint")
 if str(original.get("model"))!=model_id:p.error(f"Original model reference differs: {original.get('model')} != {model_id}")
 rows=load_rows(a.manifest,0)
 if len(rows)!=1000 or len({r["videoid"] for r in rows})!=1000:p.error("Unexpected manifest length/duplicate")
 positions=[i for i,r in enumerate(rows) if r["videoid"] in set(a.exclude_ids)]
 if len(positions)!=len(a.exclude_ids):p.error("Some flagged IDs absent from manifest")
 label=f"{a.method}_seed{a.seed}" if a.method!="pretrained" else "pretrained"
 dest=a.output_dir/f"{label}_internal_998_diagnostic.json"
 if dest.exists():p.error(f"Refusing to overwrite existing result: {dest}")
 device=choose_device(a.device)
 processor=XCLIPProcessor.from_pretrained(model_id)
 model=XCLIPModel.from_pretrained(model_id).to(device).eval()
 model.requires_grad_(False)
 video_features=[];text_features=[]
 t0=time.time()
 for st in range(0,len(rows),a.batch_size):
  batch=rows[st:st+a.batch_size]
  frames=[sample_video(r["local_video_path"],8) for r in batch]
  inp=preprocess_batch(processor,[r["name"] for r in batch],frames)
  inp={k:v.to(device) for k,v in inp.items()}
  with torch.inference_mode(),torch.autocast(device_type=device,dtype=torch.float16,enabled=device=="cuda"):
   ve=model.get_video_features(pixel_values=inp["pixel_values"])
   te=model.get_text_features(input_ids=inp["input_ids"],attention_mask=inp.get("attention_mask"))
  video_features.append(F.normalize(ve.float(),dim=-1).cpu())
  text_features.append(F.normalize(te.float(),dim=-1).cpu())
  if min(st+a.batch_size,len(rows))%200==0:print("Embedded",min(st+a.batch_size,len(rows)),"/ 1000",flush=True)
 sim=torch.cat(text_features) @ torch.cat(video_features).T
 full={"text_to_video":metrics(sim),"video_to_text":metrics(sim.T)}
 differences={}
 for d in ("text_to_video","video_to_text"):
  for metric in METRICS:
   dif=abs(float(full[d][metric])-float(original[d][metric]))
   differences[d+"_"+metric]=dif
 if max(differences.values())>a.tolerance:
  raise SystemExit("FULL METRIC MISMATCH: largest abs difference "
                   +str(max(differences.values()))+"; NO output saved. Check eval code, checkpoint, manifest.")
 retained=[i for i in range(len(rows)) if i not in set(positions)]
 cut=sim[retained][:,retained]
 subset={"text_to_video":metrics(cut),"video_to_text":metrics(cut.T)}
 delta={d:{m:round(subset[d][m]-full[d][m],6) for m in METRICS}
        for d in ("text_to_video","video_to_text")}
 result={"analysis":"post_hoc_diagnostic_not_independent_test",
  "created_at_utc":datetime.now(timezone.utc).isoformat(),
  "run":run,"model":model_id,"manifest_sha256":sha256(a.manifest),
  "original_json_sha256":sha256(old),"original_pairs":1000,"retained_pairs":len(retained),
  "excluded_videoids":sorted(a.exclude_ids),"excluded_positions_zero_based":positions,
  "policy":"remove flagged videos from BOTH text query and video candidate galleries, recompute all ranks",
  "validation":"full results re-evaluated and compared to saved original before accepting diagnostic",
  "max_full_metric_abs_difference":max(differences.values()),
  "full_recomputed":full,"excluded_recomputed":subset,"delta_excluded_minus_full":delta,
  "elapsed_seconds":time.time()-t0,
  "limitations":["Flagged pairs reflect visually related footage, not confirmed temporal duplication.",
  "Exclusions were chosen post-hoc after viewing screening results; do not present as independent benchmark.",
  "Difference can arise from gallery-size reduction as well as potential contamination.",
  "This does not adjust for all near-duplicate relationships or unseen overlap."]}
 a.output_dir.mkdir(parents=True,exist_ok=True)
 dest.write_text(json.dumps(result,indent=2),encoding="utf-8")
 print("PASS: full metrics consistent with pre-existing evaluation; max discrepancy",round(max(differences.values()),6))
 print("Removed evaluation IDs:",", ".join(a.exclude_ids),"| remaining:",len(retained))
 for d in ("text_to_video","video_to_text"):
  print(d,"full:",{m:round(full[d][m],3) for m in ("R@1","R@5","R@10")})
  print(d,"excluded:",{m:round(subset[d][m],3) for m in ("R@1","R@5","R@10")})
 print("Saved:",dest)
if __name__=="__main__":main()

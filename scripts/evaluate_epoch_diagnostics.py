#!/usr/bin/env python3
"""Run read-only internal retrieval diagnostics on retained epoch checkpoints.
Never selects a checkpoint or overwrites existing evaluations.
"""
import argparse,subprocess,sys,json
from pathlib import Path
def main():
 p=argparse.ArgumentParser()
 p.add_argument("--seed",type=int,default=123,choices=[7,123,2025])
 p.add_argument("--epochs",type=int,nargs="+",default=[1,2,3,4])
 p.add_argument("--methods",nargs="+",choices=["random","alignment","quality"],default=["random","alignment","quality"])
 p.add_argument("--input",type=Path,default=Path("data/splits/internal_eval_1k.csv"))
 p.add_argument("--output-dir",type=Path,default=Path("results/evaluation"))
 p.add_argument("--batch-size",type=int,default=4)
 p.add_argument("--device",default="cuda")
 a=p.parse_args()
 if not a.input.is_file():p.error("Missing evaluation manifest")
 planned=[]
 for method in a.methods:
  for epoch in a.epochs:
   ckpt=Path(f"results/checkpoints/rev26c_{method}_10k_fixedsubset_trainseed{a.seed}/epoch_{epoch}")
   if not (ckpt/"config.json").is_file():p.error(f"Missing checkpoint: {ckpt}")
   name=f"rev26c_{method}_seed{a.seed}_epoch{epoch}_internal"
   dest=a.output_dir/f"{name}.json"
   planned.append((method,epoch,ckpt,name,dest))
 print("Validated",len(planned),"planned evaluation checkpoints.",flush=True)
 for index,(method,epoch,ckpt,name,dest) in enumerate(planned,1):
  if dest.exists():
   existing=json.loads(dest.read_text(encoding="utf-8"))
   if existing.get("run_name")!=name or existing.get("model")!=str(ckpt):
    raise SystemExit("Existing result does not match run arguments: "+str(dest))
   print(f"[{index}/{len(planned)}] SKIP existing {name}",flush=True)
   continue
  cmd=[sys.executable,"scripts/evaluate_retrieval.py","--input",str(a.input),"--model",str(ckpt),
       "--run-name",name,"--output-dir",str(a.output_dir),"--batch-size",str(a.batch_size),
       "--num-frames","8","--device",a.device]
  print(f"[{index}/{len(planned)}] RUN {name}",flush=True)
  subprocess.run(cmd,check=True)
 print("Completed epoch diagnostic evaluations. No checkpoint was selected or changed.")
if __name__=="__main__":main()

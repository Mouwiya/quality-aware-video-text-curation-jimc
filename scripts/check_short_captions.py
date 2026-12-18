#!/usr/bin/env python3
"""Investigate under-three-token captions without exporting their text or editing splits."""
import argparse,csv,json,re
from pathlib import Path
def main():
 p=argparse.ArgumentParser()
 p.add_argument("--split-dir",type=Path,default=Path("data/splits"))
 p.add_argument("--output",type=Path,default=Path("results/revision_2026/freeze_audit/short_caption_cases.json"))
 a=p.parse_args();result={"note":"Frozen splits unchanged; identifiers and lengths only","cases":[],"summary":{}}
 for method in ("random","alignment","quality"):
  with (a.split_dir/f"{method}_10k.csv").open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
  cases=[]
  for r in rows:
   caption=r.get("name") or ""
   whitespace=len(caption.split());regex=len(re.findall(r"[a-z0-9]+",caption.lower()))
   if regex<3:
    cases.append({"videoid":r.get("videoid"),"whitespace_tokens":whitespace,
                  "regex_tokens":regex,"whitespace_at_least_three":whitespace>=3,
                  "empty_caption":not caption.strip()})
  result["cases"] += [{"method":method,**c} for c in cases]
  result["summary"][method]={"below_three_regex":len(cases),
      "below_three_both":sum(c["whitespace_tokens"]<3 for c in cases),
      "regex_only_discrepancy":sum(c["whitespace_at_least_three"] for c in cases)}
 a.output.parent.mkdir(parents=True,exist_ok=True)
 a.output.write_text(json.dumps(result,indent=2),encoding="utf-8")
 print(json.dumps(result["summary"],indent=2))
 print("Saved:",a.output)
if __name__=="__main__":main()

#!/usr/bin/env python3
"""Read-only, conservative near-duplicate screening (not proof of independence).
Uses frozen scoring_pool_24k.csv and internal_eval_1k.csv. Does not alter data.
Outputs identifiers and diagnostics only; does not copy source media.
"""
import argparse,csv,json,re,collections,math,statistics,time
from pathlib import Path
import cv2,numpy as np
from cache_video_frames import cache_path,source_stamp

def load(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def toks(x):return re.findall(r"[a-z0-9]+",(x or "").lower())
def key(r):return str(r["videoid"])
def stat(v):
    s=sorted(v);return {"n":len(s),"mean":round(statistics.mean(s),4),"median":float(statistics.median(s)),"min":min(s),"max":max(s)} if s else {"n":0}
def p_hash(path):
    im=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
    if im is None:raise ValueError("Cannot decode frame")
    small=cv2.resize(im,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32)
    dct=cv2.dct(small)[:8,:8].flatten()
    bits=dct>np.median(dct[1:])
    val=0
    for b in bits:val=(val<<1)|int(b)
    return val
def frame_path(r,idx):
    d=Path(r.get("frame_dir") or "")
    return d/f"frame_{idx:02d}.jpg"
def write(path,fields,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def main():
    a=argparse.ArgumentParser()
    a.add_argument("--pool",type=Path,default=Path("data/splits/scoring_pool_24k.csv"))
    a.add_argument("--eval",type=Path,default=Path("data/splits/internal_eval_1k.csv"))
    a.add_argument("--random",type=Path,default=Path("data/splits/random_10k.csv"))
    a.add_argument("--alignment",type=Path,default=Path("data/splits/alignment_10k.csv"))
    a.add_argument("--quality",type=Path,default=Path("data/splits/quality_10k.csv"))
    a.add_argument("--external",type=Path,default=Path("data/splits/msrvtt_test_1k.csv"))
    a.add_argument("--output-dir",type=Path,default=Path("results/revision_2026/duplicate_diversity"))
    a.add_argument("--no-visual",action="store_true")
    a.add_argument("--cache-root",type=Path,default=Path("data/frame_cache_8"))
    a.add_argument("--phash-threshold",type=int,default=7)
    a.add_argument("--caption-threshold",type=float,default=.8)
    a.add_argument("--refresh-hashes",action="store_true",help="Recompute saved pool visual hashes")
    args=a.parse_args()
    out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    pool=load(args.pool);internal=load(args.eval)
    groups={x:load(getattr(args,x)) for x in ("random","alignment","quality")}
    ext=load(args.external) if args.external.exists() else []
    pool_ids={key(r) for r in pool}
    assert len(pool)==len(pool_ids) and len(pool)==24000 and len(internal)==1000
    assert not pool_ids.intersection(key(r) for r in internal)
    for label,rs in groups.items():
        assert len(rs)==10000 and {key(r) for r in rs}<=pool_ids,label
    sets={label:{key(r) for r in rs} for label,rs in groups.items()}
    cap_stats={}
    for label,rs in groups.items():
        docs=[toks(r.get("name","")) for r in rs]
        types=set(t for ts in docs for t in ts)
        bigrams={(ts[i],ts[i+1]) for ts in docs for i in range(len(ts)-1)}
        cap_stats[label]={"word_count":stat([len(ts) for ts in docs]),"unique_unigrams":len(types),"unique_bigrams":len(bigrams),"type_token_ratio":round(len(types)/max(1,sum(map(len,docs))),5),"exact_caption_count":len(set(" ".join(ts) for ts in docs))}
    # Compare captions using inverted indexes, avoiding 24m x full string comparisons.
    pool_tokens=[set(toks(r.get("name",""))) for r in pool]
    inv=collections.defaultdict(list)
    for i,ts in enumerate(pool_tokens):
        for token in ts:inv[token].append(i)
    caption_hits=[]
    for label,rs in [("internal",internal),("external",ext)]:
        for r in rs:
            ts=set(toks(r.get("name","")))
            if not ts:continue
            counts=collections.Counter(i for token in ts for i in inv.get(token,()))
            for i,overlap in counts.items():
                den=len(ts)+len(pool_tokens[i])-overlap
                score=overlap/den if den else 0
                if score>=args.caption_threshold:
                    caption_hits.append({"eval_set":label,"eval_id":key(r),"train_pool_id":key(pool[i]),"jaccard":round(score,4),"membership":",".join(m for m in sets if key(pool[i]) in sets[m])})
    write(out/"caption_similarity_candidates.csv",["eval_set","eval_id","train_pool_id","jaccard","membership"],caption_hits)
    visual_hits=[];failures=[];visual_counts={}
    if not args.no_visual:
        started=time.monotonic()
        index_file=out/"pool_visual_hashes.json"
        prior={}
        if index_file.is_file() and not args.refresh_hashes:
            prior=json.loads(index_file.read_text(encoding="utf-8"))
            if prior.get("count")!=len(pool):prior={}
        pool_saved={}
        # Check a representative frame at position 02 for each clip. False negatives are possible.
        encoded={}
        for label,rs in [("pool",pool),("internal",internal),("external",ext)]:
            count=0
            for processed,r in enumerate(rs,1):
                try:
                    saved=prior.get("hashes",{}).get(key(r)) if label=="pool" else None
                    if saved is not None:
                        val=int(saved)
                    else:
                        cached_path=cache_path(args.cache_root,r)
                        if cached_path.is_file():
                            with np.load(cached_path,allow_pickle=False) as z:
                                stamp=source_stamp(r["local_video_path"])
                                if int(z["num_frames"])!=8 or int(z["source_size"])!=stamp["source_size"] or int(z["source_mtime_ns"])!=stamp["source_mtime_ns"]:
                                    raise ValueError("Cache metadata/source mismatch")
                                frame=z["frame_2"]
                            im=cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY)
                        else:
                            video=r.get("local_video_path","")
                            cap=cv2.VideoCapture(video)
                            if not cap.isOpened():raise FileNotFoundError("Unavailable video: "+video)
                            try:
                                frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                                if frame_count<1:raise ValueError("Invalid video frame count")
                                cap.set(cv2.CAP_PROP_POS_FRAMES,(frame_count-1)//2)
                                ok,bgr=cap.read()
                                if not ok or bgr is None:raise ValueError("Could not decode middle video frame")
                                im=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
                            finally:cap.release()
                        im=cv2.resize(im,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32)
                        dct=cv2.dct(im)[:8,:8].flatten()
                        bits=dct>np.median(dct[1:])
                        val=0
                        for b in bits:val=(val<<1)|int(b)
                    encoded[(label,key(r))]=val
                    if label=="pool":pool_saved[key(r)]=str(val)
                    count+=1
                except (OSError,ValueError) as e:
                    failures.append({"split":label,"videoid":key(r),"reason":str(e)[:180]})
                if processed%500==0 or processed==len(rs):
                    print(f"{label}: processed {processed:,}/{len(rs):,} | hashed {count:,} | failed {processed-count:,} | elapsed {time.monotonic()-started:.1f}s",flush=True)
            visual_counts[label]={"hashed":count,"total":len(rs),"failed":len(rs)-count}
            if label=="pool" and count==len(pool):
                index_file.write_text(json.dumps({"count":len(pool),"hashes":pool_saved}),encoding="utf-8")
                print("Saved pool hash index:",index_file,flush=True)
            print(label,"visual hashes",count,"/",len(rs),flush=True)
        # 8 disjoint 8-bit slices: every pair with <=7 bit Hamming distance
        # must have at least one identical byte. Verify candidates with full distance.
        buckets=collections.defaultdict(set)
        for (label,i),v in encoded.items():
            if label=="pool":
                for n in range(8):buckets[(n,(v>>(8*n))&255)].add(i)
        poolhash={i:v for (label,i),v in encoded.items() if label=="pool"}
        for label,rs in [("internal",internal),("external",ext)]:
            for r in rs:
                i=key(r);v=encoded.get((label,i))
                if v is None:continue
                candidates=set()
                for n in range(8):candidates.update(buckets[(n,(v>>(8*n))&255)])
                for j in candidates:
                    distance=(v^poolhash[j]).bit_count()
                    if distance<=args.phash_threshold:
                        visual_hits.append({"eval_set":label,"eval_id":i,"train_pool_id":j,"hamming":distance,"membership":",".join(m for m in sets if j in sets[m])})
    write(out/"visual_similarity_candidates.csv",["eval_set","eval_id","train_pool_id","hamming","membership"],visual_hits)
    write(out/"unreadable_frames.csv",["split","videoid","reason"],failures)
    summary={"method":"Read-only candidate screening. Manual inspection needed to confirm matches. One middle frame per video for perceptual hash; caption Jaccard token sets.","pool_size":len(pool),"internal_size":len(internal),"external_size":len(ext),"external_available":bool(ext),"caption_threshold":args.caption_threshold,"phash_hamming_threshold":args.phash_threshold,"caption_stats":cap_stats,"caption_candidates":{label:sum(x["eval_set"]==label for x in caption_hits) for label in ("internal","external")},"visual_candidates":{label:sum(x["eval_set"]==label for x in visual_hits) for label in ("internal","external")},"visual_coverage":visual_counts,"unreadable_frame_count":len(failures),"limitations":["Similarity candidates are not confirmed duplicate clips.","Using a single sampled frame can miss near-duplicates with different temporal offsets.","Jaccard token overlap misses many semantically equivalent paraphrases.","External videos require accessible local_video_path; missing media reduce screening coverage.","A clean result cannot prove absence of cross-dataset duplication."]}
    summary["elapsed_seconds"]=round(time.monotonic()-started,2) if not args.no_visual else None
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps({k:summary[k] for k in ("caption_candidates","visual_candidates","visual_coverage","unreadable_frame_count")},indent=2))
    print("Output:",out/"summary.json")
if __name__=="__main__":main()

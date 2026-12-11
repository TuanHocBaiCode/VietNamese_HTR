"""Inspect or convert VNOnDB InkData_line. Preserve official split.
Usage: python -X utf8 -m scripts.prepare_line --raw data/raw --out data/processed/line --inspect-only
Then: python -X utf8 -m scripts.prepare_line --raw data/raw --out data/processed/line
"""
import argparse, csv, hashlib, json, statistics, unicodedata
from pathlib import Path
from collections import Counter
from PIL import Image
from src.inkml import extract_groups, rasterize

SPLITS=('train','validation','test')

def split_names(path):
    if not path.is_file(): raise FileNotFoundError(path)
    names=[line.strip().replace('\\','/').split('/')[-1].lower() for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip() and not line.lstrip().startswith('#')]
    if len(names)!=len(set(names)): raise ValueError(f'Duplicate split entries in {path}')
    return set(names)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw',type=Path,default=Path('data/raw'))
    ap.add_argument('--out',type=Path,default=Path('data/processed/line'))
    ap.add_argument('--inspect-only',action='store_true')
    ap.add_argument('--max-files',type=int,default=0,help='Debug only; do not train from partial conversion')
    ap.add_argument('--examples',type=int,default=12)
    args=ap.parse_args()
    source=args.raw/'InkData_line'
    files=sorted(source.rglob('*.inkml'))
    if not files: raise FileNotFoundError(f'No InkML in {source}')
    splits={s:split_names(args.raw/f'{s}_set.txt') for s in SPLITS}
    overlap={f'{a}-{b}':len(splits[a]&splits[b]) for i,a in enumerate(SPLITS) for b in SPLITS[i+1:]}
    if any(overlap.values()): raise ValueError(f'Overlapping file splits: {overlap}')
    selected=files[:args.max_files] if args.max_files else files
    records={s:[] for s in SPLITS}
    unmatched=[];errors=[];ambiguous=[];empty=[];samples_preview=[]
    counts=Counter();source_counts=Counter()
    for path in selected:
        matches=[s for s in SPLITS if path.name.lower() in splits[s]]
        if len(matches)!=1:
            (unmatched if not matches else ambiguous).append(str(path));continue
        split=matches[0]
        try: groups=extract_groups(path)
        except Exception as ex: errors.append([str(path),str(ex)]);continue
        if not groups: empty.append(str(path));continue
        source_counts[split]+=1
        for i,(text,traces) in enumerate(groups):
            text=unicodedata.normalize('NFC',text.strip())
            if not text: continue
            counts[split]+=1
            if len(samples_preview)<args.examples:
                samples_preview.append({'split':split,'file':path.name,'index':i,'text':text,'chars':len(text),'spaces':text.count(' ')})
            if args.inspect_only: continue
            try:
                img=rasterize(traces,height=64)
                digest=hashlib.sha1((path.relative_to(args.raw).as_posix()+'#'+str(i)).encode('utf-8')).hexdigest()[:16]
                rel=Path('images')/split/(digest+'.png')
                dest=args.out/rel;dest.parent.mkdir(parents=True,exist_ok=True)
                img.save(dest)
                records[split].append({'image':rel.as_posix(),'text':text,'source_inkml':path.relative_to(args.raw).as_posix(),'group_index':str(i),'width':img.width,'height':img.height})
            except Exception as ex: errors.append([str(path)+'#'+str(i),str(ex)])
    report={'level':'line','inspect_only':args.inspect_only,'partial_run':bool(args.max_files),'files_available':len(files),'files_seen':len(selected),'source_files_per_split':dict(source_counts),'samples':dict(counts),'split_overlap':overlap,'examples':samples_preview,'unmatched_count':len(unmatched),'ambiguous_count':len(ambiguous),'empty_count':len(empty),'errors_count':len(errors),'unmatched_examples':unmatched[:10],'ambiguous_examples':ambiguous[:10],'empty_examples':empty[:10],'error_examples':errors[:10]}
    if not args.inspect_only:
        args.out.mkdir(parents=True,exist_ok=True)
        for split in SPLITS:
            with (args.out/f'{split}.tsv').open('w',encoding='utf-8',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['image','text','source_inkml','group_index','width','height'],delimiter='\t');w.writeheader();w.writerows(records[split])
        (args.out/'prepare_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if any((unmatched,ambiguous,empty,errors)) or not all(counts[s]>0 for s in SPLITS):
        raise SystemExit('Data issues detected; review report. Do not train yet.')
    if args.max_files:
        print('PARTIAL RUN ONLY: do not use for training.')
    elif args.inspect_only:
        print('INSPECTION OK. Check example texts are truly line-level before converting.')
    else:
        print('CONVERSION COMPLETE. Next validate TSV and images against report.')

if __name__=='__main__': main()

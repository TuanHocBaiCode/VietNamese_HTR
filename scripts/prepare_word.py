"""Convert VNOnDB InkData_word InkML -> PNG + split TSV.
Safety-first: no split guessing or silent data leakage. Inspect split report.
"""
import argparse,csv,collections,json,re,hashlib
from pathlib import Path
from src.inkml import extract_groups,rasterize
from src.data import Vocab

def norm(s):return re.sub(r'[^a-z0-9]','',s.lower())

def split_entries(path):
 return [x.strip() for x in path.read_text(encoding='utf-8-sig').splitlines() if x.strip() and not x.lstrip().startswith('#')]

def resolve_split(inkml,entries):
 p=inkml.as_posix().lower();stem=inkml.stem.lower()
 # Match full basename or reference path at segment boundaries; never substring numeric IDs.
 matches=[]
 for part in entries:
  field=part.replace('\\','/').lower().split()[0].strip('"\'')
  cand=field[:-6] if field.endswith('.inkml') else field
  if stem==Path(cand).name or p.endswith('/'+cand+'.inkml') or p.endswith('/'+cand):matches.append(part)
 return bool(matches)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--raw',default='data/raw');ap.add_argument('--out',default='data/processed/word');ap.add_argument('--max-files',type=int,default=0);args=ap.parse_args()
 raw=Path(args.raw);out=Path(args.out);files=sorted((raw/'InkData_word').rglob('*.inkml'))
 if not files:raise SystemExit('No .inkml under '+str(raw/'InkData_word'))
 splitmap={k:split_entries(raw/f'{k}_set.txt') for k in ('train','validation','test')}
 if any(not v for v in splitmap.values()):raise SystemExit('Missing or empty split file(s); check data/raw')
 records={k:[] for k in splitmap};unmatched=[];ambiguous=[];errors=[]
 for f in files[:args.max_files or None]:
  found=[key for key,entries in splitmap.items() if resolve_split(f,entries)]
  if len(found)==0:unmatched.append(str(f));continue
  if len(found)>1:ambiguous.append((str(f),found));continue
  split=found[0]
  try:groups=extract_groups(f)
  except Exception as e:errors.append((str(f),str(e)));continue
  for i,(text,traces) in enumerate(groups):
   if not text.strip():continue
   try:
    img=rasterize(traces)
    uid=hashlib.sha1((str(f.relative_to(raw))+'#'+str(i)).encode()).hexdigest()[:16]
    relative=Path('images')/split/(uid+'.png')
    (out/relative).parent.mkdir(parents=True,exist_ok=True)
    img.save(out/relative)
    records[split].append({'image':relative.as_posix(),'text':text,'source_inkml':f.relative_to(raw).as_posix(),'group_index':str(i)})
   except Exception as e:errors.append((f'{f}#{i}',str(e)))
 out.mkdir(parents=True,exist_ok=True)
 for split,rows in records.items():
  with (out/f'{split}.tsv').open('w',encoding='utf-8',newline='') as h:
   writer=csv.DictWriter(h,fieldnames=['image','text','source_inkml','group_index'],delimiter='\t');writer.writeheader();writer.writerows(rows)
 report={'files_seen':len(files[:args.max_files or None]),'samples':{k:len(v) for k,v in records.items()},'unmatched':unmatched[:100], 'unmatched_count':len(unmatched),'ambiguous':ambiguous[:100],'ambiguous_count':len(ambiguous),'errors':errors[:100],'errors_count':len(errors)}
 (out/'prepare_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({k:v for k,v in report.items() if k not in ('unmatched','ambiguous','errors')},ensure_ascii=False,indent=2))
 if unmatched or ambiguous or errors:
  raise SystemExit('Conversion incomplete: check prepare_report.json and split format; do NOT train yet.')
 if not all(records.values()):raise SystemExit('Empty split(s): check prepare_report.json')
 vocab=Vocab.build(records['train']);unseen=sorted(set(''.join(r['text'] for s in ('validation','test') for r in records[s])).difference(vocab.index))
 if unseen:raise SystemExit('Unknown chars in val/test: '+repr(unseen)+'; fix vocabulary policy before training')
 vocab.save(out/'vocab.json');print('Vocabulary:',len(vocab),'SUCCESS')
if __name__=='__main__':main()

import argparse,collections,json
from pathlib import Path
from src.inkml import extract_groups

def main():
 p=argparse.ArgumentParser();p.add_argument('--raw',default='data/raw');p.add_argument('--examples',type=int,default=5);args=p.parse_args()
 root=Path(args.raw)
 print('VNOnDB root:',root.resolve())
 for task in ('word','line','paragraph'):
  d=root/('InkData_'+task);files=list(d.rglob('*.inkml')) if d.exists() else []
  print(f'{task}: {len(files)} InkML')
  for path in files[:args.examples]:
   try:
    groups=extract_groups(path)
    print(' ',path.relative_to(root),'groups=',len(groups),'labels=',[g[0] for g in groups[:3]])
   except Exception as e:print('  ERROR',path,repr(e))
 for name in ('train_set.txt','validation_set.txt','test_set.txt'):
  p=root/name
  if p.is_file():
   rows=[x.strip() for x in p.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
   print(f'{name}: {len(rows)} entries; first five: {rows[:5]}')
  else:print('MISSING',name)
if __name__=='__main__':main()

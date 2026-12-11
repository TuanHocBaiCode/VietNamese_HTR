import csv, json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset,DataLoader
SPECIAL=['<pad>','<sos>','<eos>','<unk>']

class Vocab:
    def __init__(self,chars):
        self.chars=chars;self.index={c:i for i,c in enumerate(chars)}
        self.pad_id=0;self.sos_id=1;self.eos_id=2;self.unk_id=3
    @classmethod
    def build(cls,records):
        chars=sorted(set(''.join(r['text'] for r in records)))
        return cls(SPECIAL+chars)
    @classmethod
    def load(cls,path):
        return cls(json.loads(Path(path).read_text(encoding='utf-8')))
    def save(self,path):Path(path).write_text(json.dumps(self.chars,ensure_ascii=False,indent=2),encoding='utf-8')
    def encode(self,text):
        missing=set(text).difference(self.index)
        if missing:raise ValueError('Out-of-vocab characters: '+repr(missing))
        return [1]+[self.index[c] for c in text]+[2]
    def decode(self,ids):
        out=[]
        for i in ids:
            i=int(i)
            if i==2:break
            if i>=4 and i<len(self.chars):out.append(self.chars[i])
        return ''.join(out)
    def __len__(self):return len(self.chars)

def read_annotations(path):
    with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f,delimiter='\t'))

class WordDataset(Dataset):
    def __init__(self,tsv,vocab,width=256,height=64):
        self.tsv=Path(tsv);self.root=self.tsv.parent
        self.rows=read_annotations(tsv);self.vocab=vocab;self.width=width;self.height=height
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        row=self.rows[i];p=self.root/row['image']
        with Image.open(p) as im:
            im=im.convert('L');scale=min(self.width/im.width,self.height/im.height)
            size=(max(1,round(im.width*scale)),max(1,round(im.height*scale)))
            im=im.resize(size,Image.Resampling.LANCZOS)
            canvas=Image.new('L',(self.width,self.height),255)
            canvas.paste(im,(0,(self.height-size[1])//2))
        image=torch.from_numpy(np.asarray(canvas,dtype=np.float32).copy()/255).unsqueeze(0)
        return image,torch.tensor(self.vocab.encode(row['text']),dtype=torch.long),row['text']

def collate(batch):
    images=torch.stack([x[0] for x in batch]);texts=[x[2] for x in batch]
    l=max(len(x[1]) for x in batch);tok=torch.zeros(len(batch),l,dtype=torch.long)
    for i,(_,t,_) in enumerate(batch):tok[i,:len(t)]=t
    return {'images':images,'tokens':tok,'raw_texts':texts}

def make_loader(tsv,vocab,batch_size=1,shuffle=False,width=256,height=64):
    return DataLoader(WordDataset(tsv,vocab,width,height),batch_size=batch_size,shuffle=shuffle,collate_fn=collate,num_workers=0)

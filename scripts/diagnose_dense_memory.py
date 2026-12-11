"""Paired, inference-only memory ablation plus one backward, no optimizer step.

Default train-8 is a technical smoke test, never a generalization claim.
Validation mode is exploratory because that split already selected checkpoints.
"""
import argparse
import csv
import hashlib
import json
import platform
import random
import time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from models.hybrid_model_v2_visual_refinement import DenseNetTransformerCTCVisualRefinement
from models.hybrid_model_v2 import ctc_auxiliary_loss
from models.ctc_attention_beam_v2 import greedy_decode, text_from_ids
from src.research_metrics import sample_metrics,corpus_metrics


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_image(path,device):
    with Image.open(path) as im:
        im=im.convert('L');scale=min(64/im.height,1024/im.width)
        nw=max(1,min(1024,round(im.width*scale)))
        nh=max(1,min(64,round(im.height*scale)))
        im=im.resize((nw,nh),Image.Resampling.BICUBIC)
        canvas=Image.new('L',(1024,64),255);canvas.paste(im,(0,(64-nh)//2))
        arr=np.asarray(canvas,dtype=np.float32).copy()/255
    return torch.from_numpy(arr)[None,None].to(device)


def main():
    from models.hybrid_model_v2_dense_memory import DenseNetTransformerCTCDenseMemory
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--split',choices=['train','validation'],default='train')
    ap.add_argument('--limit',type=int,default=8,help='0=all; default is smoke only')
    args=ap.parse_args()
    if args.limit<0:raise ValueError('limit must be nonnegative')
    args.out.mkdir(parents=True,exist_ok=False)
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type=='cuda':
        torch.cuda.manual_seed_all(42)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    root=Path.cwd();line=root/'data/processed/line'
    cp_path=root/'runs/line_v2_visual_refinement_full_ab_v1/branch_B/best_cer.pt'
    original_sha=sha(cp_path)
    vocab=json.loads((line/'vocab.json').read_text(encoding='utf-8-sig'))
    itos=vocab['itos'];stoi=vocab['stoi'];pad,sos,eos,unk=[stoi[f'<{t}>'] for t in ('PAD','SOS','EOS','UNK')]
    # Only the user's existing, locally trained checkpoint is deserialized.
    cp=torch.load(cp_path,map_location='cpu',weights_only=False)
    if list(cp['vocab'])!=itos:raise ValueError('Checkpoint vocabulary mismatch')
    baseline=DenseNetTransformerCTCVisualRefinement(vocab_size=len(itos),pad_id=pad).eval()
    baseline.load_state_dict(cp['model'],strict=True)
    model=DenseNetTransformerCTCDenseMemory(vocab_size=len(itos),pad_id=pad).eval()
    model.load_state_dict(cp['model'],strict=True)
    with torch.no_grad():
        f=torch.randn(1,256,4,256)
        identity=torch.equal(baseline.features_to_memory(f),model.features_to_memory(f))
    if not identity:raise AssertionError('Width64 not identical')
    del baseline,cp,f
    model.to(device)
    def get_rows(split):
        with (line/f'{split}.tsv').open(encoding='utf-8-sig',newline='') as f:
            return list(csv.DictReader(f,delimiter='\t'))
    val=get_rows('validation')
    with (root/'runs/line_v2_visual_refinement_full_ab_v1/branch_B/best_predictions.csv').open(encoding='utf-8-sig',newline='') as f:
        saved={int(r['index']):r for r in csv.DictReader(f)}
    reproduction=[]
    for i in (0,1,63):
        with torch.inference_mode():
            mem=model.encode_image(load_image(line/val[i]['image'],device))
            h=greedy_decode(model,mem,sos=sos,eos=eos,pad=pad,unk=unk,max_steps=180)
            pred=text_from_ids(h.ids,itos,sos=sos,eos=eos,pad=pad,unk=unk)
        expected=saved[i]
        match=pred==expected['prediction'] and h.eos_found==(expected['EOS_found'].lower()=='true')
        if not match:raise AssertionError(f'Original greedy reproduction failed at {i}')
        reproduction.append(dict(index=i,matches=True))
        print('Original greedy reproduced:',i,flush=True)
    rows=get_rows(args.split);rows=rows[:args.limit] if args.limit else rows
    measurements=[];summaries={}
    for width in (64,128):
        model.dense_memory_width=width;model.eval();collected=[];nll=0.;total=0;correct=0
        if device.type=='cuda':torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        for i,r in enumerate(rows):
            image=load_image(line/r['image'],device)
            tokens=torch.tensor([[sos]+[stoi[c] for c in r['text']]+[eos]],device=device)
            with torch.inference_mode():
                f=model.encode_features(image);memory=model.features_to_memory(f)
                ctc=model.ctc_from_features(f);logits=model.decoder(tokens[:,:-1],memory)
                nll+=float(F.cross_entropy(logits.flatten(0,1),tokens[:,1:].flatten(),reduction='sum'))
                total+=tokens[:,1:].numel();correct+=int((logits.argmax(-1)[:,:-1]==tokens[:,1:-1]).sum())
                h=greedy_decode(model,memory,sos=sos,eos=eos,pad=pad,unk=unk,max_steps=180)
                pred=text_from_ids(h.ids,itos,sos=sos,eos=eos,pad=pad,unk=unk)
                z=ctc.float().clone();z[...,[pad,sos,eos,unk]]=-1e4
                blank_rate=float(z.argmax(-1).eq(len(itos)).float().mean())
            m=dict(index=i,width=width,reference=r['text'],prediction=pred,
                eos_found=h.eos_found,hit_limit=not h.eos_found,blank_frame_rate=blank_rate,
                **sample_metrics(r['text'],pred))
            measurements.append(m);collected.append(m)
            print(f'width={width} {args.split} index={i} errors={m["char_errors"]}',flush=True)
        summaries[str(width)]=dict(**corpus_metrics(collected),CE_per_token=nll/total,
            TF_char_accuracy_pct=100*correct/sum(len(r['text']) for r in rows),
            EOS_pct=100*sum(m['eos_found'] for m in collected)/len(collected),
            hit_limit_pct=100*sum(m['hit_limit'] for m in collected)/len(collected),
            elapsed_seconds=time.perf_counter()-start,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else None)
    # Real-image backward on the experimental width. No update and no BN-buffer writes to disk.
    model.train();model.zero_grad(set_to_none=True)
    r=get_rows('train')[0];image=load_image(line/r['image'],device)
    tokens=torch.tensor([[sos]+[stoi[c] for c in r['text']]+[eos]],device=device)
    att,ctc=model(image,tokens[:,:-1],return_ctc=True)
    ce=F.cross_entropy(att.flatten(0,1),tokens[:,1:].flatten())
    ctc_loss=ctc_auxiliary_loss(ctc,tokens,blank_id=len(itos),pad_id=pad,sos_id=sos,eos_id=eos,unk_id=unk)
    (ce+.1*ctc_loss).backward()
    grads={}
    for name,p in model.named_parameters():
        if p.grad is not None:
            if not torch.isfinite(p.grad).all():raise AssertionError(f'Nonfinite grad {name}')
            component=name.split('.')[0];grads[component]=grads.get(component,0.)+float(p.grad.square().sum())
    grads={k:v**.5 for k,v in grads.items()}
    if any(grads.get(k,0.)<=0 for k in ('backbone','decoder','ctc_head','visual_refinement')):
        raise AssertionError('Expected nonzero gradients in all components')
    with (args.out/'paired_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(measurements[0]));writer.writeheader();writer.writerows(measurements)
    result=dict(seed=42,python=platform.python_version(),torch=torch.__version__,device=str(device),
        gpu=torch.cuda.get_device_name() if device.type=='cuda' else None,
        split=args.split,indices=list(range(len(rows))),max_steps=180,identity_width64=identity,
        strict_checkpoint_load=True,reproduction=reproduction,checkpoint_sha256=original_sha,
        checkpoint_unchanged=sha(cp_path)==original_sha,
        input_hashes={str(p.relative_to(root)):sha(p) for p in [line/f'{args.split}.tsv',line/'vocab.json',Path(__file__),root/'models/hybrid_model_v2_dense_memory.py']},
        summaries=summaries,backward=dict(CE=float(ce.detach()),CTC=float(ctc_loss.detach()),gradient_norms=grads),
        decision='technical smoke only; no architecture promotion; controlled adaptation and full validation still required')
    (args.out/'diagnostic.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()

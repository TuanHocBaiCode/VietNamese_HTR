"""Frame-synchronous CTC proposals and uniform hybrid candidate scoring.

Kept outside models/ so frozen historical model-source manifests stay intact.
No reference text/length is accepted by candidate generation or selection.
"""
import math
import numpy as np
import torch
from models.ctc_attention_beam_v2 import masked_log_probs,length_penalty


def ctc_prefix_beam(log_probs,*,blank,beam_width=16,nbest=8,token_topk=32,forbidden=(0,1,2,3)):
    """Return (symbols, approximate completed log-mass), best first.

    pb/pnb keep blank/nonblank ending mass separately. Frame token pruning and
    prefix beam pruning are approximate; final candidates must be rescored by
    exact CTC DP. No length/reference heuristic is used during this generation.
    """
    lp=np.asarray(log_probs,dtype=np.float64)
    if lp.ndim!=2 or min(lp.shape)<1 or np.isnan(lp).any() or np.isposinf(lp).any():raise ValueError('Invalid [T,C]')
    if not np.allclose(np.logaddexp.reduce(lp,axis=1),0,atol=1e-5):raise ValueError('Unnormalized log probabilities')
    if not 0<=blank<lp.shape[1] or not 1<=nbest<=beam_width or token_topk<1:raise ValueError('Invalid beam budget')
    banned=set(forbidden)|{blank}
    if any(not 0<=i<lp.shape[1] for i in banned):raise ValueError('Forbidden ID out of range')
    labels=[i for i in range(lp.shape[1]) if i not in banned]
    if not labels:raise ValueError('No output labels')
    beam={(): (0.,-math.inf)}
    def add(table,key,slot,value):
        state=table.setdefault(key,[-math.inf,-math.inf])
        state[slot]=float(np.logaddexp(state[slot],value))
    for frame in lp:
        chosen=sorted(labels,key=lambda i:(-frame[i],i))[:token_topk]
        next_beam={}
        for prefix,(pb,pnb) in beam.items():
            total=float(np.logaddexp(pb,pnb))
            add(next_beam,prefix,0,total+frame[blank])
            tokens=set(chosen)
            if prefix:tokens.add(prefix[-1])  # retain repeated-label stay mass
            for token in sorted(tokens):
                if prefix and token==prefix[-1]:
                    add(next_beam,prefix,1,pnb+frame[token])
                    add(next_beam,prefix+(token,),1,pb+frame[token])
                else:add(next_beam,prefix+(token,),1,total+frame[token])
        ranked=[p for p in sorted(next_beam,key=lambda p:(-float(np.logaddexp(*next_beam[p])),p))
                if np.isfinite(np.logaddexp(*next_beam[p]))][:beam_width]
        if not ranked:raise ValueError('No finite CTC path after masking')
        beam={p:tuple(next_beam[p]) for p in ranked}
    return [(p,float(np.logaddexp(*beam[p]))) for p in sorted(beam,key=lambda p:(-float(np.logaddexp(*beam[p])),p))[:nbest]]


def ctc_greedy_symbols(log_probs,blank):
    result=[];previous=None
    for token in np.asarray(log_probs).argmax(-1).tolist():
        if token!=previous and token!=blank:result.append(token)
        previous=token
    return tuple(result)


@torch.inference_mode()
def attention_scores(model,memory,paths,*,batch_size=4):
    """Teacher-score generated paths (including EOS when present), no labels.

    Padding is ignored with torch.where, never (-inf * 0). This makes complete
    CTC paths and attention paths comparable under the same decoder probability.
    """
    if model.training or memory.ndim!=3 or memory.shape[0]!=1 or batch_size<1:raise ValueError('Expected eval model and one image')
    if any(len(p)<2 or p[0]!=1 or any(i in (0,1,3) for i in p[1:]) or 2 in p[1:-1] for p in paths):raise ValueError('Invalid candidate path')
    scores=[]
    for start in range(0,len(paths),batch_size):
        group=paths[start:start+batch_size];width=max(len(p)-1 for p in group)
        prefix=torch.zeros(len(group),width,dtype=torch.long,device=memory.device)
        target=prefix.clone();valid=torch.zeros_like(prefix,dtype=torch.bool)
        for j,p in enumerate(group):
            n=len(p)-1;prefix[j,:n]=torch.tensor(p[:-1],device=memory.device)
            target[j,:n]=torch.tensor(p[1:],device=memory.device);valid[j,:n]=True
        logits=model.decoder(prefix,memory.expand(len(group),-1,-1))
        lp=masked_log_probs(logits,pad=0,sos=1,unk=3,eos=2)
        chosen=lp.gather(-1,target.unsqueeze(-1)).squeeze(-1)
        if not torch.isfinite(chosen[valid]).all():raise ValueError('Invalid attention score')
        scores.extend(torch.where(valid,chosen,0.).sum(-1).cpu().tolist())
    return scores


def score_candidate(candidate,ctc_weight=.07,length_alpha=.8):
    if not 0<=ctc_weight<=1 or length_alpha<0:raise ValueError('Invalid selector')
    ctc=candidate['ctc_logp']
    if ctc_weight and ctc is None:return -math.inf
    value=(1-ctc_weight)*candidate['attn_logp']+ctc_weight*(ctc or 0.)
    value/=length_penalty(candidate['characters'],length_alpha)
    if not candidate['eos_found']:value-=5.
    return value


def select_candidate(candidates,indices,ctc_weight=.07,length_alpha=.8):
    if not indices:raise ValueError('Empty candidate pool')
    selected=max(indices,key=lambda i:(score_candidate(candidates[i],ctc_weight,length_alpha),-i))
    if not math.isfinite(score_candidate(candidates[selected],ctc_weight,length_alpha)):raise ValueError('No finite candidate')
    return selected

"""Inference-only, length-aware CTC/Attention candidate search for VNOnDB line HTR.

Does not touch pretrained DenseNet-Transformer weights. Compared with the
Notebook 30 decoder:
  * completed paths are NOT discarded by unnormalised raw log-probability;
  * completed paths are retained across lengths until final length-aware ranking;
  * final N-best includes a spread of sequence lengths;
  * the exact checkpoint's Greedy result can be injected as a rescoring candidate;
  * CTC uses exact sequence log probability, never reference text for selection.

This is an attention beam with two-pass CTC rescoring, NOT CTC prefix search.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import math
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Hypothesis:
    ids: tuple[int, ...]                 # SOS followed by characters; EOS if found
    attn_logp: float                     # raw sum of conditional log-probabilities
    eos_found: bool
    origin: str = 'beam'

    def symbols(self, sos: int, eos: int) -> tuple[int, ...]:
        result = []
        for tok in self.ids:
            if tok == eos:
                break
            if tok != sos:
                result.append(int(tok))
        return tuple(result)


def masked_log_probs(logits: torch.Tensor, *, pad: int, sos: int,
                     unk: int, eos: int, can_end: bool = True) -> torch.Tensor:
    z = logits.float().clone()
    z[..., [pad, sos, unk]] = -torch.inf
    out = F.log_softmax(z, dim=-1)
    # Ban early EOS *after* normalization to preserve original model
    # log-probability of all other tokens. Otherwise beam/Greedy/teacher-
    # forced scores would no longer be comparable.
    if not can_end:
        out[..., eos] = -torch.inf
    if not torch.isfinite(out).any(dim=-1).all():
        raise RuntimeError('No finite token score after masking special IDs')
    return out


def length_penalty(n_tokens: int, alpha: float) -> float:
    if alpha < 0:
        raise ValueError('length alpha must be >= 0')
    return ((5.0 + max(1, int(n_tokens))) / 6.0) ** alpha


def rank_hypothesis(h: Hypothesis, *, sos: int, eos: int,
                    length_alpha: float, eos_score_penalty: float = 0.0,
                    truncated_penalty: float = 5.0) -> float:
    """Heuristic search score, distinct from raw attention log probability."""
    n = len(h.symbols(sos, eos))
    score = h.attn_logp / length_penalty(n, length_alpha)
    if h.eos_found:
        score -= eos_score_penalty
    else:
        score -= truncated_penalty
    return score


def _select_diverse_finished(finished: Sequence[Hypothesis], *, sos: int, eos: int,
                             nbest: int, alpha: float, eos_penalty: float,
                             trunc_penalty: float,
                             bucket_edges: Sequence[int] = (20, 40, 60, 80, 120)
                             ) -> list[Hypothesis]:
    """Reserve one strong hypothesis per nonempty length bucket; fill globally.

    The buckets do not use reference length. Deduplication uses token sequence,
    and neither the reference text nor its length is used to select candidates.
    """
    def order(h):
        return (rank_hypothesis(h, sos=sos, eos=eos,
                                length_alpha=alpha,eos_score_penalty=eos_penalty,
                                truncated_penalty=trunc_penalty),h.attn_logp)
    cleaned = {}
    for h in finished:
        key=h.symbols(sos,eos)
        if key not in cleaned or order(h)>order(cleaned[key]):
            cleaned[key]=h
    ranked = sorted(cleaned.values(),key=order,reverse=True)
    bins={}
    for h in ranked:
        n=len(h.symbols(sos,eos))
        bucket=sum(n>edge for edge in bucket_edges)
        bins.setdefault(bucket,[]).append(h)
    # Reserve bucket winners, then global top. If there are more buckets than
    # nbest, prefer the highest-ranking bucket winners.
    leaders=sorted([v[0] for v in bins.values()],key=order,reverse=True)
    selected=[];seen=set()
    for h in leaders[:nbest]+ranked:
        key=h.symbols(sos,eos)
        if key not in seen:
            selected.append(h);seen.add(key)
            if len(selected)>=nbest:break
    return selected


@torch.inference_mode()
def attention_beam_length_aware(
    model, memory: torch.Tensor, *, sos:int, eos:int, pad:int, unk:int,
    beam_width:int=5, nbest:int=8, max_steps:int=180,
    search_length_alpha:float=0.8, eos_score_penalty:float=0.0,
    min_eos_tokens:int=1, truncated_penalty:float=5.0,
) -> list[Hypothesis]:
    """Beam search that never prunes finished candidates by *raw* score.

    All alive paths at a given step have the same length; top-K alive selection
    is therefore identical under raw/length-normalized ranking. Completed paths
    have *different lengths* and are ranked only after search with length norm.

    No unsafe early-stop based on raw-score bounds: for alpha>0, a longer path
    can improve normalized score, so search continues up to max_steps.
    This is slower than a raw-logprob beam, deliberately preventing early EOS
    from discarding better length-normalized completed hypotheses.
    """
    if memory.ndim!=3 or memory.shape[0]!=1:
        raise ValueError('Expected memory [1,S,C]')
    if min(beam_width,nbest,max_steps)<1 or min_eos_tokens<0:
        raise ValueError('Invalid search configuration')
    alive=[Hypothesis((int(sos),),0.0,False)]
    finished=[]
    for step in range(max_steps):
        if not alive:break
        tokens=torch.tensor([h.ids for h in alive],dtype=torch.long,device=memory.device)
        logits=model.decoder(tokens,memory.expand(len(alive),-1,-1))[:,-1,:]
        lp=masked_log_probs(logits,pad=pad,sos=sos,unk=unk,eos=eos,
                            can_end=(step>=min_eos_tokens))
        prior=torch.tensor([h.attn_logp for h in alive],device=memory.device,
                           dtype=lp.dtype).unsqueeze(1)
        candidates=(lp+prior)
        if step>=min_eos_tokens:
            for j,h in enumerate(alive):
                score=float(candidates[j,eos].item())
                if math.isfinite(score):
                    finished.append(Hypothesis(h.ids+(int(eos),),score,True,'beam'))
        candidates[:,eos]=-torch.inf
        flat=candidates.flatten()
        vals,idxs=torch.topk(flat,min(beam_width,flat.numel()))
        new=[]
        vocab_n=candidates.shape[-1]
        for val,idx in zip(vals.tolist(),idxs.tolist()):
            if not math.isfinite(val):continue
            prev,token=divmod(int(idx),vocab_n)
            new.append(Hypothesis(alive[prev].ids+(int(token),),float(val),False,'beam'))
        alive=new
    # Permit unfinished candidates at the limit but penalize them at selection.
    finished.extend(alive)
    return _select_diverse_finished(finished,sos=sos,eos=eos,nbest=nbest,
                                    alpha=search_length_alpha,
                                    eos_penalty=eos_score_penalty,
                                    trunc_penalty=truncated_penalty)


@torch.inference_mode()
def greedy_decode(model,memory:torch.Tensor,*,sos:int,eos:int,pad:int,
                  unk:int,max_steps:int=180)->Hypothesis:
    """Reproduce Notebook 30's masked Greedy semantics."""
    seq=[int(sos)]; total=0.0;ended=False
    for _ in range(max_steps):
        tokens=torch.tensor([seq],device=memory.device,dtype=torch.long)
        logits=model.decoder(tokens,memory)[:,-1,:]
        lp=masked_log_probs(logits,pad=pad,sos=sos,unk=unk,eos=eos)
        idx=int(lp[0].argmax().item())
        value=float(lp[0,idx].item())
        if not math.isfinite(value):raise RuntimeError('Nonfinite greedy score')
        total+=value;seq.append(idx)
        if idx==eos:
            ended=True;break
    return Hypothesis(tuple(seq),total,ended,'greedy')


@torch.inference_mode()
def attention_score_known_sequence(model,memory:torch.Tensor,ids:Sequence[int],
                   *,sos:int,eos:int,pad:int,unk:int)->float:
    """Score a saved Greedy path exactly by teacher-forced next-token logits.

    `ids` starts with SOS and contains all generated tokens, including EOS when
    detected; no reference tokens are used to score. One decoder pass instead
    of one forward pass per character.
    """
    if not ids or ids[0]!=sos or len(ids)<2:
        raise ValueError('Sequence must contain SOS and >=1 predicted token')
    prefix=torch.tensor([list(ids[:-1])],device=memory.device,dtype=torch.long)
    target=torch.tensor(list(ids[1:]),device=memory.device,dtype=torch.long)
    logits=model.decoder(prefix,memory)[0,:,:]
    lp=masked_log_probs(logits,pad=pad,sos=sos,unk=unk,eos=eos)
    vals=lp.gather(1,target[:,None]).flatten()
    if not bool(torch.isfinite(vals).all()):
        raise RuntimeError('Known sequence has a forbidden/invalid token')
    return float(vals.sum().item())


def add_greedy_candidate(beam_hypotheses:Sequence[Hypothesis],
                         greedy_hypothesis:Hypothesis,*,sos:int,eos:int)->list[Hypothesis]:
    """Greedy is ALWAYS part of the candidate set, without replacing beam N-best."""
    result=list(beam_hypotheses)
    greedy_key=greedy_hypothesis.symbols(sos,eos)
    for i,h in enumerate(result):
        if h.symbols(sos,eos)==greedy_key:
            # Replace with exact Greedy path/score, even if Beam reached same
            # text through a different EOS/truncation decision.
            result[i]=greedy_hypothesis
            return result
    result.append(greedy_hypothesis)
    return result


def text_from_ids(ids:Sequence[int],itos:Sequence[str],*,
                  sos:int,eos:int,pad:int,unk:int)->str:
    out=[]
    for i in ids:
        i=int(i)
        if i==eos:break
        if i not in (sos,pad,unk):out.append(itos[i])
    return ''.join(out)


@torch.inference_mode()
def ctc_log_probabilities(ctc_logits:torch.Tensor,candidates:Sequence[Sequence[int]],*,
              blank:int,sos:int,eos:int,pad:int,unk:int,
              input_steps:int|None=None)->list[float]:
    """CTC sequence probability with PyTorch DP, not framewise Greedy.

    We keep T=256 by default as in the model's training regime. No reference
    is used to score/select a candidate.
    """
    if ctc_logits.ndim!=3 or ctc_logits.shape[0]!=1:
        raise ValueError('Expected CTC logits [1,T,C]')
    T=int(ctc_logits.size(1));C=int(ctc_logits.size(2))
    if blank!=C-1:raise ValueError('Blank must be final CTC class')
    if input_steps is None:input_steps=T
    if not 1<=input_steps<=T:raise ValueError('Invalid CTC steps')
    logits=ctc_logits[:,:input_steps,:].float().clone()
    logits[..., [pad,sos,eos,unk]]=-1e4
    lp=F.log_softmax(logits,dim=-1).transpose(0,1).contiguous()
    result=[]
    for tokens in candidates:
        seq=[int(x) for x in tokens]
        if any(x<0 or x>=C or x in (blank,pad,sos,eos,unk) for x in seq):
            raise ValueError('Forbidden CTC candidate token')
        repeats=sum(x==y for x,y in zip(seq,seq[1:]))
        if len(seq)+repeats>input_steps:
            result.append(-math.inf);continue
        if not seq:
            result.append(float(lp[:,0,blank].sum().item()));continue
        tgt=torch.tensor(seq,device=lp.device,dtype=torch.long)
        ilen=torch.tensor([input_steps],device=lp.device,dtype=torch.long)
        tlen=torch.tensor([len(seq)],device=lp.device,dtype=torch.long)
        loss=F.ctc_loss(lp,tgt,ilen,tlen,blank=blank,reduction='sum',zero_infinity=False)
        score=float(-loss.item())
        result.append(score if math.isfinite(score) else -math.inf)
    return result


def rank_rescoring(hypotheses:Sequence[Hypothesis],ctc_scores:Sequence[float],*,
                   sos:int,eos:int,ctc_weight:float=0.0,length_alpha:float=0.0,
                   eos_score_penalty:float=0.0,truncated_penalty:float=5.0
                   )->list[tuple[float,int]]:
    """Combined attention/CTC score with explicit length / truncation policy."""
    if not 0<=ctc_weight<=1 or length_alpha<0:
        raise ValueError('Invalid rescoring params')
    if len(hypotheses)!=len(ctc_scores):raise ValueError('Score/count mismatch')
    ranked=[]
    for idx,(h,ctc) in enumerate(zip(hypotheses,ctc_scores)):
        if ctc_weight==0:score=h.attn_logp
        elif not math.isfinite(ctc):score=-math.inf
        else:score=(1-ctc_weight)*h.attn_logp+ctc_weight*ctc
        n=len(h.symbols(sos,eos))
        score=score/length_penalty(n,length_alpha)
        score-=(eos_score_penalty if h.eos_found else truncated_penalty)
        ranked.append((score,idx))
    ranked.sort(key=lambda z:(z[0],-z[1]),reverse=True)
    return ranked


__all__=['Hypothesis','length_penalty','rank_hypothesis',
         'attention_beam_length_aware','greedy_decode',
         'attention_score_known_sequence','add_greedy_candidate',
         'text_from_ids','ctc_log_probabilities','rank_rescoring']

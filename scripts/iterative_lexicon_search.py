"""61 bounded second-round edits; no labels enter proposal/scoring."""
import math
import re
import torch
from scripts.train_text_lexicon import CORE,edits_one
from scripts.ctc_candidate_union import score_candidate,attention_scores
from models.ctc_attention_beam_v2 import ctc_log_probabilities

POLICIES={'G1':dict(seeds=1,budget=12),'G2':dict(seeds=2,budget=24)}


def valid_two_edits(root,text):
    a,b=re.split(r'(\s+)',root),re.split(r'(\s+)',text)
    if len(a)!=len(b) or a[1::2]!=b[1::2]: return False
    changes=[(x,y) for x,y in zip(a[::2],b[::2]) if x!=y]
    if not 1<=len(changes)<=2: return False
    for x,y in changes:
        x,y=CORE.fullmatch(x),CORE.fullmatch(y)
        if not x or not y or x[1]!=y[1] or x[3]!=y[3] or not edits_one(x[2].casefold(),y[2].casefold()): return False
    return True


def propose_second_round(root,original,first_round,lexicon,lm,policy):
    cfg=POLICIES[policy]; used={x['text'] for x in original+first_round}
    seed_candidates=[x for x in original if x['text']==root]+first_round
    ranked=sorted(seed_candidates,key=lambda x:-(score_candidate(x,.5,.8)+.5*lm.score(x['text'])))
    proposals=set()
    for seed in ranked[:cfg['seeds']]:
        proposals.update(s for s in lexicon.propose(seed['text'],budget=24) if s not in used and valid_two_edits(root,s))
    return sorted(proposals,key=lambda s:(-lm.score(s),s))[:cfg['budget']]


@torch.inference_mode()
def score_texts(model,image,vocab,texts):
    if model.training or any(p.requires_grad for p in model.parameters()): raise ValueError('Frozen eval model required')
    texts=[s for s in texts if all(ch in vocab['stoi'] for ch in s)]
    if not texts: return []
    features=model.encode_features(image); memory=model.features_to_memory(features); ctc=model.ctc_from_features(features)
    symbols=[tuple(vocab['stoi'][ch] for ch in s) for s in texts]
    ctcs=ctc_log_probabilities(ctc,symbols,blank=len(vocab['itos']),sos=1,eos=2,pad=0,unk=3)
    attn=attention_scores(model,memory,[(1,)+p+(2,) for p in symbols],batch_size=4)
    return [dict(text=s,ids=[1]+list(p)+[2],characters=len(s),eos_found=True,attn_logp=float(a),ctc_logp=float(b))
            for s,p,a,b in zip(texts,symbols,attn,ctcs) if math.isfinite(b)]

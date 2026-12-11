"""Fixed60 reference-free one-unit proposals and exact visual scoring."""
import math
import time
import torch
from scripts.ctc_candidate_union import attention_scores
from scripts.locked_train_lm_inference import select_with_lm
from models.ctc_attention_beam_v2 import ctc_log_probabilities


@torch.inference_mode()
def expand_candidates(model, image, vocab, lexicon, original, source_prediction):
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError('Frozen eval model required')
    used={c['text'] for c in original}
    texts=[s for s in lexicon.propose(source_prediction,budget=24)
           if s not in used and all(ch in vocab['stoi'] for ch in s)]
    additions=[]
    if texts:
        features=model.encode_features(image); memory=model.features_to_memory(features)
        ctc=model.ctc_from_features(features)
        symbols=[tuple(vocab['stoi'][ch] for ch in text) for text in texts]
        ctcs=ctc_log_probabilities(ctc,symbols,blank=len(vocab['itos']),sos=1,eos=2,pad=0,unk=3)
        attention=attention_scores(model,memory,[(1,)+s+(2,) for s in symbols],batch_size=4)
        for text,ids,a,b in zip(texts,symbols,attention,ctcs):
            if math.isfinite(b):
                additions.append(dict(text=text,ids=[1]+list(ids)+[2],characters=len(text),
                    eos_found=True,attn_logp=float(a),ctc_logp=float(b)))
    return additions


def decode_expanded(model,image,vocab,lexicon,lm):
    from scripts.candidate_pool_inference import decode_pool
    start=time.perf_counter()
    original=decode_pool(model,image,vocab['itos'],'P0')
    additions=expand_candidates(model,image,vocab,lexicon,original['candidates'],original['prediction'])
    candidates=original['candidates']+additions; selected=select_with_lm(candidates,lm)
    if image.device.type=='cuda': torch.cuda.synchronize()
    return dict(prediction=candidates[selected]['text'],candidates=candidates,selected_index=selected,
        original=original,new_candidates=len(additions),end_to_end_seconds=time.perf_counter()-start)

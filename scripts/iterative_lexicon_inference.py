"""End-to-end61, retaining all baseline60 paths and the original scorer."""
import time
import torch
from scripts.lexicon_candidate_expansion import decode_expanded
from scripts.iterative_lexicon_search import propose_second_round,score_texts
from scripts.locked_train_lm_inference import select_with_lm


def decode_iterative(model,image,vocab,lexicon,lm,policy):
    start=time.perf_counter(); base=decode_expanded(model,image,vocab,lexicon,lm)
    original=base['original']; n=len(original['candidates']); first=base['candidates'][n:]
    texts=propose_second_round(original['prediction'],original['candidates'],first,lexicon,lm,policy)
    extra=score_texts(model,image,vocab,texts); union=base['candidates']+extra
    k=select_with_lm(union,lm)
    if image.device.type=='cuda': torch.cuda.synchronize()
    return dict(prediction=union[k]['text'],candidates=union,selected_index=k,baseline=base,
                new_candidates=len(extra),end_to_end_seconds=time.perf_counter()-start)

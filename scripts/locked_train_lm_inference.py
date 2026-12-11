"""Reference-free fixed59 scorer and portable count LM; native model unchanged."""
from collections import Counter
import json
import math
from pathlib import Path
from scripts.ctc_candidate_union import score_candidate

LM_WEIGHT=.5


class FrozenTrainBigram:
    def __init__(self, payload):
        if payload['schema']!='TrainWhitespaceBigram-v1' or payload['parameters']!=dict(unigram_alpha=.1,context_mass=5.,casefold=True,EOS=True):
            raise ValueError('Unexpected locked LM schema')
        self.uni=Counter(payload['unigram']); self.context=Counter(payload['context'])
        self.bi=Counter({(a,b):n for a,b,n in payload['bigram']})
        self.total=sum(self.uni.values()); self.vsize=len(self.uni)+1

    def score(self,text):
        tokens=text.casefold().split(); result=0.
        for a,b in zip(['<s>']+tokens,tokens+['</s>']):
            p=(self.uni[b]+.1)/(self.total+.1*self.vsize)
            result+=math.log((self.bi[a,b]+5*p)/(self.context[a]+5))
        return result/(len(tokens)+1)


def select_with_lm(candidates, lm):
    if not candidates: raise ValueError('Nonempty visual candidates required')
    return max(range(len(candidates)),key=lambda i:score_candidate(candidates[i],.5,.8)+LM_WEIGHT*lm.score(candidates[i]['text']))


def export_lm(model, train_sha):
    return dict(schema='TrainWhitespaceBigram-v1',parameters=dict(unigram_alpha=.1,context_mass=5.,casefold=True,EOS=True),
        train_sha256=train_sha,unigram=dict(model.uni),context=dict(model.context),
        bigram=[[a,b,n] for (a,b),n in sorted(model.bi.items())])


def load_lm(path): return FrozenTrainBigram(json.loads(Path(path).read_text(encoding='utf-8')))


def decode_with_train_lm(model,image,itos,lm):
    from scripts.candidate_pool_inference import decode_pool
    result=decode_pool(model,image,itos,'P0')
    source_prediction=result['prediction']; selected=select_with_lm(result['candidates'],lm)
    return dict(**{k:v for k,v in result.items() if k not in ('selected_index','prediction')},
                selected_index=selected,prediction=result['candidates'][selected]['text'],
                source_prediction=source_prediction,LM_weight=LM_WEIGHT)

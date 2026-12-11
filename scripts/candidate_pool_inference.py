"""Reference-free P0/P1 CTC proposals and fixed Transformer rescoring."""
import math
import time
import torch
from scripts.ctc_candidate_union import ctc_prefix_beam, ctc_greedy_symbols, attention_scores, select_candidate
from models.ctc_attention_beam_v2 import ctc_log_probabilities


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize()

POLICIES = dict(P0=dict(beam_width=16, nbest=8, token_topk=32),
                P1=dict(beam_width=32, nbest=16, token_topk=32))


@torch.inference_mode()
def decode_pool(model, image, itos, policy):
    if policy not in POLICIES or model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError('Expected frozen eval model and registered candidate budget')
    budget = POLICIES[policy]
    sync(image.device); start = time.perf_counter()
    features = model.encode_features(image); memory = model.features_to_memory(features)
    ctc = model.ctc_from_features(features); z = ctc[0].float().clone(); z[:, :4] = -1e4
    lp = z.log_softmax(-1).cpu().numpy(); sync(image.device); encoded = time.perf_counter()
    proposals = [p for p, _ in ctc_prefix_beam(lp, blank=len(itos), **budget)]
    greedy = ctc_greedy_symbols(lp, len(itos)); symbols = list(dict.fromkeys(proposals + [greedy]))
    paths = [(1,) + p + (2,) for p in symbols]; proposed = time.perf_counter()
    attention = attention_scores(model, memory, paths, batch_size=4)
    ctcs = ctc_log_probabilities(ctc, symbols, blank=len(itos), sos=1, eos=2, pad=0, unk=3)
    candidates = [dict(ids=list(path), text=''.join(itos[t] for t in p), characters=len(p), eos_found=True,
                       attn_logp=float(a), ctc_logp=float(s) if math.isfinite(s) else None)
                  for p, path, a, s in zip(symbols, paths, attention, ctcs)]
    selected = select_candidate(candidates, list(range(len(candidates))), .5, .8)
    sync(image.device); done = time.perf_counter()
    return dict(policy=policy, candidates=candidates, selected_index=selected, ctc_greedy_index=symbols.index(greedy),
                prediction=candidates[selected]['text'], ctc_prediction=''.join(itos[t] for t in greedy),
                seconds=done-start, encode_seconds=encoded-start, proposal_seconds=proposed-encoded, scoring_seconds=done-proposed)


def pareto_pairs(errors):
    """Train-label preferences, good/bad index; never used by decoding."""
    return [(i, j) for i, a in enumerate(errors) for j, b in enumerate(errors)
            if a['char_errors'] <= b['char_errors'] and a['word_errors'] <= b['word_errors']
            and (a['char_errors'] < b['char_errors'] or a['word_errors'] < b['word_errors'])]

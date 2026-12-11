"""Frozen A55 + iterative lexicon G1; no working-directory or split dependency."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from threading import Lock
import time

from demo.image_input import model_array

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'demo/model_manifest.json'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_lexicon(payload):
    from scripts.train_text_lexicon import TrainTextLexicon, skeleton
    if payload['schema'] != 'DemoTrainLexicon-v1' or payload['min_count'] != 2:
        raise ValueError('Sai phiên bản từ điển demo.')
    lexicon = TrainTextLexicon.__new__(TrainTextLexicon)
    for name in ('words', 'uni', 'context'):
        setattr(lexicon, name, Counter(payload[name]))
    lexicon.bi = Counter({(a, b): n for a, b, n in payload['bi']})
    lexicon.lexicon = {w for w, n in lexicon.words.items() if n >= 2 and len(w) >= 2}
    lexicon.deletions = defaultdict(set)
    lexicon.skeletons = defaultdict(set)
    for word in lexicon.lexicon:
        lexicon.skeletons[skeleton(word)].add(word)
        for i in range(len(word)):
            lexicon.deletions[word[:i] + word[i + 1:]].add(word)
    lexicon.total = sum(lexicon.uni.values())
    lexicon.vsize = len(lexicon.uni) + 1
    return lexicon


class Recognizer:
    def __init__(self, device=None):
        import torch
        manifest = read_json(MANIFEST)
        if manifest['schema'] != 'FrozenDemo61-v1' or manifest['policy'] != 'G1':
            raise ValueError('Cấu hình demo không hợp lệ.')
        for name, digest in manifest['files'].items():
            path = ROOT / name
            if not path.is_file():
                raise FileNotFoundError(f'Thiếu tài nguyên demo: {name}')
            if sha256(path) != digest:
                raise ValueError(f'Tài nguyên đã thay đổi so với bản chốt: {name}')
        # Imports happen only after checking the frozen runtime files.
        from scripts.contextual_memory_bridge import ContextualMemoryBridge
        from scripts.locked_train_lm_inference import load_lm
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('Máy hiện không có CUDA khả dụng.')
        if self.device.type == 'cpu':
            torch.set_num_threads(min(4, torch.get_num_threads()))
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        self.vocab = read_json(ROOT / manifest['vocab'])
        cp = torch.load(ROOT / manifest['checkpoint'], map_location='cpu', weights_only=False)
        expected = dict(model_kind='FrozenCTCDecoderAdaptation-v1', branch='A', epoch=4,
                        updates=4436, context_active=True, memory_bridge_active=False)
        if any(cp.get(k) != v for k, v in expected.items()) or cp['vocab'] != self.vocab['itos']:
            raise ValueError('Checkpoint không khớp kiến trúc/vocabulary A55 đã chốt.')
        self.model = ContextualMemoryBridge(vocab_size=len(self.vocab['itos']))
        self.model.load_state_dict(cp['model'], strict=True)
        del cp
        self.model.context_active = True
        self.model.memory_bridge_active = False
        self.model.eval().requires_grad_(False)
        self.model.to(self.device)
        self.lm = load_lm(ROOT / manifest['lm'])
        self.lexicon = load_lexicon(read_json(ROOT / manifest['lexicon']))
        self.manifest = manifest
        self.lock = Lock()  # st.cache_resource is shared by browser sessions.

    def predict(self, image):
        import torch
        from scripts.iterative_lexicon_inference import decode_iterative
        # inference_mode is thread-local: enter it for every Streamlit request.
        with self.lock, torch.inference_mode():
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            start = time.perf_counter()
            tensor = torch.from_numpy(model_array(image)).to(self.device)
            try:
                generated = decode_iterative(self.model, tensor, self.vocab, self.lexicon, self.lm, 'G1')
            except torch.cuda.OutOfMemoryError as exc:
                torch.cuda.empty_cache()
                raise RuntimeError('GPU hết bộ nhớ. Hãy đóng kernel training/notebook và khởi động lại demo.') from exc
            original = generated['baseline']['original']
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            return dict(prediction=generated['prediction'], ctc_prediction=original['ctc_prediction'],
                        seconds=round(time.perf_counter() - start, 3),
                        device=str(self.device), candidate_count=len(generated['candidates']),
                        model='A55 + recipe 61 / G1',
                        checkpoint_sha256=self.manifest['files'][self.manifest['checkpoint']],
                        image_sha256=hashlib.sha256(image.tobytes() + str(image.size).encode()).hexdigest())

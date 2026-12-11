"""Small train-text-only lexicon proposals; exact visual rescoring is required."""
from collections import Counter, defaultdict
import math
import re
import unicodedata

CORE = re.compile(r'^([^\w]*)([^\W\d_]+)([^\w]*)$', re.UNICODE)


def skeleton(s):
    return ''.join(c for c in unicodedata.normalize('NFD', s) if not unicodedata.combining(c))


def edits_one(a, b):
    if abs(len(a)-len(b)) > 1 or a == b: return False
    if len(a) == len(b): return sum(x != y for x,y in zip(a,b)) == 1
    if len(a) > len(b): a,b = b,a
    return any(b[:i]+b[i+1:] == a for i in range(len(b)))


class TrainTextLexicon:
    def __init__(self, texts, min_count=2):
        self.words = Counter(); self.uni = Counter(); self.bi = Counter(); self.context = Counter()
        for text in texts:
            tokens = text.casefold().split(); self.uni.update(tokens + ['</s>'])
            for a,b in zip(['<s>']+tokens, tokens+['</s>']): self.bi[a,b] += 1; self.context[a] += 1
            for w in text.split():
                m = CORE.fullmatch(w)
                if m: self.words[m[2].casefold()] += 1
        self.lexicon = {w for w,n in self.words.items() if n >= min_count and len(w) >= 2}
        self.deletions = defaultdict(set); self.skeletons = defaultdict(set)
        for w in self.lexicon:
            self.skeletons[skeleton(w)].add(w)
            for i in range(len(w)): self.deletions[w[:i]+w[i+1:]].add(w)
        self.total = sum(self.uni.values()); self.vsize = len(self.uni)+1

    def score(self, text):
        """Per-whitespace-unit interpolated bigram log probability (including EOS)."""
        tokens = text.casefold().split(); result = 0.
        for a,b in zip(['<s>']+tokens,tokens+['</s>']):
            p = (self.uni[b]+.1)/(self.total+.1*self.vsize)
            result += math.log((self.bi[a,b]+5*p)/(self.context[a]+5))
        return result/(len(tokens)+1)

    def alternatives(self, word):
        if len(word) < 2 or not word.isalpha(): return []
        choices = set(self.skeletons[skeleton(word)])
        if word not in self.lexicon:
            choices |= self.deletions[word]
            for i in range(len(word)):
                deleted = word[:i]+word[i+1:]
                if deleted in self.lexicon: choices.add(deleted)
                choices |= self.deletions[deleted]
        return sorted((w for w in choices if edits_one(word,w)), key=lambda w:(-self.words[w],w))

    def propose(self, text, budget=24):
        if budget < 0: raise ValueError('Negative candidate budget')
        pieces = re.split(r'(\s+)', text); candidates = set()
        for i in range(0,len(pieces),2):
            match = CORE.fullmatch(pieces[i])
            if not match: continue
            word = match[2]
            if not (word.islower() or word.isupper() or word.istitle()): continue
            for replacement in self.alternatives(word.casefold()):
                if word.isupper(): replacement = replacement.upper()
                elif word.istitle(): replacement = replacement.title()
                changed = pieces.copy(); changed[i] = match[1]+replacement+match[3]
                candidates.add(''.join(changed))
        return sorted(candidates,key=lambda s:(-self.score(s),s))[:budget]

"""Independent corpus metrics. NFC only; preserve whitespace for CER/exact.

WER uses whitespace-delimited Vietnamese syllables, not lexical segmentation.
Empty-reference rates are undefined (None); insertions still count in totals.
"""
from collections import Counter
import unicodedata


def distance(reference, prediction):
    previous = list(range(len(prediction) + 1))
    for i, symbol in enumerate(reference, 1):
        current = [i]
        for j, other in enumerate(prediction, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (symbol != other)))
        previous = current
    return previous[-1]


def alignment(reference, prediction):
    """Independent full-matrix alignment, tie order match/substitute/delete/insert."""
    n, m = len(reference), len(prediction)
    table = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        table[i][0] = i
    for j in range(m + 1):
        table[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            table[i][j] = min(table[i - 1][j] + 1, table[i][j - 1] + 1,
                              table[i - 1][j - 1] + (reference[i - 1] != prediction[j - 1]))
    ops = []
    i, j = n, m
    while i or j:
        if i and j and reference[i - 1] == prediction[j - 1] and table[i][j] == table[i - 1][j - 1]:
            ops.append(('M', i - 1, j - 1)); i -= 1; j -= 1
        elif i and j and table[i][j] == table[i - 1][j - 1] + 1:
            ops.append(('S', i - 1, j - 1)); i -= 1; j -= 1
        elif i and table[i][j] == table[i - 1][j] + 1:
            ops.append(('D', i - 1, None)); i -= 1
        else:
            ops.append(('I', i, j - 1)); j -= 1
    return list(reversed(ops))


def sample_metrics(reference, prediction):
    ref, pred = (unicodedata.normalize('NFC', s) for s in (reference, prediction))
    counts = Counter(op[0] for op in alignment(ref, pred))
    errors = counts['S'] + counts['D'] + counts['I']
    if errors != distance(ref, pred):
        raise AssertionError('Independent distances disagree')
    return dict(S=counts['S'], D=counts['D'], I=counts['I'], char_errors=errors,
                word_errors=distance(ref.split(), pred.split()), ref_chars=len(ref),
                ref_words=len(ref.split()), exact=int(ref == pred), pred_length=len(pred))


def corpus_metrics(rows):
    rows = list(rows)
    totals = {k: sum(r[k] for r in rows) for k in
              ('S', 'D', 'I', 'char_errors', 'word_errors', 'ref_chars', 'ref_words', 'exact')}
    return dict(samples=len(rows), **totals,
                CER_pct=100 * totals['char_errors'] / totals['ref_chars'] if totals['ref_chars'] else None,
                WER_pct=100 * totals['word_errors'] / totals['ref_words'] if totals['ref_words'] else None,
                mean_pred_length=sum(r['pred_length'] for r in rows) / len(rows) if rows else None)

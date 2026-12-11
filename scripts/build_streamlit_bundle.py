"""Freeze recipe 61 demo assets without modifying any experiment artifact."""
import csv
import argparse
import json
from pathlib import Path

from demo.inference import ROOT, read_json, sha256, load_lexicon


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh-manifest', action='store_true', help='Refresh only the generated demo manifest; never experiment files.')
    args = parser.parse_args()
    from scripts.train_text_lexicon import TrainTextLexicon
    recipe_path = ROOT / 'runs/iterative_lexicon_20261123/inference_recipe.json'
    recipe = read_json(recipe_path)
    assert recipe['all_experiment_guards_pass']
    assert read_json(ROOT / 'runs/iterative_lexicon_20261123/verification.json')['passed']
    for name, key in [('checkpoint', 'checkpoint_sha256'), ('text_lm', 'text_lm_sha256'), ('train_path', 'train_sha256')]:
        assert sha256(ROOT / recipe[name]) == recipe[key], name
    for name, key in [('scripts/iterative_lexicon_inference.py', 'inference_sha256'),
                      ('scripts/iterative_lexicon_search.py', 'search_sha256')]:
        assert sha256(ROOT / name) == recipe[key], name
    with (ROOT / recipe['train_path']).open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle, delimiter='\t'))
    assert len(rows) == 4433
    lexicon = TrainTextLexicon([r['text'] for r in rows])
    payload = dict(schema='DemoTrainLexicon-v1', min_count=2, train_sha256=recipe['train_sha256'],
                   words=dict(lexicon.words), uni=dict(lexicon.uni), context=dict(lexicon.context),
                   bi=[[a, b, n] for (a, b), n in sorted(lexicon.bi.items())])
    restored = load_lexicon(payload)
    assert restored.words == lexicon.words and restored.bi == lexicon.bi
    assert restored.lexicon == lexicon.lexicon and restored.deletions == lexicon.deletions
    assert restored.skeletons == lexicon.skeletons and restored.uni == lexicon.uni
    for row in rows[:100]:
        assert restored.propose(row['text']) == lexicon.propose(row['text'])
    out = ROOT / 'demo/assets'
    out.mkdir(parents=True, exist_ok=True)

    def immutable_write(path, content):
        if path.exists():
            assert path.read_bytes() == content, f'Preserve existing frozen file: {path}'
        else:
            path.write_bytes(content)

    immutable_write(out / 'train_lexicon.json', (json.dumps(payload, ensure_ascii=False, sort_keys=True) + '\n').encode())
    immutable_write(out / 'vocab.json', (ROOT / 'data/processed/line/vocab.json').read_bytes())
    immutable_write(out / 'text_lm.json', (ROOT / recipe['text_lm']).read_bytes())
    examples = []
    for number, index in enumerate((0, 1, 12), 1):
        path = out / f'example_{number}.png'
        immutable_write(path, (ROOT / 'data/processed/line' / rows[index]['image']).read_bytes())
        examples.append(dict(path=path.relative_to(ROOT).as_posix(), label=f'Ảnh mẫu {number}',
                             origin='VNOnDB / train', train_index=index))
    # Pin architecture and the modules used by the existing decoding path.
    # Import the native classes here so transitive project imports are included.
    from scripts.contextual_memory_bridge import ContextualMemoryBridge
    from scripts.iterative_lexicon_inference import decode_iterative
    from scripts.candidate_pool_inference import decode_pool, sync
    import sys
    runtime = set()
    for module in list(sys.modules.values()):
        file = getattr(module, '__file__', None)
        if not file:
            continue
        path = Path(file).resolve()
        if path.is_relative_to(ROOT) and path.suffix == '.py' and path.parts[len(ROOT.parts)] in ('scripts', 'models', 'src'):
            if path.name != Path(__file__).name:
                runtime.add(path.relative_to(ROOT).as_posix())
    files = runtime | {'demo/inference.py', 'demo/image_input.py', recipe['checkpoint'], 'demo/assets/vocab.json', 'demo/assets/text_lm.json',
                       'demo/assets/train_lexicon.json'} | {e['path'] for e in examples}
    manifest = dict(schema='FrozenDemo61-v1', selected_on='2026-11-24', policy='G1',
                    checkpoint=recipe['checkpoint'], vocab='demo/assets/vocab.json',
                    lexicon='demo/assets/train_lexicon.json', lm='demo/assets/text_lm.json',
                    parameters=recipe['parameters'], validation_metrics=recipe['validation_metrics'],
                    historical_validation=True, examples=examples,
                    recipe_sha256=sha256(recipe_path),
                    files={name: sha256(ROOT / name) for name in sorted(files)})
    content = (json.dumps(manifest, ensure_ascii=False, indent=2) + '\n').encode()
    if args.refresh_manifest:
        (ROOT / 'demo/model_manifest.json').write_bytes(content)
    else:
        immutable_write(ROOT / 'demo/model_manifest.json', content)
    print(f'Frozen A55 + recipe61: {len(runtime)} runtime sources, 3 TRAIN examples; no test read.')


if __name__ == '__main__':
    main()

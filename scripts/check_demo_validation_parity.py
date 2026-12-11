"""Spot-check demo against three previously evaluated validation predictions."""
import csv
import json

import torch

from demo.inference import ROOT, Recognizer, sha256
from demo.image_input import open_upload, prepare_line, model_array
from scripts.diagnose_dense_memory import load_image


def main():
    recognizer = Recognizer()
    checkpoint = ROOT / recognizer.manifest['checkpoint']
    before = sha256(checkpoint)
    with (ROOT / 'data/processed/line/validation.tsv').open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle, delimiter='\t'))
    results = []
    for index in (0, 1, 63):
        row = rows[index]
        saved = json.loads((ROOT / f'runs/iterative_lexicon_20261123/records/{index:05d}.json').read_text(encoding='utf-8'))
        path = ROOT / 'data/processed/line' / row['image']
        image = prepare_line(open_upload(path.read_bytes()))
        expected_tensor = load_image(path, recognizer.device)
        actual_tensor = torch.from_numpy(model_array(image)).to(recognizer.device)
        result = recognizer.predict(image)
        record = dict(index=index, preprocessing_exact=torch.equal(expected_tensor, actual_tensor),
                      saved_prediction=saved['prediction'], demo_prediction=result['prediction'],
                      prediction_matches=result['prediction'] == saved['prediction'],
                      ctc_prediction=result['ctc_prediction'], seconds=result['seconds'])
        results.append(record)
        print(json.dumps(record, ensure_ascii=True), flush=True)
    report = dict(passed=all(r['preprocessing_exact'] and r['prediction_matches'] for r in results),
                  checkpoint_unchanged=before == sha256(checkpoint), records=results,
                  historical_validation_spot_check_only=True, no_new_accuracy_estimate=True,
                  no_test=True, user_image_not_available_as_local_file=True)
    out = ROOT / 'runs/streamlit_demo_diagnostic_20261125'
    out.mkdir(exist_ok=True)
    (out / 'validation_parity.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('PASSED' if report['passed'] and report['checkpoint_unchanged'] else 'FAILED', flush=True)
    if not report['passed'] or not report['checkpoint_unchanged']:
        raise RuntimeError('Demo parity failed; inspect diagnostic report.')


if __name__ == '__main__':
    main()

"""Exercise optional photo processing in the real Streamlit app, using frozen A55."""
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from demo.inference import ROOT, Recognizer, sha256, read_json
from demo.image_input import open_upload, prepare_line
from demo.photo_preprocessing import MODES, VERSION, prepare_photo_line


def element(app, kind, label):
    return next(item for item in getattr(app, kind) if item.label == label)


def comparison_tables(app):
    return [item for item in app.markdown if '| Ảnh | CTC | Dự đoán cuối |' in item.value]


def main():
    print('STEP: image parity', flush=True)
    from streamlit.testing.v1 import AppTest
    source = ROOT / 'demo.jpg'
    before = sha256(source)
    manifest_before = sha256(ROOT / 'demo/model_manifest.json')
    image = open_upload(source.read_bytes())
    diagnostic_dir = ROOT / 'runs/demo_photo_diagnostic_20261125'
    diagnostic = read_json(diagnostic_dir / 'diagnostic.json')
    crop = tuple(diagnostic['crop_pixels'])
    baseline = prepare_line(image, crop=crop)
    paths = dict(original='crop_gray', contrast='crop_autocontrast', background='crop_flat_gray',
                 blue_ink='crop_flat_red', binary='crop_otsu')
    for mode, name in paths.items():
        result = prepare_photo_line(image, crop=crop, mode=mode)
        with Image.open(diagnostic_dir / f'{name}.png') as expected:
            assert np.array_equal(np.asarray(result), np.asarray(expected)), mode
    assert np.array_equal(np.asarray(baseline), np.asarray(prepare_photo_line(image, crop=crop)))

    recognizer = Recognizer()
    print('STEP: frozen model loaded', flush=True)
    cp = ROOT / recognizer.manifest['checkpoint']
    cp_before = sha256(cp)
    data = source.read_bytes()
    upload = SimpleNamespace(name='demo.jpg', getvalue=lambda: data)
    predictions = []
    with patch('demo.inference.Recognizer', return_value=recognizer), \
         patch('streamlit.file_uploader', return_value=upload), \
         patch.object(recognizer, 'predict', wraps=recognizer.predict) as spy:
        app = AppTest.from_file(str(ROOT / 'streamlit_app.py'), default_timeout=240).run()
        print('STEP: upload page', flush=True)
        assert not app.exception
        element(app, 'checkbox', 'Cắt một dòng trong ảnh').check().run()
        element(app, 'slider', 'Vùng ngang (%)').set_range(19.0, 79.0)
        element(app, 'slider', 'Vùng dọc (%)').set_range(6.0, 14.5)
        app.run()
        print('STEP: crop selected', flush=True)
        assert not app.exception
        element(app, 'button', 'Nhận dạng văn bản').click().run()
        print('STEP: original prediction', flush=True)
        assert not app.exception and spy.call_count == 1
        raw = app.session_state['recognition']
        raw_expected = next(r for r in diagnostic['results'] if r['variant'] == 'crop_gray')
        assert raw['result']['prediction'] == raw_expected['prediction']
        assert raw['result']['ctc_prediction'] == '' and len(app.warning) >= 1
        # A mode change must hide the stale raw prediction.
        element(app, 'selectbox', 'Xử lý ảnh chụp').set_value('blue_ink').run()
        assert not app.exception and len(app.text_area) == 0
        element(app, 'checkbox', 'Đối chiếu nhận dạng trước / sau xử lý').check().run()
        element(app, 'button', 'Nhận dạng văn bản').click().run()
        print('STEP: blue ink comparison', flush=True)
        assert not app.exception and not app.error and spy.call_count == 3
        stored = app.session_state['recognition']
        expected = next(r for r in diagnostic['results'] if r['variant'] == 'crop_flat_red')
        assert stored['result']['prediction'] == expected['prediction']
        assert stored['baseline_result']['prediction'] == raw['result']['prediction']
        assert stored['preprocessing']['mode'] == 'blue_ink'
        assert stored['preprocessing']['crop_pixels'] == list(crop)
        assert len(comparison_tables(app)) == 1 and len(app.get('download_button')) == 3
        predictions.append(dict(mode='blue_ink', before=stored['baseline_result'], after=stored['result']))
        app.run()
        assert not app.exception and spy.call_count == 3
        # Switching to binary invalidates the previous text, then performs the pair again.
        element(app, 'selectbox', 'Xử lý ảnh chụp').set_value('binary').run()
        assert not app.exception and len(app.text_area) == 0 and not comparison_tables(app)
        element(app, 'button', 'Nhận dạng văn bản').click().run()
        print('STEP: binary comparison', flush=True)
        stored = app.session_state['recognition']
        assert not app.exception and spy.call_count == 5
        assert stored['result']['prediction'] == next(r for r in diagnostic['results'] if r['variant'] == 'crop_otsu')['prediction']
        predictions.append(dict(mode='binary', before=stored['baseline_result'], after=stored['result']))
        # Crop changes also invalidate text, then invalid crops disable recognition.
        element(app, 'slider', 'Vùng ngang (%)').set_range(20.0, 79.0).run()
        assert not app.exception and len(app.text_area) == 0
        element(app, 'slider', 'Vùng ngang (%)').set_range(50.0, 50.0).run()
        assert not app.exception and element(app, 'button', 'Nhận dạng văn bản').disabled
        # Check the existing clean TRAIN example path; no processing is selected by default.
        element(app, 'radio', 'Nguồn ảnh').set_value('Thử ảnh mẫu').run()
        assert not app.exception and element(app, 'selectbox', 'Xử lý ảnh chụp').value == 'original'
        element(app, 'button', 'Nhận dạng văn bản').click().run()
        print('STEP: clean train example', flush=True)
        assert not app.exception and spy.call_count == 6
        clean = app.session_state['recognition']
        assert clean['result']['prediction'] == 'Bản chất của thành công'
        assert clean['baseline_result'] is None and not comparison_tables(app)
        assert len(app.get('download_button')) == 2
    assert sha256(cp) == cp_before and sha256(source) == before
    assert sha256(ROOT / 'demo/model_manifest.json') == manifest_before
    report = dict(passed=True, preprocessing_version=VERSION, device=str(recognizer.device),
                  all_5_modes_exact_match_diagnostic_images=True,
                  real_photo_UI_before_after=True, cached_rerun_no_inference=True,
                  stale_results_hidden_on_mode_and_crop_change=True, invalid_crop_disables_inference=True,
                  clean_mode_original_prediction_unchanged=True, PNG_TXT_JSON_downloads_present=True,
                  JSON_state_has_mode_crop_and_both_predictions=True,
                  original_photo_checkpoint_and_frozen_manifest_unchanged=True,
                  single_photo_not_generalization=True, no_training=True, no_test=True,
                  predictions=predictions,
                  hashes={name:sha256(ROOT / name) for name in ['streamlit_app.py', 'demo/photo_preprocessing.py', 'demo/model_manifest.json']})
    out = ROOT / 'runs/photo_processing_demo_20261125'
    out.mkdir(exist_ok=True)
    (out / 'verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == '__main__':
    main()

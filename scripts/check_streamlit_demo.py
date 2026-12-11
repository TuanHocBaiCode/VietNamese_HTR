"""Real GPU recipe parity and Streamlit interaction smoke test (train images only)."""
from io import BytesIO
import json
from unittest.mock import patch

from PIL import Image

from demo.image_input import open_upload, prepare_line, model_array
from demo.inference import ROOT, Recognizer, read_json, sha256


def main():
    import torch
    from scripts.diagnose_dense_memory import load_image
    from scripts.iterative_lexicon_inference import decode_iterative
    from streamlit.testing.v1 import AppTest

    # Invalid uploads and transparent backgrounds must be handled before inference.
    for data in (b'', b'not an image'):
        try:
            open_upload(data)
            raise AssertionError('Invalid input accepted')
        except ValueError:
            pass
    transparent = Image.new('RGBA', (16, 16), (0, 0, 0, 0))
    buf = BytesIO(); transparent.save(buf, format='PNG')
    assert open_upload(buf.getvalue()).getpixel((0, 0)) == (255, 255, 255)
    try:
        prepare_line(Image.new('RGB', (20, 20)), crop=(10, 0, 10, 20))
        raise AssertionError('Empty crop accepted')
    except ValueError:
        pass

    recognizer = Recognizer()
    manifest = recognizer.manifest
    checkpoint = ROOT / manifest['checkpoint']
    before = sha256(checkpoint)
    examples = []
    for item in manifest['examples']:
        path = ROOT / item['path']
        image = prepare_line(open_upload(path.read_bytes()))
        actual = torch.from_numpy(model_array(image)).to(recognizer.device)
        expected = load_image(path, recognizer.device)
        assert torch.equal(actual, expected), 'Preprocessing differs from recipe61'
        examples.append(image)
    # Confirm wrapper agrees with the existing native decoder, independently called.
    with torch.inference_mode():
        expected = decode_iterative(recognizer.model, load_image(ROOT / manifest['examples'][0]['path'], recognizer.device),
                                    recognizer.vocab, recognizer.lexicon, recognizer.lm, 'G1')
    wrapped = recognizer.predict(examples[0])
    assert wrapped['prediction'] == expected['prediction']
    assert wrapped['ctc_prediction'] == expected['baseline']['original']['ctc_prediction']

    with patch('demo.inference.Recognizer', return_value=recognizer), \
         patch.object(recognizer, 'predict', wraps=recognizer.predict) as spy:
        app = AppTest.from_file(str(ROOT / 'streamlit_app.py'), default_timeout=240).run()
        assert not app.exception
        assert app.button[0].disabled
        app.radio[0].set_value('Thử ảnh mẫu').run()
        assert not app.exception and not app.button[0].disabled
        app.button[0].click().run()
        assert not app.exception and not app.error
        assert app.session_state['recognition']['result']['prediction'] == wrapped['prediction']
        assert spy.call_count == 1
        app.run()  # Downloads/other harmless reruns must reuse the result.
        assert not app.exception and spy.call_count == 1
        assert len(app.get('download_button')) == 2
        app.selectbox[0].set_value('Ảnh mẫu 2').run()
        assert not app.exception and len(app.text_area) == 0, 'Stale result shown for new image'
        app.button[0].click().run()
        assert not app.exception and spy.call_count == 2
        second = dict(app.session_state['recognition']['result'])
        # Invalid crop disables inference and hides the previous result.
        app.checkbox[1].check().run()
        app.slider[0].set_range(50, 50).run()
        assert not app.exception and app.button[0].disabled and len(app.text_area) == 0
        app.radio[0].set_value('Tải ảnh của bạn').run()
        assert not app.exception and app.button[0].disabled
    assert sha256(checkpoint) == before
    assert not recognizer.model.training and not any(p.requires_grad for p in recognizer.model.parameters())
    # Root paths must keep working when the shell's cwd is different.
    import os
    cwd = os.getcwd()
    try:
        os.chdir(ROOT / 'demo')
        assert read_json(ROOT / 'demo/model_manifest.json')['policy'] == 'G1'
        assert recognizer.predict(examples[1])['prediction'] == second['prediction']
    finally:
        os.chdir(cwd)
    report = dict(passed=True, device=str(recognizer.device), train_images_only=True, no_test=True,
                  checkpoint_unchanged=True, preprocessing_exact_all_3_examples=True,
                  recipe61_prediction_parity=True, UI_real_model_inference=True,
                  rerun_does_not_repeat_inference=True, downloads_present=True,
                  invalid_upload_crop_and_stale_result_checks=True, different_cwd_prediction=True,
                  predictions=[wrapped, second],
                  streamlit_app_sha256=sha256(ROOT / 'streamlit_app.py'))
    out = ROOT / 'runs/streamlit_demo_20261124'
    out.mkdir(exist_ok=True)
    (out / 'verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == '__main__':
    main()

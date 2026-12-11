"""Run from the project: python -m streamlit run streamlit_app.py"""
import hashlib
import html
import json
import re
from pathlib import Path

import streamlit as st

from demo.image_input import open_upload, prepare_line, model_canvas
from demo.inference import ROOT, MANIFEST, read_json
from demo.photo_preprocessing import MODES, VERSION, prepare_photo_line, png_bytes

st.set_page_config(page_title='VietScript · Nhận dạng chữ viết tay', page_icon='✍️', layout='wide')
st.markdown('''<style>
.block-container {max-width: 1180px; padding-top: 2.3rem; padding-bottom: 2rem;}
h1 {letter-spacing: -.045em; line-height: 1.15 !important;}
h3 {letter-spacing: -.02em;}
.eyebrow {color: #087F8C; font-size: .78rem; font-weight: 750; letter-spacing: .16em; margin-bottom: .7rem;}
.intro {color: #566A7A; font-size: 1.06rem; max-width: 760px; line-height: 1.7;}
.tag {display: inline-block; padding: .3rem .7rem; border-radius: 20px; background: #E4F3F1; color: #12665F; font-size: .8rem; margin: .3rem .3rem .9rem 0;}
div[data-testid="stMetric"] {background: #F0F5F8; border-radius: 12px; padding: 12px 16px;}
div[data-testid="stTextArea"] textarea {font-size: 1.12rem; line-height: 1.8;}
</style>''', unsafe_allow_html=True)


@st.cache_resource(show_spinner=False, max_entries=1)
def get_recognizer():
    from demo.inference import Recognizer
    return Recognizer()


def comparison_cell(text):
    # Escape recognized text before putting it in a Markdown table.
    text = html.escape(' '.join(text.splitlines()), quote=False)
    return re.sub(r'([\\`*_\[\]()|])', r'\\\1', text)


def main():
    if not MANIFEST.is_file():
        st.error('Chưa có tài nguyên demo. Chạy: python -m scripts.build_streamlit_bundle')
        st.stop()
    manifest = read_json(MANIFEST)
    with st.sidebar:
        st.markdown('### ✍️ VietScript')
        st.caption('Demo khóa luận · Chữ viết tay tiếng Việt')
        st.divider()
        st.markdown('**Cách sử dụng**')
        st.write('1. Chọn ảnh và cắt riêng một dòng chữ.\n2. Với ảnh chụp, thử cân bằng nền và xem trước.\n3. Nhấn **Nhận dạng văn bản**.')
        st.info('Nên dùng chữ tối trên nền sáng. Với ảnh nhiều dòng hoặc cả trang, hãy cắt riêng một dòng trước khi nhận dạng.')
        with st.expander('Mô hình & kết quả đánh giá'):
            st.write('DenseNet–Transformer · A55 + cấu hình giải mã 61')
            st.metric('CER validation', f"{manifest['validation_metrics']['CER_pct']:.2f}%")
            st.metric('WER validation', f"{manifest['validation_metrics']['WER_pct']:.2f}%")
            st.caption('Đo trên 1.229 ảnh validation đã dùng trong nghiên cứu. Đây không phải độ tin cậy của ảnh bạn tải lên; ảnh chụp ngoài thực tế có thể cho kết quả khác.')
        st.caption('Ảnh tải lên được xử lý trong bộ nhớ của ứng dụng, không ghi thành file trên ổ đĩa.')

    st.markdown('<div class="eyebrow">VIETSCRIPT / VIETNAMESE HANDWRITING RECOGNITION</div>', unsafe_allow_html=True)
    st.title('Viết tay thành văn bản.')
    st.markdown('<p class="intro">Chuyển một dòng chữ viết tay tiếng Việt thành văn bản có thể sao chép và tải xuống.</p>', unsafe_allow_html=True)
    st.markdown('<span class="tag">Tiếng Việt có dấu</span><span class="tag">Ảnh một dòng</span><span class="tag">DenseNet–Transformer</span>', unsafe_allow_html=True)

    left, right = st.columns([1.05, 1], gap='large')
    with left:
        with st.container(border=True):
            st.subheader('01 · Chọn ảnh')
            source = st.radio('Nguồn ảnh', ['Tải ảnh của bạn', 'Thử ảnh mẫu'], horizontal=True)
            data = None
            name = ''
            if source == 'Tải ảnh của bạn':
                upload = st.file_uploader('Kéo thả hoặc chọn ảnh', type=['png', 'jpg', 'jpeg', 'webp', 'bmp'],
                                          help='Tối đa 10 MB, 16 triệu pixel. Ảnh có một dòng chữ nằm ngang.')
                if upload:
                    data = upload.getvalue()
                    name = Path(upload.name).name
            else:
                labels = [item['label'] for item in manifest['examples']]
                label = st.selectbox('Chọn ảnh mẫu', labels)
                example = manifest['examples'][labels.index(label)]
                data = (ROOT / example['path']).read_bytes()
                name = Path(example['path']).name
                st.caption('Ảnh mẫu thuộc tập train VNOnDB, dùng minh họa thao tác; không đại diện cho chất lượng trên ảnh mới.')
            prepared = None
            original_line = None
            mode = 'original'
            compare = False
            identity = None
            if data:
                try:
                    image = open_upload(data)
                    image_id = hashlib.sha256(data).hexdigest()[:16]
                    with st.expander('Cắt dòng chữ / xoay ảnh'):
                        rotation = st.selectbox('Xoay ngược chiều kim đồng hồ', [0, 90, 180, 270],
                                                format_func=lambda angle: f'{angle}°', key=f'rotation_{image_id}')
                        invert = st.checkbox('Đảo màu: chữ sáng trên nền tối', key=f'invert_{image_id}')
                        use_crop = st.checkbox('Cắt một dòng trong ảnh', key=f'crop_{image_id}')
                        crop = None
                        if use_crop:
                            st.image(image.rotate(rotation, expand=True), caption='Ảnh trước khi cắt', width='stretch')
                            x = st.slider('Vùng ngang (%)', 0.0, 100.0, (0.0, 100.0), step=0.5, key=f'x_{image_id}')
                            y = st.slider('Vùng dọc (%)', 0.0, 100.0, (0.0, 100.0), step=0.5, key=f'y_{image_id}')
                            w, h = image.rotate(rotation, expand=True).size
                            crop = (round(x[0] * w / 100), round(y[0] * h / 100),
                                    round(x[1] * w / 100), round(y[1] * h / 100))
                    original_line = prepare_line(image, rotation=rotation, crop=crop, invert=invert)
                    mode = st.selectbox('Xử lý ảnh chụp', list(MODES), format_func=MODES.get,
                                        key=f'photo_mode_{image_id}',
                                        help='Cắt dòng trước, rồi chọn cách xử lý. Giữ nguyên phù hợp ảnh đã sạch. Không có chế độ nào bảo đảm tốt cho mọi ảnh.')
                    # Clear the prepared value first, so a processing error cannot reuse an old image.
                    processed = prepare_photo_line(image, rotation=rotation, crop=crop, invert=invert, mode=mode)
                    if mode != 'original':
                        compare = st.checkbox('Đối chiếu nhận dạng trước / sau xử lý', key=f'compare_{image_id}')
                        before, after = st.columns(2)
                        before.image(original_line, caption='Trước xử lý nền', width='stretch')
                        after.image(processed, caption='Sau xử lý — sẽ nhận dạng ảnh này', width='stretch')
                        st.caption('Kiểm tra dấu và nét mảnh còn nguyên. Nhị phân hóa có thể làm mất nét; hãy thử chế độ khác khi cần.')
                        st.download_button('↓ Tải ảnh dòng đã xử lý', png_bytes(processed),
                                           file_name=f'{Path(name).stem}_processed.png', mime='image/png',
                                           key=f'processed_download_{image_id}')
                    else:
                        st.image(processed, caption=f'{name} · {processed.width} × {processed.height} px', width='stretch')
                    prepared = processed
                    identity = hashlib.sha256(data + str((rotation, crop, invert, mode, compare, VERSION)).encode()).hexdigest()
                    if prepared.width / prepared.height < 2:
                        st.warning('Ảnh có thể chứa nhiều dòng hoặc nhiều khoảng trắng. Hãy kiểm tra vùng cắt.')
                    if prepared.width / prepared.height > 28:
                        st.warning('Dòng chữ rất dài; ký tự có thể bị thu nhỏ. Hãy thử cắt thành các đoạn ngắn hơn.')
                    with st.expander('Xem ảnh đầu vào mô hình'):
                        st.image(model_canvas(prepared), caption='Giữ tỷ lệ, nền trắng · 1024 × 64 px', width='stretch')
                        if compare:
                            st.image(model_canvas(original_line), caption='Đối chiếu: đầu vào chưa xử lý nền', width='stretch')
                except ValueError as exc:
                    prepared = None
                    st.error(str(exc))
            else:
                st.caption('Chưa có ảnh. Bạn có thể chọn “Thử ảnh mẫu” để bắt đầu.')

    with right:
        with st.container(border=True):
            st.subheader('02 · Nhận dạng')
            st.write('Kết quả giữ nguyên dấu tiếng Việt và dấu câu mà mô hình dự đoán.')
            if compare:
                st.caption('Đối chiếu sẽ nhận dạng hai lần trên cùng vùng cắt: trước và sau xử lý nền.')
            clicked = st.button('Nhận dạng văn bản', type='primary', disabled=prepared is None, width='stretch')
            if clicked:
                try:
                    with st.spinner('Đang nạp mô hình và đọc dòng chữ…', show_time=True):
                        recognizer = get_recognizer()
                        result = recognizer.predict(prepared)
                        baseline_result = recognizer.predict(original_line) if compare else None
                    processing = dict(version=VERSION, mode=mode, label=MODES[mode], rotation=rotation,
                                      crop_pixels=list(crop) if crop is not None else None, inverted=invert,
                                      comparison_enabled=compare)
                    st.session_state['recognition'] = dict(identity=identity, filename=name, result=result,
                                                          baseline_result=baseline_result, preprocessing=processing)
                except (OSError, ValueError, RuntimeError) as exc:
                    st.error(f'Chưa nhận dạng được: {exc}')
                except ImportError as exc:
                    st.error(f'Thiếu thư viện: {exc}. Hãy cài requirements-demo.txt bằng môi trường Python đã chạy notebook.')
            stored = st.session_state.get('recognition')
            if stored and prepared is not None and stored['identity'] == identity:
                result = stored['result']
                st.text_area('Văn bản dự đoán', result['prediction'], height=190, disabled=True,
                             key=f'prediction_{identity}')
                a, b = st.columns(2)
                a.metric('Thời gian nhận dạng', f"{result['seconds']:.2f} s")
                b.metric('Thiết bị', 'GPU · CUDA' if result['device'].startswith('cuda') else 'CPU')
                st.caption('Thời gian trên chưa gồm lần nạp mô hình đầu tiên. CPU có thể cần nhiều thời gian hơn.')
                stem = Path(name).stem or 'ket_qua'
                txt, js = st.columns(2)
                txt.download_button('↓ Tải văn bản TXT', result['prediction'].encode('utf-8'),
                                    file_name=f'{stem}.txt', mime='text/plain', width='stretch')
                report = dict(filename=name, **result, preprocessing=stored['preprocessing'],
                              before_processing=stored.get('baseline_result'))
                js.download_button('↓ Tải kết quả JSON', json.dumps(report, ensure_ascii=False, indent=2).encode('utf-8'),
                                   file_name=f'{stem}.json', mime='application/json', width='stretch')
                with st.expander('Đối chiếu với đầu ra CTC ban đầu'):
                    st.write(result['ctc_prediction'] or '(CTC không nhận được ký tự nào)')
                    st.caption('Đầu ra trước bước lựa chọn bằng Transformer và từ điển tiếng Việt của tập train.')
                if not result['ctc_prediction'].strip():
                    st.warning('CTC chưa nhận được chữ. Hãy kiểm tra vùng cắt và thử cân bằng nền; kết quả cuối có thể chưa sử dụng được.')
                if stored.get('baseline_result') is not None:
                    baseline = stored['baseline_result']
                    st.markdown('**Đối chiếu cùng một vùng chữ**')
                    rows = [
                        ['Trước xử lý nền', baseline['ctc_prediction'] or '(trống)', baseline['prediction'] or '(trống)'],
                        [MODES[mode], result['ctc_prediction'] or '(trống)', result['prediction'] or '(trống)'],
                    ]
                    # A two-row text table avoids native Arrow conversion on Windows.
                    st.markdown('| Ảnh | CTC | Dự đoán cuối |\n| --- | --- | --- |\n' +
                                '\n'.join('| ' + ' | '.join(comparison_cell(cell) for cell in row) + ' |' for row in rows))
                    st.caption('Bảng giúp bạn đối chiếu; ứng dụng không tự xác định bản nào đúng hơn.')
                st.caption('Hãy kiểm tra lại tên riêng, chữ số và dấu câu trước khi sử dụng văn bản.')
            else:
                st.info('Kết quả sẽ xuất hiện tại đây sau khi bạn nhấn nhận dạng.')
    st.divider()
    st.caption('VietScript · Demo nghiên cứu nhận dạng chữ viết tay tiếng Việt · Mô hình xử lý từng dòng chữ.')


if __name__ == '__main__':
    main()

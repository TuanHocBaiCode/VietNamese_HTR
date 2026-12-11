# VNOnDB Curriculum HTR — dự án độc lập

**Mục tiêu:** nhận dạng chữ viết tay Việt với DenseNet–Transformer Decoder, thử nghiệm chương trình học **Word → Line → Paragraph**. Không sử dụng hoặc ghi đè đường dẫn, checkpoint hay annotation của dự án UIT-HWDB cũ.

## Demo Streamlit — mô hình chốt ngày 24/11/2026

Người dùng đã chốt **A55 epoch 4 + cấu hình giải mã 61/G1** để xây dựng demo,
tạm dừng hướng cải tiến WER. CER **7,7727%**, WER **20,9701%** là kết quả trên
1.229 ảnh validation lịch sử; không phải độ tin cậy của ảnh tải lên hay kết quả test mới.
Notebook 65 được giữ để tham khảo, không cần chạy để dùng demo.

Chạy tại thư mục dự án, bằng **môi trường Python có PyTorch đã dùng cho notebook**:

```powershell
python -m pip install -r requirements-demo.txt
python -m streamlit run streamlit_app.py
```

Mở **http://localhost:8501**. Nếu đang mở kernel training dùng GPU, hãy đóng kernel
trước khi khởi động demo. Ứng dụng tự chọn CUDA nếu có, CPU nếu không có CUDA;
lần nhận dạng đầu cần thêm thời gian nạp checkpoint. Không cần train lại hoặc chạy notebook.

Chức năng:

- Tải PNG/JPG/WEBP/BMP (tối đa 10 MB, 16 triệu pixel), hoặc thử ba ảnh mẫu thuộc **tập train**.
- Xoay, đảo màu tùy chọn và cắt thủ công một dòng chữ bằng vùng ngang/dọc.
- Xem ảnh đã chọn và canvas đầu vào mô hình; nhận dạng đúng pipeline 61.
- Giữ kết quả qua các lần rerun, tải TXT UTF-8/JSON và xem đầu ra CTC để đối chiếu.
- Ảnh tải lên xử lý trong bộ nhớ, không tự ghi file; hỗ trợ từng dòng, chưa tự tách cả trang.

**Bổ sung xử lý ảnh chụp (25/11/2026):** sau khi cắt dòng, mục **Xử lý ảnh chụp** cho chọn
giữ nguyên, tăng tương phản, cân bằng nền giấy, cân bằng nền cho mực xanh, hoặc cân bằng
nền rồi nhị phân hóa. Mặc định vẫn giữ nguyên để dùng ảnh sạch như trước. Với ảnh chụp,
xem trước dấu và nét mảnh, chọn **Đối chiếu nhận dạng trước / sau xử lý**, rồi nhấn nhận dạng.
Ứng dụng hiển thị hai dự đoán trên cùng vùng cắt; không tự chọn bản đúng hơn.
Có tải ảnh đã xử lý PNG; JSON lưu chế độ, góc xoay, vùng cắt và hai kết quả nếu đối chiếu.
Đổi ảnh/vùng cắt/chế độ sẽ ẩn kết quả cũ tới khi nhận dạng lại.

Với `demo.jpg` người dùng cung cấp, vùng cắt tham khảo: ngang **19–79%**, dọc **6–14,5%**.
Bản chưa xử lý cho CTC trống; xử lý nền giúp nhận ra nhiều chữ hơn nhưng chưa đúng cả câu.
Đây là chẩn đoán trên một ảnh, không phải kết quả CER/WER mới hay bảo đảm trên mọi ảnh chụp.
Checkpoint, scorer61 và tiền xử lý gốc được giữ nguyên; phần xử lý tùy chọn nằm riêng trong
`demo/photo_preprocessing.py`. Kiểm thử: `python -X utf8 -m scripts.check_photo_processing_demo`;
biên nhận `runs/photo_processing_demo_20261125/verification.json`.

Mã chính: `streamlit_app.py`, `demo/inference.py`, `demo/image_input.py`.
`demo/model_manifest.json` khóa SHA-256 của checkpoint, runtime, vocabulary, LM và lexicon.
Checkpoint vẫn ở **`runs/visual_decoder_adaptation_ab_20261122/A/epoch_04.pt`**;
không xóa file này khi dọn dự án. Giữ cả `demo/`, `scripts/`, `models/`, `src/` và checkpoint
khi chuyển demo sang máy khác; chỉ sao chép `streamlit_app.py` là chưa đủ.
Các tài nguyên ngôn ngữ đã đóng gói trong `demo/assets/`; lúc nhận dạng không đọc train/validation/test TSV.
Ảnh mẫu và các tài nguyên dựa trên VNOnDB chỉ phục vụ demo địa phương; bộ dữ liệu không kèm bản ZIP mã nguồn.

Mô hình được cache một lần bằng `st.cache_resource` và khóa truy cập khi suy luận,
phù hợp với yêu cầu tài nguyên dùng chung phải an toàn khi nhiều phiên truy cập của
[Streamlit](https://docs.streamlit.io/develop/api-reference/caching-and-state/st.cache_resource).
Kết quả không hiển thị điểm xếp hạng thành phần trăm tin cậy.

Kiểm thử kỹ thuật (dùng ảnh train, không đo lại chất lượng tổng quát):

```powershell
python -X utf8 -m scripts.check_streamlit_demo
```

Biên nhận: `runs/streamlit_demo_20261124/verification.json`.
Không chạy `build_streamlit_bundle --refresh-manifest` để bỏ qua lỗi hash khi dùng demo;
nếu có lỗi hash, hãy kiểm tra file đã thay đổi trước. Script đóng gói chỉ dùng khi phát triển bản phát hành.

## 1. Đặt dữ liệu (KHÔNG kèm trong ZIP)

```
VNOnDB_Curriculum_HTR/
  data/raw/
    InkData_word/         # chứa các .inkml ở bất kỳ cấp thư mục con nào
    InkData_line/
    InkData_paragraph/
    train_set.txt
    validation_set.txt
    test_set.txt
```

Copy các thư mục và file từ bộ dữ liệu bạn đã tải vào `data/raw/`. Dữ liệu VNOnDB không được phân phối lại trong mã nguồn này.

## 2. Kiểm tra InkML và file split

Mở terminal tại thư mục dự án mới:

```powershell
python -m pip install -r requirements.txt
python -m scripts.inspect_data --raw data/raw --examples 5
```

**Quan trọng:** file split có thể chứa tên tài liệu/InkML hoặc nhóm writer tùy bản phát hành. `prepare_word.py` *chỉ chấp nhận* phân chia khi tên file InkML khớp rõ ràng với split; nếu không khớp, chương trình dừng và xuất `prepare_report.json` để chúng ta điều chỉnh mapper, tuyệt đối không chia ngẫu nhiên thay thế. Cách này tránh rò rỉ dữ liệu Word/Line/Paragraph.

## 3. Chuyển Word-level từ InkML sang ảnh

```powershell
python -m scripts.prepare_word --raw data/raw --out data/processed/word
```

Kết quả: `images/{train,validation,test}/*.png`, các file `train.tsv`/`validation.tsv`/`test.tsv`, `vocab.json`, `prepare_report.json`.

**Rà soát thủ công** ít nhất 20 ảnh/nhãn trước khi huấn luyện. Bộ chuyển đổi hiện hỗ trợ InkML absolute X/Y; nếu trace chứa delta/compressed encoding, bộ chuyển đổi sẽ báo lỗi chứ không cố vẽ sai. Nhãn lấy từ `Tg_Truth` của từng `traceGroup`, không suy ra từ tên file. Vị trí bút và dấu tiếng Việt phải kiểm tra bằng hình trực quan.

## 4. Huấn luyện Word-level

Cài bản PyTorch hỗ trợ CUDA thích hợp cho GTX 1650 trong đúng môi trường Python. Kiểm tra `torch.cuda.is_available()` trước.

Chạy thử 8 batch:
```powershell
python -m scripts.train_word --epochs 1 --max-batches 8 --out runs/word_smoke
```

Sau khi chạy thử ổn, bắt đầu thí nghiệm riêng:
```powershell
python -m scripts.train_word --epochs 10 --out runs/word_v1
```

Resume:
```powershell
python -m scripts.train_word --epochs 20 --out runs/word_v1 --resume
```

**Lưu ý:** Đây là training baseline Word-level, chưa phải pipeline đánh giá CER/WER hoàn chỉnh. Chỉ dùng loss để kiểm tra việc học; triển khai greedy/beam CER/WER trên **validation** trước khi chọn mô hình chính thức. Không dùng test chọn tham số.

## 5. Cấu trúc dự án

- `models/`: DenseNet–Transformer Decoder được **sao chép độc lập** từ mã nguồn tuần 7 để giữ hướng đề tài, không liên kết đường dẫn với dự án cũ.
- `src/inkml.py`: đọc nhãn `Tg_Truth`, trích nét và vẽ ảnh.
- `src/data.py`: vocabulary dựa trên train, Dataset và DataLoader Word-level.
- `scripts/inspect_data.py`: kiểm tra cấu trúc thực.
- `scripts/prepare_word.py`: xây ảnh, manifest và phát hiện split không khớp.
- `scripts/train_word.py`: train/validation CE, AMP và checkpoint.
- `notebooks/01_Inspect_VNOnDB_Word.ipynb`: kiểm tra và trực quan dữ liệu; notebook đầu tiên nên chạy.

## 6. Giới hạn của bản khởi đầu

Chúng tôi chỉ có **ảnh chụp thư mục** từ bạn, chưa có InkML thật và nội dung 3 split TXT. Do đó chưa thể xác thực conversion và split matching trên VNOnDB thực tế. **Không coi dữ liệu đã được chuẩn hóa cho đến khi kiểm tra được `prepare_report.json` và ảnh mẫu.**

Word-level, Line-level, Paragraph-level sẽ có **các manifest và checkpoint riêng**. Chúng ta triển khai Line-level sau khi Word-level đọc dữ liệu đúng và có CER/WER đáng tin cậy.

## 7. Quy ước cho notebook mới

Theo yêu cầu ngày 10/11/2026, mọi notebook/script mới có training hoặc validation phải có
thanh tiến trình (`tqdm.auto`): train theo epoch/update và validation theo số ảnh,
hiển thị tổng số bước, số đã hoàn thành, tốc độ/ETA và metrics phù hợp.
Khi resume, thanh tiến trình bắt đầu từ cursor/update đã lưu; không chỉ in log mỗi vài trăm bước.
Giữ log chi tiết để chẩn đoán lỗi. Không sửa code của run đã khóa chỉ để thêm giao diện tiến trình.

## 8. Inference đã xác nhận và notebook38

Mở `notebooks/38_Frozen_Inference_And_Residual_Error_Audit.ipynb` để chạy cấu hình candidate union đã khóa
và xem lỗi còn lại. `RUN_INFERENCE=True` nhận dạng một ảnh dòng; không cần nhãn hay dữ liệu mới.
API dòng lệnh: `python -m scripts.frozen_union_inference --image <ảnh_dòng> --out <thư_mục_mới>`.

Notebook có chế độ `RUN_LEGACY_BENCHMARK=True` cho benchmark test cũ, tắt mặc định.
Đây là hồi quy với cấu hình cố định, **không phải test độc lập mới** và không dùng để tuning.
Chi tiết: `reports/Frozen_Inference_And_Regression_Plan_20261110.md`.

Benchmark38 đã hoàn tất và được kiểm chứng: CER 34,3962% → 28,7128%, WER 59,0935% → 57,0208%,
60/60 writer cải thiện CER. Đây vẫn là benchmark lịch sử, không phải test độc lập mới.
Kết quả: `reports/Locked_Legacy_Regression_Results_20261110.md`.

## 9. Nghiên cứu tiếp: notebook39

`notebooks/39_Stroke_Blend_Augmentation_DenseNetTransformer_AB.ipynb` thử A/B augmentation nét chữ nhẹ,
chỉ trên train; validation ảnh gốc với union decoder cố định. Không thay checkpoint inference hiện tại.
Đã hoàn tất và kiểm chứng ngày11/11/2026: A CER29,1041%/WER57,6302%; B CER29,0958%/WER57,6975%.
Stroke-blend không đạt gate so đối chứng A; không tự thay inference đã khóa.
Đặt `RUN_TRAINING=True`, Run All; sau khi cả hai nhánh hoàn tất, tắt training và bật `RUN_VALIDATION=True`, Run All.
Training và validation có thanh tiến trình/ETA, hỗ trợ resume.
Protocol và giới hạn: `reports/Stroke_Blend_AB_Protocol_20261110.md`.
Kết quả/phân tích: `reports/Stroke_Blend_AB_Results_20261111.md`.
Hướng ưu tiên tiếp theo: diagnostic train-only cho N-best sequence-risk, có A clean fine-tuning làm đối chứng;
chi tiết `reports/Next_Model_Research_Plan_20261111.md`.

## 10. Notebook40 — N-best sequence-risk

`notebooks/40_NBest_Sequence_Risk_DenseNetTransformer_AB.ipynb` đã được chuẩn bị sau diagnostic train32
và benchmark A/B20 update trên run smoke riêng.
Cả hai nhánh chính khởi tạo A39, dùng ảnh gốc; B thêm sequence-risk, A giữ loss sạch làm đối chứng.

Chạy lần lượt ba giai đoạn, mỗi lần chỉ bật một cờ: `RUN_CACHE=True` → `RUN_TRAINING=True` → `RUN_VALIDATION=True`.
Giữ `SMOKE_MODE=False`, `MAX_NEW_UPDATES=0`; tắt cờ giai đoạn trước khi bật cờ kế tiếp.
Cache4.433 ảnh train có thể mất nhiều giờ, hỗ trợ resume từng ảnh. Mọi vòng có progress/ETA.
Cuối notebook có ảnh/nhãn/dự đoán A/B và xuất CSV như notebook39.
Chi tiết: `reports/Sequence_Risk_AB_Protocol_20261111.md`.

Cập nhật12/11/2026: đã hoàn tất và kiểm chứng. A CER27,6555%/WER56,3102%; B CER26,0805%/WER55,7822%.
B đạt toàn bộ gate, giảm1.320 lỗi ký tự so A,33/35 writer có CER cải thiện; vẫn là validation lịch sử/một seed.
Chữ số còn yếu: edit nhóm số898→912 trên1.137 reference digits; cần theo dõi khi lặp seed.
B40 là candidate nghiên cứu, chưa tự thay inference đã khóa.
Kết quả: `reports/Sequence_Risk_AB_Results_20261112.md`.
Ưu tiên tiếp: paired A/B2 seed mới, giữ nguyên cấu hình và dùng lại cache train;
chi tiết `reports/Sequence_Risk_Replication_Plan_20261112.md`.

## 11. Notebook41 — Lặp paired A/B với hai seed mới

`notebooks/41_Sequence_Risk_Paired_Seed_Replication.ipynb` đã chuẩn bị cho seed1337/1438 và2026/2127.
Tái sử dụng cache train hiện có, khởi tạo cùng A39; giữ nguyên loss/budget/decoder của notebook40.
Đã chạy thử20 update mỗi nhánh của mỗi seed theo schedule chính, kiểm parity seed42 và notebook/resume trên bản sao.
Đã hoàn tất/kiểm chứng: CER B tốt hơn A ở3/3seed, mean paired ΔCER−1,3487pp, sampleSD0,2424pp.
Gate chung chưa đạt vì WER tăng ởseed1337/2026; edit nhóm số tăng nhẹ cả3seed. Không tự promote hoặc chọn best seed.

Đặt `RUN_TRAINING=True`, `MAX_NEW_UPDATES=0`, Run All để tiếp tục từ20/2.218 mỗi nhánh.
Khi cả4nhánh hoàn tất, tắt training, bật `RUN_VALIDATION=True`, Run All để đánh giá và tổng hợp cùng seed42.
Không cần sinh N-best cache lại. Có progress/ETA, resume, prediction preview và thống kê lỗi chữ số.
Chi tiết QA, cách chạy và giới hạn: `reports/Sequence_Risk_Replication_Implementation_20261112.md`.
Kết quả: `reports/Sequence_Risk_Replication_Results_20261112.md`.
Đã làm diagnostic train32 cho mixed CER/WER risk, qua technical gate; chưa có kết quả training của phương pháp mới.
Hướng tiếp: `reports/Mixed_Sequence_Risk_Diagnostic_And_Plan_20261112.md`.

## 12. Notebook42 — CER-risk so với mixed CER/WER-risk

`notebooks/42_Mixed_CER_WER_Sequence_Risk_AB.ipynb` đã chuẩn bị từ diagnostic train32.
A mới giữ CER-risk hiện tại; B dùng0,5CER+0,5WER risk. Cả hai từ cùng A39, cùng cache/budget/decoder.
Đã hoàn tất/kiểm chứng: A CER26,0805%/WER55,7822%; B CER27,3656%/WER55,9634%.
Mixed-risk0,5/0,5 không đạt gate, dù giảm digit edits912→887; dừng cấu hình này, không tự promote.
Không cần tạo cache lại. Bật `RUN_TRAINING=True`, giữ `MAX_NEW_UPDATES=0`, Run All;
khi cả hai hoàn tất, tắt training và bật `RUN_VALIDATION=True`, Run All.
Có progress/ETA, resume, expectedCER/WER logs, prediction preview và digit guard.
Protocol/QA/giới hạn: `reports/Mixed_Sequence_Risk_AB_Protocol_20261112.md`.
Kết quả: `reports/Mixed_Sequence_Risk_AB_Results_20261112.md`.
Đã kiểm train32 giả thuyết cache N-best cũ: old/fresh support đều chấm bằng cùng CER-risk seed42,
candidate chọn từ fresh support có CER19,81%→18,32%, WER42,01%→41,03% trên32ảnh train.
Đây chỉ là probe, chưa có cải thiện validation của refresh-cache.
Hướng tiếp: A/B giữ CER-risk, cùng B40start, chỉ đổi cache A39cũ vs B40refreshmộtlần;
`reports/Sequence_Candidate_Refresh_Diagnostic_And_Plan_20261112.md`.

## 13. Notebook43 — Cache cũ so với refresh một lần

`notebooks/43_Once_Refreshed_Train_Candidate_Cache_AB.ipynb` giữ CER-risk, cảhai nhánh khởi tạo B40 seed42;
A dùng old A39 support8, B dùng support8 sinh mới từB40. Không chọn bestseed hoặc dùng mixed-risk.
Cache mới tách thư mục, đã tái sử dụng32ảnh probe; còn4.401ảnh cần sinh. Chưa có kết quả cải thiện validation.

Chạy lần lượt `RUN_CACHE=True` → `RUN_TRAINING=True` → `RUN_VALIDATION=True`, mỗi lần chỉ bật một cờ/Run All.
Giữ `SMOKE_MODE=False`; budgetcache/update bằng0 để chạy đủ.
Benchmark20update/nhánh ở run smoke32 riêng, không tính vào training chính; run chính bắt đầu từ0 sau khi đủcache.
Có progress/ETA, resume, dự đoán A/B và WER/CER/digit guards.
Chi tiết: `reports/Sequence_Cache_Refresh_AB_Protocol_20261112.md`.

Cập nhật13/11/2026: notebook43 đã hoàn tất/kiểm chứng. A CER24,8216%/WER54,6433%; B24,6880%/54,5657%.
Chênh nhỏ, CI chứa0, chưa đạt gate; giữ A/cache cũ làm nguồn nghiên cứu thay vì chọn B theo điểm ước lượng.
Kết quả: `reports/Sequence_Cache_Refresh_AB_Results_20261113.md`.
Ưu tiên tiếp: residual context chỉ cho CTC, giữ DenseNet/Transformer decoder;
đã qua identity/gradient train-only, chưa có model context đã học hoặc kết quả validation.
Chi tiết: `reports/Contextual_CTC_Diagnostic_And_Plan_20261113.md`.

## 14. Notebook44 — residual context chỉ cho CTC

`notebooks/44_Residual_Contextual_CTC_DenseNetTransformer_AB.ipynb` đã chuẩn bị:
cùngA43start, A frozen-context/bypass, B trainableBiGRUcontext, giữ DenseNet/Transformer/CER-risk/cache cũ.
Đã chạy20update/nhánh theo schedule chính; Bgate rời0 vàGRUgradient khác0, chưa có kết quả validation mới.
Không cần sinh cache. Bật `RUN_TRAINING=True`, `MAX_NEW_UPDATES=0`, Run All để tiếp tục từ20;
sau khi cảhai hoàn tất, tắt training vàbật `RUN_VALIDATION=True`, Run All.
Có progress/ETA, resume, context logs vàpredictionpreview; checkpointmodel cóversion riêng.
NativeGRU làmtrainingB chậm hơn (benchmark20update khoảng83s soA23s); inference latency được đo/guard riêng.
Protocol/QA/giới hạn: `reports/Contextual_CTC_AB_Protocol_20261113.md`.

Cập nhật 13/11/2026 sau full run và đối soát: A CER23,9517%/WER53,7685%; B17,0751%/46,3713%.
B đạt toàn bộ gate, giảm6,8766 điểm CER và7,3972 điểm WER; cả35writer cải thiện cảhai chỉ số.
Digit edits881→605, mất ký tự8.752→4.684; mean union latency tăng5,54%.
Đây vẫn là một pairedseed/validation lịch sử; chưa tựpromote hoặc đọc lại test.
Kết quả/phân tích: `reports/Contextual_CTC_AB_Results_20261113.md`.
Proof: `runs/contextual_ctc_review_20261113/verified_results.json`;
candidate cómodelversion riêng: `runs/contextual_ctc_review_20261113/research_candidate_B44.json`.
Ưu tiên tiếp: lặp paired A/B seed1337/2026 từ cùngA43, giữ cache/loss/decoder;
`reports/Contextual_CTC_Replication_Plan_20261113.md`.
Notebook/runner cho hai seed bổ sung được mô tả ở mục15 bên dưới.

## 15. Notebook45 — lặp paired A/B contextual CTC

`notebooks/45_Contextual_CTC_Paired_Seed_Replication.ipynb` dùng hai cặp sampler/dropout
1337/1438 và2026/2127, cùng nguồnA43/contextinit42/cấu hình notebook44.
Seed42 tham chiếu kết quả44, không train tiếp từB44 hoặc chọn seed tốt nhất.
Không cần sinh cache. Có progress/ETA/resume vàpreview ảnh/nhãn/câu A/B, CSV cho từng seed.

Bật `RUN_TRAINING=True`, giữ `MAX_NEW_UPDATES=0`, Run All;
khi cảbốn nhánh done, tắt training vàbật `RUN_VALIDATION=True`, Run All.
Tổng hợp riêng ba paired ΔCER/ΔWER, mean/sampleSD, digit errors, CI vàlatency;
không gộp ba seed thành105writer độc lập, không tựpromote hoặc đọc lại test.
Chi tiết triển khai/QA: `reports/Contextual_CTC_Replication_Implementation_20261113.md`.
Đã QA CUDA:20update mỗi nhánh theo schedule chính, resume21 trên bản sao qua kernel thật;
seed42 parity đạt dung saiFP32/RNGexact, evaluator smoke qua. Run tiếp tục từ20/2.218.
Proof: `runs/notebook45_validation_retry_20261113/validation.json`; chưa có kết quả replication đầy đủ.

Cập nhật14/11/2026: notebook45 đã hoàn tất và đối soát, cảba seed đạt toàn bộ gate.
Mean paired ΔCER−6,3412điểm % (sampleSD0,7121), ΔWER−7,3230điểm % (SD0,4012).
Cả35writer cải thiện cảCER/WER trong từng seed; validation vẫn là tập lịch sử tái sử dụng.
Kết quả: `reports/Contextual_CTC_Replication_Results_20261114.md`;
proof: `runs/contextual_ctc_replication_review_20261114/verified_results.json`.
Giữ B44seed42 làm nguồn tiếp, không chọn bestseed2026. Diagnostic train32 cho thấy teacher target drift nhỏ;
hướng tiếp theo là A/B hệ số alignment0,05vs0,20, giữ context active ở cảhai nhánh.
Đã qua train-only feasibility/control parity; chưa có full validation của hệ số mới.
Chi tiết: `reports/Contextual_Teacher_Alignment_Diagnostic_And_Plan_20261114.md`.

## 16. Notebook46 — tăng trọng số alignment KL

`notebooks/46_Contextual_CTC_Alignment_Weight_AB.ipynb` so sánh A KL0,05 với B KL0,20.
Cùng B44seed42, contextual CTC active/trainable ở cả hai nhánh; giữ teacher/support/loss khác/LR/decoder.
Không sinh cache mới hoặc lấy probe8update làm nguồn. Checkpoint có experiment metadata riêng.

Bật `RUN_TRAINING=True`, giữ `MAX_NEW_UPDATES=0`, Run All;
khi A/B done, tắt training vàbật `RUN_VALIDATION=True`, Run All.
Có progress/ETA/resume, context/KL logs, ảnh/nhãn/câu dự đoán A/B vàCSV.
Shutdown kernel notebook cũ đang giữ GPU trước khi chạy trên máy4GiB.
Chi tiết: `reports/Contextual_Alignment_Weight_AB_Implementation_20261114.md`.
Đã preflight20update mỗi nhánh theo schedule chính; chưa có full training/validation của hệ số mới.
QA kernel thật đã qua: resume21 trên bản sao, A parity với updater cũ max4,24e−8/RNGexact;
cảhai giữcontext active/trainable, evaluator smoke/resume vàcheckpoint guard qua.
Proof: `runs/notebook46_validation_20261114/validation.json`; run chính tiếp tục từ20/2.218update.

Cập nhật14/11/2026 saufullrun: A KL0,05 CER15,3509%/WER42,2973%; B KL0,20 CER15,3951%/WER42,2870%.
B không đạt gate, CI chứa0; giữ A46/KL0,05 làm nguồn nghiên cứu tiếp, không tựpromote.
Kết quả: `reports/Contextual_Alignment_Weight_AB_Results_20261114.md`;
proof: `runs/contextual_alignment_review_20261114/verified_results.json`.
Đã triển khai prototype thêm1scalar gate để đưa residual context CTC vào memory Transformer;
train32identity/train8gradient/train6timing qua technical gate, không optimizer update hoặc đọc test.
Notebook47 được mô tả ở mục17 bên dưới; chưa có fulltraining của prototype. Chi tiết:
`reports/Contextual_Memory_Bridge_Diagnostic_And_Plan_20261114.md`.

## 17. Notebook47 — cầu nối ngữ cảnh CTC vào Transformer

`notebooks/47_Contextual_CTC_Memory_Bridge_AB.ipynb` khởi tạo cùng A46/KL0,05.
A memory bridge frozen0/bypass; B bridge active/trainable từ gate0; CTC context active ở cả hai.
Giữ loss/teacher/support/LR khác/ảnh/memory/decoder; chỉ thêm một scalar gate cho cầu nối.
Không cần sinh cache. Checkpoint có model version và bridge config riêng.

Bật `RUN_TRAINING=True`, giữ `MAX_NEW_UPDATES=0`, Run All;
khi A/B done, tắt training và bật `RUN_VALIDATION=True`, Run All.
Có progress/ETA/resume, bridge logs, ảnh/nhãn/câu dự đoán A/B vàCSV.
Chi tiết: `reports/Contextual_Memory_Bridge_AB_Implementation_20261114.md`.
Đã QA20update mỗi nhánh trên lịch chính, resume21 qua kernel thật trên bản sao;
A parity với mô hình/updater nguồn max3,30e−8/RNGexact, B bridge gate rời0.
Proof: `runs/notebook47_validation_20261114/validation.json`; chạy tiếp từ20/2.218 mỗi nhánh.
Chưa có kết quả full training/validation của cầu nối mới.

Cập nhật15/11/2026: notebook47 hoàn tất/đối soát. A CER14,7782%/WER40,6357%; B14,7519%/40,4649%.
B có tín hiệu WER nhỏ (−0,1708điểm%,CI âm) nhưng chưa đạt ngưỡng0,5điểm% vàdigit edits395→400;
không đạt gate tổng thể, giữ A47 bypass làm nguồn tiếp, không tựpromote.
Kết quả: `reports/Contextual_Memory_Bridge_AB_Results_20261115.md`;
proof: `runs/contextual_memory_bridge_review_20261115/verified_results.json`.
Diagnostic train32 cho thấy support A47 mới phù hợp hơn support A39 cũ khi cùng current scorer;
đã qua train-only8update/nhánh, chưa có fullcache/fulltraining hoặc validation của hướng refresh này.
Hướng tiếp: `reports/Contextual_Candidate_Refresh_Diagnostic_And_Plan_20261115.md`.

## 18. Notebook48 — làm mới ứng viên train từ A47

`notebooks/48_Contextual_CTC_Train_Support_Refresh_AB.ipynb` so sánh support A39 cũ
với support A47 mới, cùng khởi tạo A47. CTC context bật và memory bridge bypass0
ở cả hai nhánh; giữ loss, alignment KL0,05, LR, seed và ngân sách.

Chạy lần lượt ba bước, mỗi lần chỉ bật một cờ rồi Run All:

1. `RUN_CACHE=True`, `MAX_NEW_CACHE_IMAGES=0`: tạo đủ4.433 support; tái sử dụng32 mục diagnostic đã kiểm tra, còn4.401 mục mới.
2. Tắt cache, bật `RUN_TRAINING=True`, `MAX_NEW_UPDATES=0`: huấn luyện A/B đầy đủ.
3. Tắt training, bật `RUN_VALIDATION=True`: đánh giá A/B và xuất ví dụ dự đoán/CSV.

Giữ `SMOKE_MODE=False`. Cache/train/validation có progress/ETA và resume.
Run chính bắt đầu từ0 cập nhật, các lượt smoke QA nằm riêng.
Trạng thái chuẩn bị ngày15/11/2026: chưa có kết quả fulltraining/validation48.
Chi tiết: `reports/Contextual_Candidate_Refresh_AB_Implementation_20261115.md`.

QA kernel thật đã qua defaults/cache/resume21 trên bản sao; A model/optimizer parity
trong dung sai FP32 (max6,3534e−8), RNGexact. Greedy/union2ảnh mỗi nhánh và resume qua.
Proof: `runs/notebook48_validation_20261115/validation.json`.
Tại thời điểm QA15/11: main0update, cache32/4.433; smoke20/nhánh riêng.

Cập nhật16/11/2026: notebook48 đã hoàn thành cache4.433 và2.218update/nhánh,
full union validation1.229ảnh. A CER14,4274%/WER39,5590%; B14,4119%/39,0517%.
Fresh support đạt toàn bộ9guard ở seed42: ΔWER−0,5073điểm%, CI dòng/writer âm;
D3.634→3.407, D_end1.428→1.325, digit edits365→360. CER CI vẫn chứa0.
Đã đối soát hash/checkpoint/cache/metrics/CI/logs, run gốc không thay đổi.
Kết quả: `reports/Contextual_Candidate_Refresh_AB_Results_20261116.md`;
proof: `runs/contextual_candidate_refresh_review_20261116/verified_results.json`.

Ưu tiên tiếp là replication hai seed1337/2026 từ cùng A47, dùng lại hai cache48,
không train tiếp từ B48, không sinh cache mới. Tại lượt nghiên cứu16/11 chưa có notebook49;
trạng thái triển khai và kết quả cập nhật ở mục19 bên dưới.
Protocol: `reports/Contextual_Candidate_Refresh_Replication_Plan_20261116.md`;
spec: `runs/contextual_candidate_refresh_replication_research_20261116/next_experiment_spec.json`.
Không tự promote, không đọc test; mọi kết quả này thuộc validation lịch sử.

## 19. Notebook49 — lặp A/B cache A39/A47 qua hai seed mới

Đã tạo `notebooks/49_Contextual_CTC_Cache_Refresh_Paired_Replication.ipynb`.
Giữ A47 khởi tạo, context bật/bridge tắt, loss/KL0,05/decoder như48;
chỉ đổi sampler/dropout1337/1438 và2026/2127. Dùng lại cả hai cache4.433 mục,
không cần tạo cache mới. Seed42 lấy kết quả48 đã đối soát.

Giữ `QA_MODE=False`, `RUN_SEEDS=(1337,2026)` và đường dẫn mặc định.
Bật `RUN_TRAINING=True`, `MAX_NEW_UPDATES=0`, Run All để chạy cả bốn nhánh;
khi hoàn thành, tắt training và bật `RUN_VALIDATION=True`, Run All.
Có progress/ETA/resume, bảng từng seed và paired mean/sample SD, ảnh/dự đoán A/B/CSV.
Mọi seed phải đạt đủ guard48 và mean paired ΔWER≤−0,5điểm%, không chọn bestseed.

Main ở `runs/contextual_candidate_refresh_replication_20261116`; cả bốn nhánh
bắt đầu từ0 cập nhật, QA tách riêng. Tại thời điểm triển khai16/11 chưa có kết quả fullrun49.
Chi tiết: `reports/Contextual_Candidate_Refresh_Replication_Implementation_20261116.md`.

QA GPU/kernel thật đã qua defaults/verify/resume cả ba seed trên bản sao;
model/optimizer parity với updater48 trong dung sai FP32 (max3,2815e−8), RNGexact.
Greedy/union2 ảnh mỗi nhánh và resume qua; tại QA16/11 main0, hai cache và run44–48 không đổi.
Proof: `runs/notebook49_validation_20261116_verified/validation.json`.
Bộ QA tách driver Jupyter nhẹ và postcheck torch nối tiếp để giảm Windows commit;
đóng kernel cũ còn giữ RAM/GPU trước khi chạy thí nghiệm đầy đủ.

Cập nhật18/11/2026: cả bốn nhánh49 đã hoàn tất2.218update và union validation1.229ảnh.
ΔWER42/1337/2026 lần lượt−0,5073/−0,3261/−0,2899điểm%; mean−0,3744, sampleSD0,1165.
Fresh support giảm D/D_end/digit edits ở cả ba seed, nhưng không đạt gate replication:
hai seed mới chưa giảm0,5điểm%, seed2026 CER tăng nhẹ và WER lineCI chứa0.
Không nới gate hoặc chọn bestseed. Đã tính lại metrics/CI/logs/hash, run gốc nguyên vẹn.
Kết quả: `reports/Contextual_Cache_Replication_Results_20261118.md`;
proof: `runs/contextual_cache_replication_review_20261118/verified_results.json`.

## 20. Nghiên cứu tiếp — supervised CTC weight0,1/0,3

Giữ nguồn control **A48seed42**, cùng support A39 và teacher A35; không lấy treatment
hoặc seed2026 theo điểm thấp nhất. Context bật, bridge tắt, KL0,05 và CER-risk giữ nguyên;
can thiệp duy nhất là trọng số supervised CTC, không phải weight decoder union.

Diagnostic train32/gradient8 và smoke8update mỗi nhánh đã qua technical gate;
control parity với updater48 max6,5952e−7/RNGexact, peak461.561.344byte.
CTC greedy train32 sau probe A CER8,8448%/WER28,9941%, B8,7545%/28,5996%.
Đây là chính32ảnh đã học, chưa chứng minh cải thiện validation; attention greedy cả hai
kém source. Không lưu trọng số probe hoặc dùng nó để tiếp tục main.

Kế hoạch: `reports/Contextual_CTC_Weight_Diagnostic_And_Plan_20261118.md`;
proof/spec: `runs/contextual_ctc_weight_diagnostic_20261118/verification.json`
và `next_experiment_spec.json`. Ba unit test và kiểm metrics/hash độc lập đã qua.
Chưa tạo notebook50 hoặc chạy fulltraining/validation cho hệ số mới. Không đọc test/tựpromote.

## 21. Notebook50 — A/B supervised CTC weight0,1/0,3

Đã triển khai `notebooks/50_Contextual_Supervised_CTC_Weight_AB.ipynb` theo protocol trên.
Cùng A48 control seed42, support A39 và teacher A35; context bật/bridge tắt,
KL0,05 và CER-risk/CE/suffix/LR/kiến trúc/decoder giữ nguyên. Chỉ CTC loss0,1/0,3 khác nhau.
Weight CTC0,5 trong decoder union không đổi. Không cần sinh cache mới.

Giữ `QA_MODE=False`, `MAX_NEW_UPDATES=0` và đường dẫn mặc định.
Bật `RUN_TRAINING=True`, Run All; khi cả A/B done, tắt training,
bật `RUN_VALIDATION=True`, Run All. Có progress/ETA/resume, bảng metrics/CI/gate,
ảnh/nhãn/câu dự đoán A/B và CSV. Hai nhánh chính bắt đầu từ0, QA nằm riêng.

Chi tiết: `reports/Contextual_CTC_Weight_AB_Implementation_20261118.md`.
Tại thời điểm triển khai18/11 chưa có kết quả fulltraining/validation50; spec ở mục20 ghi trạng thái lịch sử
lúc mới có diagnostic, không bị sửa sau khi khóa hash.

QA GPU/kernel thật đã qua defaults/verify/chặn validation sớm/resume20→21 trên bản sao;
A model/optimizer parity với updater48 max7,3691e−8, RNGexact. Greedy/union2 ảnh mỗi nhánh
và evaluator resume qua; main0, old cache và run44–49 không đổi.
Proof: `runs/notebook50_validation_20261118/validation.json`.

Cập nhật19/11/2026: fullrun50 hoàn thành/đối soát. A CER14,1971%/WER38,9688%;
B14,1732%/38,7048%, ΔWER−0,2640điểm% với CI dòng/writer âm. CTC0,3 **không đạt gate**:
mức WER chưa0,5điểm%, D+53, D_end+30, digit edits+3; CER CI chứa0.
Giữ A50control seed42 làm nguồn nghiên cứu, không promote B hoặc chọn bestseed.
Kết quả: `reports/Contextual_CTC_Weight_AB_Results_20261119.md`;
proof: `runs/contextual_ctc_weight_review_20261119/verified_results.json`.

## 22. Diagnostic tương tác support × CTC loss, chưa có notebook51

Đã probe2×2 từ cùng A50: A old/0,1; B frozenA47/0,1; C old/0,3; D frozenA47/0,3.
32 ảnh train/8update mỗi nhánh và union trên8 ảnh train cố định; không sinh cache mới.
Technical gate và ba unit test qua, control parity max3,8213e−7/RNGexact;
RNG cuối training bốn nhánh khớp, bridge0, peak<3GiB, source/run cũ không đổi.

Chưa có tín hiệu accuracy tích cực trên union train8: A/B/C CER12,0763%/WER32,4074%,
D12,5000%/33,3333%, tức D nhiều hơn A2 lỗi ký tự và1 lỗi đơn vị khoảng trắng.
Đây là dữ liệu đã học, không phải validation; không chọn D theo CTC greedy train32 thấp nhất.

Kế hoạch nếu kiểm định đầy đủ là đủ bốn nhánh từ cùng A50, primary D−A chốt trước,
báo mọi ablation/interaction; không trừ kết quả49/50 khác source để tính tương tác.
Report: `reports/Contextual_Support_CTC_Factorial_Diagnostic_And_Plan_20261119.md`;
proof/spec ở `runs/contextual_support_ctc_factorial_diagnostic_20261119/`.
Tại lượt diagnostic chưa tạo notebook51/fulltraining; đây là giả thuyết nghiên cứu,
không nâng cấp đã xác nhận. Triển khai tiếp theo ở mục23.

## 23. Notebook51 — full factorial support × CTC loss

Đã tạo `notebooks/51_Contextual_Support_CTC_Factorial.ipynb` theo protocol mục22.
Cùng A50 control seed42: A oldA39/0,1; B frozenA47/0,1; C oldA39/0,3; D frozenA47/0,3.
Dùng lại hai cache, không sinh mới; context bật/bridge tắt/KL0,05 và các yếu tố khác giữ nguyên.
Primary D−A chốt trước, không chọn bestarm; B/C là ablation bắt buộc và báo interaction/CI.

Giữ `QA_MODE=False`, `MAX_NEW_UPDATES=0` và đường dẫn mặc định.
Bật `RUN_TRAINING=True`, Run All để chạy cả bốn nhánh tuần tự;
khi cả bốn done, tắt training, bật `RUN_VALIDATION=True`, Run All.
Mỗi nhánh2epoch/2.218update; số dương MAX_NEW_UPDATES giới hạn update mới mỗi nhánh trong lượt.
Có progress/ETA/resume, bảng contrasts/CI và preview ảnh/nhãn/prediction_A/B/C/D/CSV.

Main `runs/contextual_support_ctc_factorial_20261119` bắt đầu0/nhánh, QA riêng.
Tám unit test qua về mapping/metadata, bootstrap/interaction, chốt dữ liệu và CSV.
Chưa có kết quả fulltraining/validation51; không coi kết hợp là nâng cấp đã xác nhận.
Chi tiết: `reports/Contextual_Support_CTC_Factorial_Implementation_20261119.md`.

QA GPU/kernel thật đã qua defaults/verify/chặn validation sớm/resume20→21 cả bốn nhánh
trên bản sao. A model/optimizer parity với updater48 max8,1869e−8/RNGexact;
RNG giữa A/B/C/D khớp. Greedy/union2 ảnh mỗi nhánh và resume qua, main0,
hai cache và run44–50 không đổi. Proof: `runs/notebook51_validation_20261119/validation.json`.

## 24. Cập nhật20/11: kết quả51 và hướng bảo đảm độ phủ train

Notebook51 đã hoàn tất; thông tin “chưa có fulltraining51” ở mục triển khai19/11 phía trên là trạng thái lịch sử.
A/B/C/D CER14,0813/14,1267/14,0885/14,1410%; WER38,5910/38,1147/38,4822/38,2286%.
Primary D−A không đạt gate: CER+0,0597pp, WER−0,3624pp, D_end+33 và edit chữ số+7.
Không promote kết hợp; nguồn nghiên cứu giữ A51 control, chưa đổi model demo.

Audit sâu cho thấy oracle pool A51 vẫn CER12,9060%, selector gap chỉ1,1753pp.
Phát hiện cùng283/4.433 ảnh train bị bỏ qua ở7giai đoạn nguồn nối tiếp do reset sampler seed42/epoch0–1.
Trong cùng nhóm61–90 ký tự, CTC CER train ở ảnh bị bỏ qua12,4570%, ảnh được lấy10,1772%; đây là tương quan.
Đã viết sampler giữ quota/8.866draw nhưng phủ đủ4.433 ảnh/hai epoch, qua17kiểm thử liên quan.
Ưu tiên A/B chỉ đổi sampler; chưa có fullvalidation hoặc notebook52 cho can thiệp này.
Hai probe tăng độ phân giải/pooling CTC chưa đủ tín hiệu để ưu tiên training dài.

Báo cáo: [Phân tích sâu và kế hoạch cải tiến](reports/Deep_Model_Improvement_Research_20261120.md).
Spec: `runs/coverage_followup_spec_20261120/next_experiment_spec.json`.
Proof: `runs/deep_research_verification_20261120/verification.json`.

## 25. Notebook52 đã sẵn sàng: kiểm định sampler phủ đủ train

Mở [52_Contextual_Coverage_Balanced_AB.ipynb](notebooks/52_Contextual_Coverage_Balanced_AB.ipynb).
Hai nhánh cùng A51 start, cùng quota và4.433draw/epoch,2epoch/2.218update mỗi nhánh.
A giữ sampler cũ; B phủ đủ4.433ảnh qua hai epoch. Kiến trúc, loss, supportA39 và union decoder giữ nguyên.

Bật `RUN_TRAINING=True`, giữ `QA_MODE=False`, `MAX_NEW_UPDATES=0`, Run All.
Khi cả A/B done, tắt training và bật `RUN_VALIDATION=True`, Run All.
Có progress/ETA/resume, kiểm actual sampled-index trace trước validation, bảng CER/WER/CI và ảnh/nhãn/predictions/CSV.
Main: `runs/contextual_coverage_ab_20261120`, đang0update; chưa có kết quả cải thiện52.

QA GPU20update/nhánh, kernel defaults/verify/guard/resume qua epoch/greedy+union2ảnh/preview/CSV đã qua.
Mười kiểm thử qua. Control model/optimizer gần updater cũ, RNGexact; resume từ cùng checkpoint20 gần tham chiếu22, RNGexact.
Chi tiết và giới hạn FP32: [báo cáo triển khai52](reports/Contextual_Coverage_AB_Implementation_20261120.md).
Proof: `runs/notebook52_validation_20261120/validation.json`. Nguồn và run50/51 giữ nguyên, không đọc test.

## 26. Kết quả52 và hướng decoder được bảo vệ

Notebook52 đã hoàn tất: A CER14,1040%/WER38,6479%; B CER13,7842%/WER37,8404%.
Coverage giúp giảm268lỗi ký tự/156lỗi whitespace, CER tốt hơn30/35writer; nhưng D+87/D_end+67/digit edits+10,
chưa đạt toàn bộ gate. Audit xác nhận actualcoverage4.150/4.433ảnh và cùng8.866draw.
Các thông tin main52 còn0update ở mục25 là trạng thái triển khai trước khi người dùng chạy.

Attentiongreedy B vẫnCER41,5734%, CTCgreedy14,4572%; oraclepoolCER12,7008%, nên reranking đơn thuần còn hạn chế.
Diagnostic bám ảnh/tiền tố và hai probe OCD-inspired trêntrain chưa cho lợi ích CER đáng dùng làm notebook dài.
Ưu tiên mới: đóng băng CNN/CTC, fine-tune decoder với residual đọc thêm memory4×128, giữ đường4×64 cũ.
Prototype thêm4gate0, source logits exact; sau1update CTC và frozenstate giữ nguyên trên32ảnh,13kiểm thử qua.
Đây mới là khả thi kỹ thuật; chưa có notebook53/fullvalidation hay bằng chứng chất lượng mới.

Báo cáo: [Kết quả52 và kế hoạch protected readout](reports/Contextual_Coverage_Results_And_Protected_Readout_Plan_20261120.md).
Audit: `runs/contextual_coverage_review_20261120/verified_results.json`.
Proof: `runs/coverage_followup_research_verification_20261120/verification.json`.
Spec: `runs/protected_dense_readout_plan_20261120/next_experiment_spec.json`.

## 27. Notebook53 — Protected Dense Readout đã triển khai

Mở [53_Protected_Dense_Readout_AB.ipynb](notebooks/53_Protected_Dense_Readout_AB.ipynb).
Cảhai từA52, CNN/CTC/BN cố định ởeval; samplercoverage giống nhau,2epoch/2.218update mỗi nhánh.
A giữmemory4×64; B thêm residual4×128 dùng chung MHAweights và4gate học từ0.
Có progress/ETA/resume, audittrace/frozenCTC, bảng metrics/CI và ảnh/nhãn/predictions/CSV.

Main `runs/protected_dense_readout_ab_20261120` đã được bắt đầu trong lúc QA; giữ nguyên lượt đang chạy.
Khi cả A/Bdone, tắt `RUN_TRAINING`, bật `RUN_VALIDATION`, Run All; giữ `QA_MODE=False`, `MAX_NEW_UPDATES=0`.
Không mở thêm trainingworker vào cùngRUN_DIR. Chưa có kết quả fullvalidation53.

QA qua14tests, nativefrozen-control model/optimizer/RNG, resume qua singleton cuối epoch,
greedy/union2ảnh/cache/preview/CSV. RawCTC32ảnh và frozenstate giữ nguyên; lowpathRNG A/Bkhớp.
Peak20updateA0,23GB/B0,29GB. QA dùng bản sao riêng, không ghi đè main/notebook người dùng.
Proof: `runs/notebook53_validation_20261120/validation.json`.
Chi tiết: [báo cáo triển khai53](reports/Protected_Dense_Readout_AB_Implementation_20261120.md).

## 28. Kết quả notebook53 và hướng CER dưới 10% — 21/11/2026

Notebook53 đã hoàn tất; trạng thái đang chạy ở mục27 là lịch sử triển khai.
A: CER13,8916%/WER37,9335%; B: CER13,8415%/WER37,9025%.
Chênh lệch CER chỉ −0,0501 điểm phần trăm, CI95% chứa0, thời gian inference tăng39,4%; không đạt gate.
B52 vẫn là điểm quan sát tốt nhất: CER13,7842%/WER37,8404%, chưa tự promote.

Mục tiêu strict CER<10% trên83.806 ký tự cần tối đa8.380 lỗi, giảm ít nhất3.172 lỗi so với B52.
Oracle trong candidatepool53 vẫn khoảng12,72%; đổi reranking đơn thuần không đủ trong pool đó.
Phân tích lỗi nghiêng về khả năng đọc nét/chữ phổ biến, không chỉ dấu hoặc ký tự hiếm.

Hướng ưu tiên là **học lại DenseNet/CTC bằng supervised CTC**, rồi thích nghi lại Transformer.
Thiết kế dự kiến8epoch với uniform shuffle, CTC NLL theo tổng ký tự, warmup/cosine,
BNrunningstats cố định; A/B chỉ khác augmentation scale/slant nhẹ.
Theo dõi CTCgreedy ở epoch1/2/4/8; endpoint cố định8. Các mốc≤12% ở4 và10–10,5% ở8 là mốc nghiên cứu, chưa là kết quả.
Sau đó vẫn phải đo pipeline Transformer cuối cùng bằng strictCER gốc.

Chưa tạo notebook54 hoặc chạy fullrecipe mới. Không đọc test, không đổi checkpoint demo.
Audit độc lập đã qua; không sửa run53.
Chi tiết: [phân tích và lộ trình](reports/Protected_Readout_Results_And_Sub10_Roadmap_20261121.md).
Spec: `runs/sub10_visual_relearning_plan_20261121/next_experiment_spec.json`.
Proof: `runs/sub10_research_verification_20261121/verification.json`.

## 29. Notebook54 — Học lại DenseNet/CTC, 21/11/2026

Đã triển khai [54_CTC_Visual_Relearning_AB.ipynb](notebooks/54_CTC_Visual_Relearning_AB.ipynb).
Mục28 là trạng thái trước triển khai; notebook54 hiện đã có, chưa full training/validation.
Hai nhánh cùng supervised CTC,8epoch/8.872update; Aảnh chuẩn, Bscale/slant nhẹ.
Khóa decoder/refinement/BNrunningstats; mở DenseNet/context/head. Không dùng cacheloss cũ.

Giữ `QA_MODE=False`, `MAX_NEW_UPDATES=0`, RUN_DIR mặc định.
Bật `RUN_TRAINING=True`, `RUN_VALIDATION=False`, RunAll.
Khi cả A/Bdone, tắt training và bật validation, RunAll lần nữa.
Có thanh tiến trình/ETA/resume, bảng các mốc1/2/4/8, ảnh/reference/predictionsA-B vàCSV.
Đóng kernel notebook cũ, không mở hai worker cùng RUN_DIR.

QA GPU đã qua conversion/gradient/BNfrozen/resume4→6 so liên tục6; notebook train/validation QA đã chạy không lỗi.
Đây là kiểm tra kỹ thuật, chưa có bằng chứng recipe mới giảm CER hoặc đạt10%.
Sau CTC vẫn cần thích nghi Transformer và đánh giá union cuối.
Chi tiết: [triển khai notebook54](reports/CTC_Visual_Relearning_AB_Implementation_20261121.md).

Sửa lỗi54 khi mở từ ổ `d:`: manifest dùng đường dẫn tương đối, không báo drift giả vì `D:`/`d:`.
Đã sửa lỗi gõ `Trues` trong notebook và sao lưu notebook/protocol cũ tại `runs/notebook54_path_repair_20261121`.
Main chưa có checkpoint khi sửa; không đổi recipe. Khi đã mở notebook trước sửa, mở lại file rồi restart kernel.

## 30. Notebook54 hoàn tất — CTC CER9,5769%, bước tiếp theo là decoder

Cập nhật22/11/2026 cho chuỗi thí nghiệm đăng ký21/11.
Cả A/Bdone8epoch/8.872update; số liệu validation1.229dòng đã kiểm toán từ predictions/checkpoint/actualtrace.
Nguồn CTC14,7495%/WER41,7383%; A54epoch8 CER10,4682%/WER30,5466%;
**B54epoch8 CTCgreedy CER9,5769%/WER28,3777%**,8.026lỗi/83.806ký tự.
B−A CER−0,8913pp/WER−2,1690pp,34/35writer cải thiện; mọi gate định trước đều qua.
Đây là validation lịch sử; đã đạt<10% choCTC, chưa có số hybridTransformer mới.

Nguồn nghiên cứu tiếp: `runs/ctc_visual_relearning_ab_20261121/B/epoch_08.pt`, nativeContextualMemoryBridge,
SHA256 `990cf21f65f20c2c49a1b55a23feb1864fbe6e2652ea6096641199861b66a612`.
Không tự đổi modeldemo. B52 vẫn là kết quả hybrid đã đo trước,13,7842%/37,8404%.

Nhược điểm: WER28,38%,exact76/1.229; các kiểu chữ khó còn lỗi cao và phần lớn lỗi là nhầm chữ gốc.
Probe train-only cho thấy decoder cũ chưa phù hợp encoder mới; ưu tiên khóaCNN/CTC để bảo vệ9,58%,
thích nghi decoder/refinement bằng nhãn thật rồi đánh giá CTC/attention/hybrid riêng.
Không dùng lại riskA39/alignmentA35; nếu thêmalignment thì tạo từB54CTC trêntrain.
Chưa tạo notebook55 hoặc chạy adaptation.

Chi tiết: [kết quả54 và hướng tiếp theo](reports/Visual_Relearning_Results_And_Decoder_Adaptation_20261121.md).
Proof: `runs/visual_relearning_review_20261121/verified_analysis.json`.
Spec: `runs/decoder_adaptation_plan_20261121/next_experiment_spec.json`.

## 31. Notebook55 — Thích nghi Transformer, giữ nguyên CTC B54

Đã tạo [55_Frozen_CTC_Decoder_Adaptation_AB.ipynb](notebooks/55_Frozen_CTC_Decoder_Adaptation_AB.ipynb), ngày22/11/2026.
Nguồn là B54 epoch8; khóa DenseNet/CTC và BN, chỉ học decoder cùng visual refinement.
A dùng clean CE; B thêm KL0,05 với căn chỉnh mới từ B54 trên train. Không dùng cache cũ.
Hai nhánh cùng4epoch/4.436update, chạy tuần tự. Mục30 là trạng thái trước triển khai55.

Giữ `QA_MODE=False`, `MAX_NEW_UPDATES=0`, RUN_DIR mặc định.
Bật `RUN_TRAINING=True`, `RUN_VALIDATION=False`, RunAll.
Khi cả A/Bdone, tắt training và bật validation, RunAll lần nữa.
Có progress/ETA/resume cho cache, train và validation; có ảnh/nhãn/CTC/A-Bpredictions cùng CSV.
Mốc1/2 đo attention greedy; endpoint4 đo fixed hybrid union0,5/alpha0,8 và kiểm CTC parity.
Hybrid beam search chậm hơn CTC; validation có cache để chạy tiếp sau gián đoạn.

15tests và QA GPU/kernel/resume đã qua. Sai số model resume FP32 tối đa1,28e−6;
CTC frozen state phải exact. Chưa có fulltraining/validation55 hoặc kết quả hybrid mới.
Chi tiết: [triển khai55](reports/Frozen_CTC_Decoder_Adaptation_Implementation_20261122.md).
Proof: `runs/notebook55_validation_20261122/delivery_verification.json`.

## 32. Notebook55 hoàn tất — Hybrid đạt CER dưới10%

Cập nhật22/11/2026. A55epoch4 hybrid CER9,1163%/WER25,9706%; B55epoch4 CER9,1044%/WER26,0275%.
Cả hai đạt mục tiêu hybrid<10% trên validation lịch sử. B chỉ bớt10lỗi ký tự nhưng thêm11lỗi đơn vị khoảng trắng;
CI chứa0 và không qua gate alignment. Nguồn nghiên cứu tiếp ưu tiên **A55 control**, không tự promote B.
Checkpoint: `runs/visual_decoder_adaptation_ab_20261122/A/epoch_04.pt`,
SHA256 `f805deb6917c18c5813059f82af5f106cf47e2834c9d7e1eb981bd120c0eb732`.

Attention greedy A vẫnCER42,36%; Transformer có lợi ích qua chấm điểm candidate nhưng sinh câu còn yếu.
Cùng CTC pool, CTC ML đạt9,3812%/27,8911%, Transformer rescoring đạt8,9695%/26,1311%.
Chính sách pool gọn này giảmCER nhưng WER xấu hơn full-hybrid A55, nên chưa thay bản chính.
Probe train8 đạt khoảng7,25× nhanh hơn full search; chưa phải latency validation/deployment được xác nhận.

Ưu tiên tiếp theo: replay thật pipeline CTC proposal + Transformer rescoring với source A55,
rồi học xếp hạng bằng N-best mới trên train, xét cả lỗi ký tự và lỗi đơn vị khoảng trắng.
Giữ CNN/CTC cố định, không dùng riskA39 hoặc nâng alignment chỉ vì gain nhỏ.
Chưa tạo notebook56, chưa fullvalidation lite hoặc training ranking mới.
Chi tiết: [phân tích55 và lộ trình reranking](reports/Decoder_Adaptation_Results_And_Reranking_Roadmap_20261122.md).
Audit: `runs/decoder_adaptation_review_20261122/verified_analysis.json`.
Spec: `runs/ctc_proposal_reranking_plan_20261122/next_experiment_spec.json`.

## 33. Notebook56 — Kiểm chứng pipeline CTC proposal/Transformer rescoring

Đã tạo [56_CTC_Proposal_Transformer_Rescoring.ipynb](notebooks/56_CTC_Proposal_Transformer_Rescoring.ipynb), ngày22/11/2026.
**Bước này không train:** dùng nguyên A55epoch4, CTC sinh candidate và Transformer chấm điểm. Mục32 là trạng thái trước triển khai56.

Đóng kernel cũ; giữ `QA_MODE=False`, `MAX_NEW_IMAGES=0`, RUN_DIR mặc định.
Bật `RUN_VALIDATION=True` để replay thật1.229ảnh. Có thể bật luôn `RUN_BENCHMARK=True` để sau đó đo full/lite ghép cặp trên16ảnh train.
RunAll; có tiến trình/ETA/resume từng ảnh, bảng CER/WER/CI/parity/guard, biểu đồ, ảnh/nhãn/CTC/full/lite vàCSV.
Không có cờtraining. Cảhai cờvalidation/benchmark mặc địnhFalse.

4tests và QA GPU/kernel/resume đã qua; weights/buffers không đổi, CTC và cached policy khớp trên ảnh QA.
Main mới chỉ verifyprotocol; chưa fullvalidation56 hoặc benchmark chính. WER tradeoff phải được báo, không tựpromote.
Chi tiết: [triển khai56](reports/CTC_Proposal_Rescoring_Implementation_20261122.md).
Proof: `runs/notebook56_validation_20261122/delivery_verification.json`.

## 34. Notebook56 hoàn tất — Lite CER8,9695%, benchmark nhanh10,92×

Đã replay thật1.229validation và benchmark16ảnh train. Lite khớp cached policy1229/1229,
CTC greedy/paths giữ nguyên; source vẫn A55, không có model được train mới.
Lite CER8,9695%/WER26,1311%, fullA55 CER9,1163%/WER25,9706%.
Giảm123charerrors nhưng tăng31worderrors, exact106→103; WERguard trượt nên không tựpromote.

Lite validation trung bình0,7121s/ảnh. Benchmark ghép cặp trên14ảnh sau bỏ2ảnh đầu:
full6,8620s/lite0,6286s,10,92×; đây là benchmark nhỏ trêntrain, không phải latencyweb.
CTC proposal chiếm82,38% thời gian lite, là điểm nghẽn hiệu năng mới.

Trong36dòng WER tăng, chỉ11dòng có candidate hiện tại giảm worderrors mà không tăng charerrors;
cần tiền kiểm độ phủ candidate trêntrain trước khi khóa Pareto ranking.
Hướng tiếp: so pool16/8 với32/16 trêntrain nhỏ, rồi nếu đủ hữu ích mới sinhfreshN-best vàtrainranking,
giữCNN/CTC cố định, cùng source/control/budget vàguardWER khôngxấuhơnfullA55.
Chưa tạo57 hoặc mở training mới.
Chi tiết: [kết quả56 và hướng candidate coverage](reports/CTC_Proposal_Results_And_Candidate_Coverage_20261122.md).
Audit: `runs/ctc_proposal_review_20261122/verified_analysis.json`.
83ví dụ tradeoff: `runs/ctc_proposal_review_20261122/tradeoff_examples.csv`.
Spec: `runs/candidate_coverage_ranking_plan_20261122/next_experiment_spec.json`.

## 35. Notebook57 — Fresh N-best và Pareto candidate ranking

Đã tạo [57_Pareto_Candidate_Ranking_AB.ipynb](notebooks/57_Pareto_Candidate_Ranking_AB.ipynb), ngày22/11/2026.
Tiền kiểm64ảnh train cho P1 nhiều cặp Pareto hơn nhưng chậm gần2×, nên dùng P1 cho cache huấn luyện và giữ P0 khi inference.
A tiếp tục cleanCE; B cùngCE+0,1 ranking loss, margin0,05. Khóa CNN/CTC/BN, chỉ học decoder/refinement.
Hai nhánh cùng2epoch/2.218update, sourceA55, cache/order/RNG; treatment chỉ là loss ranking.

Đóng kernel cũ, giữ `QA_MODE=False`, `MAX_NEW_UPDATES=0`, RUN_DIR mặc định.
Bật `RUN_TRAINING=True`, `RUN_VALIDATION=False`, RunAll. Runner tạo freshP1traincache trước, có progress/ETA/resume từng ảnh.
Phần cache có thể lâu vì prefixbeam chủ yếu chạyCPU. Khi A/Bdone, tắt train, bật validation, RunAll lần nữa.
Có bảng baseline/full/lite/A-B, CI/guard, loss, ảnh/nhãn/dự đoán vàCSV.

5tests và QA GPU/kernel/resume đã qua, kể cả dòng train dài nhất158ký tự; CTC/frozenstate exact.
Chưa chạy fullcache/training/validation57 hoặc có kết quả model mới. Không tự thay modeldemo.
Chi tiết: [triển khai57](reports/Pareto_Candidate_Ranking_Implementation_20261122.md).
Proof: `runs/notebook57_validation_20261122/delivery_verification.json`.

## 36. Notebook57 hoàn tất — Chưa có lợi ích rõ từ Pareto ranking

Cập nhật23/11/2026. Cả A/B hoàn tất2epoch/2.218update và validation1.229dòng; audit cache305.822cặp,
sampletrace, frozenCTC, checkpoint, loss, metrics và CI đã qua. Mục35 là trạng thái trước fullrun.
A57 CE đạtCER8,9659%/WER26,0845%; B57 ranking8,9671%/26,0845%.
B nhiều hơnA1lỗi ký tự, CI chứa0 và không qua gate. So nguồn lite56, A chỉ bớt3charerrors/9worderrors;
WER vẫn xấu hơn fullA55 (25,9706%). Không tự đổi checkpoint hoặc gọi ranking thành công.

Probe train64: teacher-forced accuracy source88,8352→A89,2035/B89,1805%, nhưng top1 ranking gần như không tốt hơn.
P1 pair-correct source72,3175→B72,5367%; số ảnh selected bị dominated20→21. Đây là in-sample diagnosis,
không phải bằng chứng generalization hoặc nguyên nhân plateau đã được chứng minh.

Giữ A55 full/lite làm baseline ổn định. Hướng kế tiếp là tiền kiểm hard-pair mining và gradient scale trêntrain,
đánh giá top1/margin trước khi mở fulltraining; không mặc định tăng epoch/weight với cùng recipe.
Audit: `runs/pareto_training_review_20261123/verified_analysis.json`.
Probe: `runs/pareto_transfer_probe_20261123/diagnostic.json`.
Spec: `runs/focused_ranking_diagnostic_plan_20261123/next_experiment_spec.json`.
Chưa tạo58, chưa có training mới hoặc đọc test.

## 37. Notebook58 — Hard-word ranking ưu tiên WER (23/11/2026)


Notebook58: [58_Focused_Word_Ranking_AB.ipynb](notebooks/58_Focused_Word_Ranking_AB.ipynb).
Đây là thí nghiệm mới ưu tiên WER, chưa chạy training/validation đầy đủ và chưa thay model demo.
Nguồn A55epoch4; giữ CNN/CTC/BN, chỉ học decoder/refinement. A dùng CE; B thêm hard-word hinge
với trọng số0,138 hiệu chỉnh bằng gradient trên train, margin0,05, tập trung top2 candidate đang xếp sai/sát margin.
Candidate tốt phải ít lỗi đơn vị khoảng trắng hơn; nhãn train cho phép tối đa1 lỗi ký tự thêm.
Loss chỉ lấy trung bình trên ảnh có cặp cần sửa, tránh pha loãng bởi các cặp đã đúng.

Probe8 ảnh train khó sau48update thử: source16worderrors, CE12, focused11; đây là kết quả học trên chính
mẫu được chọn, không phải bằng chứng cải thiện validation. Cache P1 của57 được kiểm hash và tái sử dụng read-only,
không sinh lại N-best. Hai nhánh2epoch/2.218update, cùng source/cache/order/RNG; đánh giá P0 cố định ởepoch2.
WER là tiêu chí chính: B giảm ít nhất0,3 điểm phần trăm soA, CI theo dòng/người viết có cận trên<0;
CER không tăng quá0,1 điểm phần trăm soA và vẫn<10%. Mục tiêu tuyệt đối WER≤25,9706%, CER≤9,0695%.
Đây là tiêu chí đăng ký cho58, không sửa tiêu chí57 hồi tố. Không dùng test hoặc tự chọn epoch/policy/promote.

QA:4 unit tests đạt; notebook train/validation bản sao chạy thành công, có progress/ETA, bảng CER/WER,
ảnh/nhãn/dự đoán và CSV. Resume sai khác model tối đa1,483e-6, RNG A/B khớp, CNN/CTC và cache57 không đổi.
GPU peak trong tiền kiểm khoảng842MiB; không suy ra peak hoặc độ chính xác của fullrun từ QA nhỏ.
Biên nhận: `runs/notebook58_validation_20261123/delivery_verification.json`.
Thiết kế: `runs/focused_word_training_plan_20261123/next_experiment_spec.json`.

Cách chạy: đóng kernel cũ; giữ `QA_MODE=False`, `MAX_NEW_UPDATES=0`, RUN_DIR mặc định.
Bật `RUN_TRAINING=True`, `RUN_VALIDATION=False`, Run All; khi cảA/B xong, tắt training,
bật `RUN_VALIDATION=True`, Run All lần nữa. Runner hỗ trợ resume và thanh tiến trình.
Validation vẫn là tập lịch sử dùng nhiều lần, chưa có dữ liệu người viết độc lập mới.

## 38. Notebook58–59 — Audit WER và cải tiến ngôn ngữ (23/11/2026)


Notebook58 đã hoàn tất2epoch/2.218update mỗi nhánh và validation1.229dòng.
A58CER8,9671%/WER26,0845%; B58CER8,9636%/cùngWER26,0845%. B giảm3charerrors soA nhưng tăng7deletions/1digiterror;
CI chứa0, không qua gate. Cache/labels/checkpoints/actualorder/RNG/frozenCTC/metrics/CI đã kiểm toán.
Loss ranking củaB giảm nhưng không chuyển thành giảmWER; không tiếp tục tăng epoch với cùng recipe chỉ dựa vào loss.
Mục notebook58 trước đó mô tả lúc bàn giao, đã được kết quả này thay thế.

**Cải tiến59 đã đo được:** giữ checkpointA55epoch4 và candidateP0, thêm0,5 điểm bigram chỉ học từ4.433 nhãntrain.
Weight0,5 chọn từ gridtrain64 {0;0,1;0,3;0,5}, khóa trước khi xem validation59.
Probe ngôn ngữ có5fold theo người viết và loại toàn bộ câu tham chiếu study khỏi văn bản học;
neuralmodel vẫn từng học các ảnhtrain64, nên probe không phải độ chính xác OCR trên holdout mới.

| Cấu hình | CER % | WER % | Lỗi ký tự | Lỗi đơn vị |
|---|---:|---:|---:|---:|
| A55 full |9,1163|25,9706|7640|5017|
| A55 lite P0 |8,9695|26,1311|7517|5048|
| B58 focused |8,9636|26,0845|7512|5039|
| A55 P0 + trainLM59 |**8,6175**|**24,6195**|7222|4756|

59 giảm292lỗi đơn vị/295lỗi ký tự so nguồnP0; exactline103→152; digit202→198, deletion1616→1587.
CI95 ΔWER theo người viết[-1,7571;-1,2734] điểm phần trăm; theo dòng[-1,6948;-1,3330].
262dòng tốt hơn/5dòng xấu hơn về WER,54dòng đổi dự đoán nhưng cùngworderrors. Qua toàn bộ qualityguards đã khóa.
Đây là **replay đủ1.229dòng trên score thị giác đã lưu**, không phải inferenceGPU mới toàn bộ tập;
đã kiểm chính xác **1.229**dự đoán/metrics/CI và tái lập GPU3ảnh cố định[0,1,63].
Chưa benchmark end-to-end đầy đủ; không suy ra tốc độ demo từ thời gianCPU cộng điểmLM.
Đây vẫn là validation lịch sử dùng nhiều lần, không phải test độc lập; không tự deploy/promote.

CheckpointA55 không đổi: `runs/visual_decoder_adaptation_ab_20261122/A/epoch_04.pt`,
SHA256 `f805deb6917c18c5813059f82af5f106cf47e2834c9d7e1eb981bd120c0eb732`.
Để tái lập59 phải nạp thêm `runs/locked_train_lm_20261123/text_lm.json`
(SHA256`419f014273c55e85b37e5bdbf8a305c5f5cd908af8aab6e843bacd40559e8d59`)
và dùng `scripts.locked_train_lm_inference.decode_with_train_lm`; chỉ nạp checkpoint thì không có số liệu59.
Mô hình ngôn ngữ chỉ chấm điểm các candidate thị giác; không nhận nhãn/độ dài đúng khi inference.
Manifest: `runs/locked_train_lm_20261123/candidate_manifest.json`.

**Điểm yếu còn lại:** sau59,4.377lỗi thay thế đơn vị,242xóa/137chèn;2.654thay thế chỉ lệch1ký tự.
Ở mức ký tự còn966lỗi dấu,495khoảng trắng,420dấu câu,297hoa/thường theo một alignment cố định.
Hai người viếtid_0141/id_0114 chiếm138/1.229ảnh nhưng1.254/4.756worderrors; WER60,9986%/54,6543%.
Không được bỏ những người viết này khỏi validation để báo cáo điểm tốt hơn.
Ngắn<40ký tự WER31,3492%, so23,9921% ở40–79ký tự; không thể quy plateau chỉ do dòng dài/EOS.
P0oracleWER23,7343% (chẩn đoán theo nhãn, không phải policy đạt được) cho thấy ranking có trần và cần cải thiện coverage/thị giác.

Tiếp theo60 mới là thiết kế prospective: giữLM0,5, bổ sung≤24candidate sửa1đơn vị chữ, editdistance1,
giữ số/case/punctuation/spacing và luôn giữpoolgốc; exactCTC+Transformer chấm lại. Lexicon chỉ từtrain.
Train64 factorial: gốc60worderrors; LMonly48; mở rộngvisualonly59; mở rộng+LM45; wordoracle41→37.
Chưa chạyfullvalidation60. Phải so60 với59 đã mạnh hơn, không chỉ so baseline cũ; cần QA/resume và benchmark độ trễ.
Hướng thị giác/chuẩn hóa hình học/người viết khó cần train-only diagnosis riêng, chưa kết luận deskew là nguyên nhân/cách sửa đã chứng minh.
Tài liệu tham khảo phương pháp: [Word Beam Search](https://repositum.tuwien.at/handle/20.500.12708/924),
[TorchAudio CTC decoder với lexicon/LM](https://docs.pytorch.org/audio/2.8/tutorials/asr_inference_with_ctc_decoder_tutorial.html).
59 là bigram reranking trênP0, không phải triển khai nguyên xi Word Beam Search.

Notebook: [59_Locked_Train_LM_Rescoring.ipynb](notebooks/59_Locked_Train_LM_Rescoring.ipynb).
Chỉ cầnRunAll xem kết quả/ảnh/CSV; **không cầntraining**. `RUN_REPLAY=True` tùy chọn replaychỉđọc cấu hình cố định,
cóprogress, không ghi đè các biên nhận. Notebook copy đã chạy vàkernelđãđóng.
Evidence: `runs/focused_word_review_20261123/verified_analysis.json`,
`runs/focused_word_weaknesses_20261123/analysis.json`,
`runs/train_lexicon_probe_20261123/diagnostic.json`, `factorial_analysis.json` trong cùngthưmục,
`runs/locked_train_lm_20261123/{comparison,verification,residual_analysis}.json`,
`runs/notebook59_validation_final_20261123/validation.json`,
`runs/lexicon_expansion_plan_20261123/next_experiment_spec.json`.

## 39. Notebook60 — Candidate từ vốn từ train (23/11/2026)


Đã triển khai thiết kế 60 và chạy đủ 1.229 ảnh validation, không training hoặc thay checkpoint A55.
Giữ LM 0,5 và P0; thêm tối đa 24 candidate từ vốn từ train có tần suất ít nhất 2, chỉ sửa một đơn vị chữ với edit distance 1.
Giữ chữ hoa/thường, số, dấu câu, khoảng trắng và toàn bộ pool gốc. Candidate mới được chấm bằng exact CTC và Transformer trên GPU.
Không dùng nhãn hoặc độ dài tham chiếu để sinh hay chọn candidate.

| Cấu hình | CER % | WER % | Lỗi ký tự | Lỗi đơn vị | Dòng đúng hoàn toàn |
|---|---:|---:|---:|---:|---:|
| Baseline 59 |8.6175|24.6195|7222|4756|152|
| Mở rộng 60 |8.1450|22.6162|6826|4369|182|

Qua toàn bộ tiêu chí chất lượng và độ trễ đã khóa; đây là ứng viên giải mã mới, chưa tự triển khai demo.
Thay đổi 729 dòng; 425 dòng tốt hơn và 36 dòng xấu hơn về WER.
Tổng 28024 candidate mới, 729 dòng chọn candidate bổ sung.
CI95 ΔWER theo người viết: [-2.2840579103010015, -1.7178213513763068]; theo dòng: [-2.1815940228625084, -1.8096402370566949].
Lỗi xóa ký tự 59→60: 1587→1504; lỗi chữ số: 198→196.

Tiền kiểm resume cho điểm và dự đoán trùng hoàn toàn. Benchmark 16 ảnh train, bỏ 2 cặp warmup, đổi thứ tự 59/60:
tỷ lệ thời gian 60/59=1.2698; đạt giới hạn 1,5: True.
Đây là thời gian sinh P0 và chấm điểm hoàn chỉnh, không gồm đọc file hay khởi tạo model; chưa phải SLA web.
Bản sao notebook chạy thành công; kiểm toán metrics, CI và ràng buộc proposal đủ 1.229 dòng, tái lập GPU ở [0,1,63].
Toàn bộ parameter/buffer checkpoint không đổi; artifact 59 giữ nguyên hash. Không đọc test hoặc tự chọn làm model demo.
Đánh giá dùng cache P0 cũ cùng candidate bổ sung được chấm mới; không phải sinh P0 mới cho toàn bộ 1.229 ảnh.

Oracle chẩn đoán sau mở rộng: WER 21.0115%,
CER 7.5770%; hai oracle có thể chọn candidate khác nhau,
không phải số đạt được của một policy. Lỗi còn lại: {'S': 3986, 'S_edit_distance_1': 2290, 'S_edit_distance_2plus': 1696, 'D': 243, 'I': 140}.
Candidate cục bộ không thể sửa được cả dòng sai nặng. Nhóm người viết khó vẫn cần chẩn đoán thị giác/hình học trên train;
không bỏ khỏi validation hoặc kết luận deskew hiệu quả chỉ vì nhìn một ảnh. Không chọn lại LM/budget theo validation này.

Notebook [60_Lexicon_Candidate_Expansion.ipynb](notebooks/60_Lexicon_Candidate_Expansion.ipynb):
Run All xem kết quả, ảnh và CSV, không cần training. RUN_EVALUATION=True khi cần tiếp tục/replay run đã khóa;
MAX_NEW_IMAGES=0 là toàn bộ phần còn lại, có progress, ETA và resume từng ảnh.
Evidence: `runs/lexicon_expansion_20261123/{protocol,comparison,verification,residual_analysis}.json`,
`prediction_comparison.csv` trong cùng thư mục;
`runs/notebook60_preflight_20261123/preflight.json`, `runs/notebook60_validation_20261123/validation.json`.
Số liệu vẫn là validation lịch sử, chưa có test độc lập hoặc người viết mới.

## 40. Notebook61 — Tìm kiếm hai bước (23/11/2026)


Đã chạy đủ 1.229 ảnh cho tìm kiếm hai bước, so với cấu hình 60. Checkpoint A55 và LM 0,5 giữ nguyên.
Bước đầu giữ toàn bộ pool P0 và tối đa 24 candidate của 60. Bước hai mở rộng một nhánh tốt nhất,
thêm tối đa 12 candidate; tối đa hai đơn vị khác nhau được sửa, mỗi đơn vị lệch một ký tự so root P0.
Giữ số, chữ hoa/thường, dấu câu, khoảng trắng; không sửa hai ký tự trong cùng đơn vị.
Mọi candidate mới được exact CTC và Transformer chấm lại, không nhận nhãn hoặc độ dài đúng khi inference.

Train64 với vốn từ chia theo 5 fold người viết: baseline 45 lỗi đơn vị/70 lỗi ký tự; G1 và G2 đều 41/66.
G1 chỉ sinh 96 candidate mới so với 1.264 của G2, nên khóa G1 trước validation. Neural checkpoint từng học các ảnh train64;
đây không phải độ chính xác OCR trên holdout độc lập. Không chọn lại weight, số bước hoặc nhánh trên validation.

| Cấu hình | CER % | WER % | Lỗi ký tự | Lỗi đơn vị | Dòng đúng hoàn toàn |
|---|---:|---:|---:|---:|---:|
| Baseline 60 |8.1450|22.6162|6826|4369|182|
| Hai bước 61 |7.7727|20.9701|6514|4051|200|

Đạt toàn bộ tiêu chí chất lượng và độ trễ đã khóa. Thay đổi 491 dòng; WER tốt hơn ở 323 dòng,
xấu hơn ở 6 dòng. Lỗi xóa ký tự 1504→1468, lỗi chữ số 196→196.
Phân tích đường dự đoán: cả 491 candidate vòng hai được chọn đều đổi hai đơn vị so root P0;
đây là thống kê mô tả, không phải một thí nghiệm phản thực để chứng minh nguyên nhân.
CI95 ΔWER theo người viết [-1.9589605626708944, -1.3276054828678152]; theo dòng [-1.8044806952705914, -1.4895874119645514].
Benchmark riêng 16 ảnh train, bỏ 2 cặp warmup và đổi thứ tự: thời gian 61/60=1.0973,
đạt giới hạn 1,5×: True. Bao gồm sinh P0 và hai bước chấm điểm, không gồm khởi tạo/đọc file;
không phải cam kết độ trễ web. Resume tái lập chính xác; bản sao notebook đã chạy thành công.

Đánh giá tái sử dụng pool P0 và candidate 60 đã lưu, còn candidate vòng hai được chấm mới bằng GPU.
Audit đủ 1.229 dòng, CI, nhãn cache/ràng buộc và tái lập GPU; toàn bộ parameter/buffer checkpoint không đổi.
Oracle chẩn đoán WER 19.2567%,
CER 7.1379% có thể chọn candidate khác nhau, không phải điểm của một policy đạt được.
Không đọc test, không tự thay demo. Validation vẫn là tập lịch sử dùng nhiều lần.

Notebook [61_Iterative_Lexicon_Search.ipynb](notebooks/61_Iterative_Lexicon_Search.ipynb): Run All xem kết quả/ảnh/CSV,
không cần training. RUN_EVALUATION=True nếu muốn tiếp tục hoặc kiểm tra lại run; MAX_NEW_IMAGES=0 là phần còn lại,
có progress/ETA/resume theo ảnh. Recipe: `runs/iterative_lexicon_20261123/inference_recipe.json`.
Không thể chỉ nạp checkpoint rồi kỳ vọng số liệu 61: phải dùng đúng LM, lexicon train và hàm decode_iterative với G1.

Evidence: `runs/iterative_lexicon_probe_20261123/diagnostic.json`,
`runs/iterative_lexicon_plan_20261123/next_experiment_spec.json`,
`runs/iterative_lexicon_20261123/{protocol,comparison,verification,residual_analysis}.json`,
`prediction_comparison.csv` trong cùng thư mục;
`runs/iterative_lexicon_20261123/edit_attribution.json`;
`runs/notebook61_preflight_20261123/preflight.json`, `runs/notebook61_validation_20261123/validation.json`.

## 41. Notebook62 — LM phân biệt hoa/thường (24/11/2026)


Đã kiểm tra ba hướng chỉ trên train64 trước khi chọn 62:

- Tăng độ sâu lên 3/4: WER giữ 41 lỗi, bản 4 tăng lỗi ký tự 66→67; không chạy validation.
- Sửa hai ký tự trong một đơn vị: WER giữ 41, lỗi ký tự 66→68; không chạy validation.
- Dạng viết hoa/dấu câu và ranh giới: WER 41→42, lỗi ký tự 66→68; không chạy validation riêng.

LM59/61 chuyển chữ về thường nên không trực tiếp phân biệt các dạng hoa/thường của cùng chữ.
62 kết hợp điểm LM phân biệt hoa/thường với LM casefold theo tỷ lệ 50/50, giữ tổng trọng số 0,5 và scorer CTC 0,5/length 0,8.
Giữ toàn bộ candidate 61; thêm tối đa 24 dạng từ train có cùng chuỗi chữ cái sau casefold, tần suất ít nhất 2.
Không đổi chữ số hoặc mở rộng ranh giới trong cấu hình cuối. Candidate mới được chấm exact CTC và Transformer.
Train64 chia 5 fold theo người viết và loại các câu study khỏi văn bản học: C25 không tốt hơn; C50 giảm 41→40 lỗi đơn vị,
giữ 66 lỗi ký tự, 32 lỗi xóa ký tự, 6 lỗi chữ số. Đây là tín hiệu yếu trên ảnh model từng học, không phải OCR holdout độc lập.
Khóa C50 trước khi đánh giá validation, không chọn lại tỷ lệ sau khi xem kết quả.

| Cấu hình | CER % | WER % | Lỗi ký tự | Lỗi đơn vị | Dòng đúng hoàn toàn |
|---|---:|---:|---:|---:|---:|
| Baseline61 |7.7727|20.9701|6514|4051|200|
| C50 + surface62 |7.6629|20.4783|6422|3956|211|

Không đạt toàn bộ tiêu chí đã đăng ký; giữ bước 61 làm cấu hình ổn định. WER tốt hơn ở 122 dòng, xấu hơn ở 27 dòng;
thay đổi 199 dự đoán. Lỗi xóa ký tự 1468→1471; lỗi chữ số 196→195.
CI95 ΔWER theo người viết: [-0.6845579962929413, -0.3183283390386478]; theo dòng: [-0.6038843950117965, -0.3710650644027024].
Benchmark 16 ảnh train, bỏ 2 cặp warmup và đổi thứ tự: thời gian 62/61=1.1538;
đạt giới hạn 1,5×: True. Đo cả pipeline mới, không gồm đọc file/khởi tạo; chưa phải SLA web.

Audit đủ 1.229 dòng: metrics/CI, candidate đúng nguồn, lưu/nạp case LM giữ nguyên điểm, tái lập GPU ở [0,1,63].
Toàn bộ parameter/buffer checkpoint A55 không đổi và artifact 61 giữ nguyên hash. Resume cho kết quả khớp;
bản sao notebook đã chạy qua bảng CER/WER và ảnh dự đoán. Không đọc test hoặc tự triển khai demo.
Đánh giá dùng candidate P0/60/61 đã lưu và candidate surface mới chấm GPU; không sinh lại toàn bộ P0 cho 1.229 ảnh.
Đây vẫn là validation lịch sử dùng nhiều lần. Các khoảng tin cậy không biến tập này thành test mới.

Notebook [62_Case_Aware_LM_Surface.ipynb](notebooks/62_Case_Aware_LM_Surface.ipynb): Run All xem kết quả/ảnh/CSV,
không cần training. RUN_EVALUATION=True nếu cần tiếp tục/replay run đã khóa; MAX_NEW_IMAGES=0 nghĩa là phần còn lại;
có progress/ETA/resume từng ảnh. Nạp checkpoint riêng không tái lập 62: phải có hai LM, lexicon và scorer C50.
Recipe: `runs/case_surface_20261124/inference_recipe.json`.

Chẩn đoán lỗi xóa: tăng ròng 6 chữ cái và 1 chữ số, giảm 4 dấu câu, khoảng trắng không đổi.
Chỉ candidate mới bị ràng buộc giữ nguyên chữ; việc chấm lại toàn bộ pool cũ vẫn có thể đổi nội dung chữ.
Hướng 63 đã lưu thiết kế bảo toàn toàn bộ chuỗi chữ sau casefold và các token số của dự đoán baseline61,
giữ C50 cố định, tiền kiểm trên train trước. Chưa chạy validation63 hoặc dùng nhãn để chọn đầu ra theo từng dòng.

Evidence: `runs/deep_lexicon_probe_20261124/diagnostic.json`, `runs/two_char_lexicon_probe_20261124/diagnostic.json`,
`runs/surface_boundary_probe_20261124/diagnostic.json`, `runs/case_sensitive_probe_20261124/diagnostic.json`,
`runs/case_surface_plan_20261124/next_experiment_spec.json`,
`runs/case_surface_20261124/{protocol,comparison,verification,residual_analysis}.json`,
`prediction_comparison.csv` trong cùng thư mục;
`runs/case_surface_20261124/deletion_analysis.json`,
`runs/case_content_guard_plan_20261124/next_experiment_spec.json`;
`runs/notebook62_preflight_20261124/preflight.json`, `runs/notebook62_validation_20261124/validation.json`.

## 42. Notebook63 — Nghiên cứu mục tiêu WER dưới15% (24/11/2026)


Mục tiêu người dùng: WER validation dưới15%. Chưa đạt và chưa có số validation mới trong lượt nghiên cứu này.
Ổn định61 vẫnCER7,7727%/WER20,9701%; 62quan sát7,6629%/20,4783% nhưng không qua guardxóa ký tự.
Với19.318đơn vị tham chiếu, WER<15% cần≤2.897lỗi: giảm1.154so61 hoặc1.059so62.
Pool62oracle3.510lỗi/WER18,1696%: chỉ xếp hạng lại pool này không thể xuống15%; cần giảm ít nhất613lỗi ngay cả sooracle.
Oracle chỉ dùng để chẩn đoán, không phải policy hoặc điểm model đạt được.

Đã triển khai char4gram casefold chỉ học train để ưu tiên prefix trong beamCTC, logdensityratio so unigram,
clip[-4,4], bỏ prior ở ký tự số; exactCTC+Transformer chấm lại sau sinhcandidate. Alpha0 khớpdecoder cũ;
bruteforce xác suấtCTC/ký tựlặp và prior số đã kiểm thử. Không thay DenseNet/Transformer.
Tài liệu nền tảng: [CTC beam vớiLM](https://docs.pytorch.org/audio/2.8/tutorials/asr_inference_with_ctc_decoder_tutorial.html),
[Word Beam Search](https://repositum.tuwien.at/handle/20.500.12708/924).
Prototype ởđây là charngramdensityratio, không phải triển khai nguyênxi lexiconWBS trongpaper.

Pilot16ảnhtrain chỉ còn1worderror từbaseline,15ảnh đúng hoàn toàn; L15/L30 không qua gate, không chạy nhánh48ảnh xác nhận.
Chẩn đoán riêng17ảnhtrain có lỗi baseline: B32control41worderrors/oracle32; L30còn40worderrors/oracle26,
nhưng D32→34 nên không qua gate. Đây là tập được chọn theo lỗi, không phải holdout hay đạt mục tiêu15% trênvalidation.
Không mở validation mới để chọnalpha. Toàn bộ dữ liệuđược dùng trong pilot làtrain; nguồnneural từng học các ảnhnày.

Đối chiếu4.433dòngtrain vớiWordInkML cùngnguồn/ID:3.682chỉ khác hoa/thường/dấu câu/khoảng trắng;
345khác chuỗi chữ,3khác chữ số,399khớp cảtext vàtrace,4textkhớp nhưngtracekhác.
Không diễn giải toàn bộbấtđồng4.030nhãn lànhãnsai: định dạngLine/Word vốnkhác nhau.
17PNG nghi vấn tái tạo đúng từngpixel từLineInkML; chưa thấy lỗi chuyểnảnhtrongcácmẫuđó.
Ví dụtrain2280: nhãnLinecó“lên” nhưngWordnốilạibắtđầu“đỡ”; train1900nhãnLinecó“đất” nhưngWordnốilạikhôngcótừnày.
Đây là cờ rà soát, không phải bằng chứngWord luônđúng hoặc một ước lượngerrorfloor của validation.
Không sửa nhãn, ảnh, split hay checkpoint gốc, không bỏngườiviếtkhókhỏivalidation.

Notebook [63_WER15_Data_And_Visual_Research.ipynb](notebooks/63_WER15_Data_And_Visual_Research.ipynb)
tổng hợp sốliệu,ảnh/nhãnLine–Word/dựđoán vàone-updateGPUsmoke. Không dùngWERtrainnhỏhơn15% đểcôngbốđạt mụctiêu.
Evidence: `runs/wer15_target_analysis_20261124/analysis.json`,
`runs/lm_guided_ctc_research_20261124/pilot/diagnostic.json`,
`runs/lm_guided_ctc_hard_train_20261124/hard/diagnostic.json`,
`runs/train_line_word_audit_20261124/{analysis,classification}.json`,
`runs/consensus_visual_preflight_v2_20261124/preflight.json`, `runs/notebook63_delivery_20261124/validation.json`.

## 43. Notebook64 — Confidence và segment CTC A/B (24/11/2026)


Đã triển khai notebook [64_Consensus_Segment_CTC_AB.ipynb](notebooks/64_Consensus_Segment_CTC_AB.ipynb),
runner `scripts/train_consensus_segment_ab.py` và core `scripts/consensus_segment_training.py`.
Đây là hướng fine-tuning thị giác để tăng chất lượng đọc và độ bao phủ candidate; chưa cófulltraining64 hoặc kết quả đạt15%.

NguồnA55epoch4 khôngđổi. Học DenseNetbackbone/CTCcontext/head; khóa Transformerdecoder/visualrefinement/BNstats.
Hai nhánh cùng4.433ảnh/cùngđoạntrain/cùngorder/RNG/sốupdate; không xóa dòng hoặc sửa nhãn.
A:mọinhãndòngweight1. B:348dòng cócờchuỗichữ/sốbấtđồngLine–Wordweight0,25,cònlại1.
Đây làheuristicđộtincậy, khôngphải nhãnWordđượccôngnhậnchínhxác hơn.
Hai nhánh cùngCTCsupervisiontrênsegmentcùngfiletrain,từ50.826segmentđãsẵncó;
2epoch chọn8.153ảnhsegmentduynhất,manifestcốđịnh tại `runs/wer15_training_design_20261124`.
Loss:0,5CTCdòngchuẩnhóatheokýtự+0,5CTCsegment+0,05KLframeCTC giữphânbốnguồn;
nhánhBchỉnhtrọngsốchỉởCTCdòng, mẫu sốgroup khôngrenormalize theo confidence.
Teacher tạo với no_grad, không dùng inference tensor trongautograd; Adamstatesthật đãquaQA.

2epoch/2.218update/nhánh,FP32,accum4,clip1,warmup100/cosinefloor0,05;
LRbackbone1e-5/context2e-5/head1e-5,AdamWdecay1e-4. Đánhgiá cốđịnhepoch2 bằngpipeline61 chạy mới cho từngmodel;
không táisửdụngopticalscorecũvìbackbone/CTCđãhọc. KhôngtuningLM/epochtheovalidation.
PrimarygateBvsA:WERgiảm≥0,5pp,CIupper<0,CERtăng≤0,1pp,D/digitkhôngxấu;
WER<15%đượcbáoriênglàmgoal,cóthểkhôngđạt. Sourceđãhọctrainnênđâylàadaptationstudy,khôngphảipretrainingđộclập.

QA9dòng/2epoch cósingletonflagged đãqua: resume modelmaxdelta 1.49e-08;
optimizerclose/order/segments/RNG khớp;decoder/refinement/BN giữnguyênexact.
PeakGPUQA318.4MiB; khôngsuyrađộchínhxác hoặcpeakfullrun từQA.
Đã chạy2bảnsaonotebooktrain/validation,kernelđãđóng, cóloss/progress/bảng/ảnh/CSV.
Đãkiểm2tiếntrìnhPythonmớiresume4+2update,trùngcontinuous6;
táilậpdựđoánQAthậtbằngGPUvàkhóaprotocolmain, mainchưacólatest.pt.
Biênnhận: `runs/notebook64_validation_20261124/delivery_verification.json`.

Cáchchạy: đóngkernelGPUcũ,giữQA_MODE=False/MAX_NEW_UPDATES=0/RUN_DIRmặcđịnh.
RUN_TRAINING=True,RUN_VALIDATION=False,RunAll; cảA/Bdone thìtắttrain,bậtvalidation,RunAlllầnnữa.
Cócheckpoint/resume20update/cuốiepoch,progress/ETA,lỗiký tự/đơnvị/CI/guard vàCSV.
Khôngtựtriểnkhaimodeldemo hoặcđọctest. Validationvẫnlàtậplịchsử.
Evidence: `runs/wer15_training_design_20261124/{train_confidence.csv,segment_pairs.json,next_experiment_spec.json}`,
`runs/notebook64_preflight_20261124/preflight.json`, `runs/notebook64_validation_20261124/validation.json`,
`runs/consensus_segment_ctc_ab_20261124/protocol.json`.

## 44. Notebook64 — Hoàn tất, không cải thiện (24/11/2026)


64 đã hoàn tất hai nhánh 2 epoch/2.218 update và 1.229 dòng validation. Kiểm toán source/hash/checkpoint,
order/segment/RNG, frozen decoder/refinement/BN, loss, metrics và CI đều qua. Kết quả không cải thiện:

| Cấu hình | CER % | WER % | Lỗi ký tự | Lỗi đơn vị | D | Digit |
|---|---:|---:|---:|---:|---:|---:|
| 61 ổn định |7,7727|20,9701|6514|4051|1468|196|
| A64 |8,0591|21,6482|6754|4182|1628|234|
| B64 |8,0662|21,6482|6760|4182|1634|229|

B không giảm WER so A, tăng6charerrors và6deletions; CI A/B chứa0, không qua primarygate.
So61, cảhai thêm131worderrors. CI95ΔWER theo người viết A:[0,1948;1,1822], B:[0,2069;1,1748]pp.
Giữ61 làm cấu hình ổn định;62 vẫn là thử nghiệmWER20,4783% chưa qua guardD. Chưa đạtWER<15%.
Không tự thay modeldemo và giữ lịch sử/checkpoints64 để tái lập, không chọn lại epoch bằngvalidation.

CTCgreedy cũng kém hơn: sourceA55CER9,5769%/WER28,3777%; A64=9,8298%/28,8332%; B64=9,8322%/28,8229%.
Pool oracleWER của64A/B=19,9296%/19,9658%, kém19,2567%của61; không quy lỗi chỉ cho reranking.
Train64 TFcharaccuracy nguồn88,8352→A87,9604/B87,9144%; CE/token0,38933→0,41075/0,41315.
Bộ nhớ Transformer thay đổi tương đốiL2≈8,30%/8,52% dù decoder bịkhóa.
Blankprob trungbìnhkhôngtăng (0,47624→0,47603/0,47596); không có bằng chứng cho giải thích đơn giản “blankprior tăng”.
Các thay đổi này mô tả sự suy giảm cảoptical vàattention; chưa tách riêng nguyênnhân segment-domain, loss hayencoderdrift.
Giảm trọngsốnhãn bấtđồng chưa chứng minh lợiích trong recipe64, không có nghĩa mọi cờnhãn đều vôích hoặcđãbiếtnguồnnàođúng.

Audit: `runs/consensus_segment_review_20261124/verified_analysis.json`.
Chẩn đoán train-only, không inference validation mới: `runs/consensus_visual_transfer_20261124/diagnostic.json`.

## 45. Notebook65 — Joint line alignment A/B (24/11/2026)


Đã triển khai [65_Joint_Line_Alignment_AB.ipynb](notebooks/65_Joint_Line_Alignment_AB.ipynb),
runner `scripts/train_joint_line_ab.py` và core `scripts/joint_line_training.py`.
Nguồn quay lại A55epoch4, không tiếp tục weights64. DenseNet–Transformer vẫn là hai thành phần chính.
Hai nhánh cùng4.433ảnh dòng, cùngorder/RNG/2epoch; không dùngsegment hoặcconfidenceweight.
A học Transformerdecoder/refinement, encoder/CTC nguồn giữnguyên.
B thêmgradientbackbone/CTCcontext/head vớiLR1e−6; decoder5e−5/refinement1e−4cảhai.
Loss chung EOS3CE+0,1CTCdòng/char+1,0KLframeCTC tớiA55đóngbăng. CTC/KL ởA làhằng số đối vớithamsốđượchọc.
Encoderbackbone ởevalcảhai (B vẫn nhậngradient), BNstatsgiữsource; decoder/refinement/contextmodekhớpđểkiểmsoátRNG.
HệsốKLmới làthiếtkếprospective, không sửa gate64hồitố; pilot trêntrain, không chọn theo65validation.

Pilot32update/arm,32ảnhconsensus train: TFCEnguồn0,3499→A0,2535/B0,2486;
TFaccuracy89,7099→92,4751/92,6564%; CTCgiữ27charerrors/24worderrors.
Đây là học trên chính32ảnh vàsourceđãtừnghọcchúng; chỉ là tiềnkiểm thíchnghi, không chứng minhWER15% hoặcgeneralization.
Nguồn gốc phương pháp multiobjectiveCTC/attention: [Kim–Hori–Watanabe](https://arxiv.org/abs/1609.06773).
Bài báo gốc làASR; recipe65 là thửnghiệm HTRriêng, không chuyển sốliệuCER của paper sangdựán.

Fullrun đăng ký2epoch/2.218update/arm; warmup100/cosinefloor0,05,FP32/accum4/clip1/AdamWdecay1e−4.
Primaryepoch2, đánhgiá opticalpaths và pipeline61 mới trênmodelmới. Khôngtáisửdụng scoreoptical cũ.
PrimarygateBvsA: WERgiảm≥0,3pp,CIline/writerupper<0,CERtăng≤0,1pp,D/digitkhôngxấu;
WER<15% làgoal riêng phải đo, không camkếtđạtnhờmộtlượttraining.

QA9dòng/2epoch cósingleton qua train/resume/optimizer/RNG/state khóa vàvalidationcache.
Modelresume maxdelta=1.31e-06; peakGPUQA389.6MiB.
Đã chạyhai bảnsaonotebooktrain/validation, cóprogress/loss/ảnh/CSV, đóngkerneltrướcGPUcheck;
kiểmresume4+2ởhaitiếntrìnhPythonmới so continuous6, táilậpdựđoánQA vàregistermain.
Fulltraining65chưabắtđầu, chưa có sốCER/WERfull65. Khôngđọctest/khôngpromote.
Biênnhận: `runs/notebook65_validation_20261124/delivery_verification.json`.

Cáchchạy: đóngkernelGPUcũ, giữQA_MODE=False/MAX_NEW_UPDATES=0/RUN_DIRmặcđịnh.
RUN_TRAINING=True,RUN_VALIDATION=False,RunAll; cảA/Bdone thìtắttrain,bậtvalidation,RunAlllầnnữa.
Checkpoint/resume20update/cuốiepoch,progress/ETA,lossCE/CTC/KL,bảngCER/WER/CI/guard,target15%,ảnhvàCSV.
Source/checkpoints/ảnh/nhãn61–64giữnguyên; validation vẫn là tập lịch sử.

Evidence: `runs/joint_line_alignment_probe_20261124/diagnostic.json`,
`runs/joint_line_alignment_plan_20261124/next_experiment_spec.json`,
`runs/notebook65_preflight_20261124/preflight.json`, `runs/notebook65_validation_20261124/validation.json`,
`runs/joint_line_alignment_ab_20261124/protocol.json`.

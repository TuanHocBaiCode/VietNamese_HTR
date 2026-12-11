# Kiểm toán DenseNet–Transformer cho VNOnDB

Cập nhật notebook37: [hai nguồn ứng viên đã qua confirmation](Candidate_Union_Results_20261110.md),
CER36,1512%→30,8179% và WER61,5256%→59,2449% trên cùng988 dòng/28 writer,
weight0,5 khóa từ development.28/28 writer cải thiện CER; đây vẫn là validation lịch sử, chưa phải test độc lập mới.

Cập nhật10/11/2026: [notebook36 đã hoàn tất và được kiểm chứng](CTC_Guided_Alignment_AB_Results_20261110.md).
Joint CER A36,8625%→B36,5177%; B chưa đạt gate1pp. Đối chứng CTC greedy B có CER30,3224%
nhưng WER75,5461% và nhiều deletion hơn; hướng tiếp theo là thí nghiệm nguồn ứng viên CTC/attention,
không tự chuyển sang CTC-only hoặc tăng alignment loss.

Cập nhật09/11/2026: [notebook35 đã hoàn tất và được xác minh](Prefix_Recovery_AB_Results_20261109.md).
Validation joint CER nguồn39,2347% → A sạch37,8601%; B tiền tố lỗi37,9114% không vượt A.
Dừng prefix noise, triển khai [thử nghiệm CTC hướng dẫn cross-attention](CTC_Guided_Alignment_AB_Protocol_20261109.md)
ở notebook36; đây là nghiên cứu tiếp theo, chưa có kết quả CER/test độc lập mới.

Cập nhật mới nhất: [kết quả test độc lập đã xác minh](Locked_Test_CTC_Prefix_Results_20261108.md), CER45,1698%→37,5077% trên cùng1.634 dòng/60 writer với checkpoint và cấu hình đã khóa. Báo cáo kiểm toán bên dưới giữ vai trò lịch sử trước các thí nghiệm tiếp nối.

Ngày thực hiện: 07/11/2026. Phạm vi: repository `D:\KhoaLuanTotNghiep\Vietnamese_OCR_HTR` và prompt người dùng cung cấp.

Tiếp nối kiểm toán: trainer A/B và protocol đã được bổ sung trong [Dense_Memory_AB_Protocol_20261107.md](Dense_Memory_AB_Protocol_20261107.md). Các kết quả dưới đây là snapshot của giai đoạn kiểm toán trước adaptation; xem báo cáo tiếp nối để biết tiến độ/kết quả mới.

Thí nghiệm A/B đã hoàn tất: xem [Dense_Memory_AB_Results_20261107.md](Dense_Memory_AB_Results_20261107.md). Memory128 đạt Greedy CER52,0213% so với đối chứng54,1334%, nhưng chưa đạt guardrail deletion cuối dòng.

Cập nhật hướng decoding: [xác nhận CTC prefix search trên34 writer](CTC_Prefix_Writer_Confirmation_Results_20261107.md) đạt CER37,9422% so với baseline45,9401% trên cùng1.130 dòng, chưa phải independent test. Đây là kết quả tiếp nối, không thay thế số liệu kiểm toán lịch sử bên dưới.

**Kết luận chính:** các chỉ số Greedy và rescoring trong prompt được tính lại đúng từ văn bản dự đoán. Checkpoint tốt nhất được nhận diện bằng hash và tái tạo đúng ba dự đoán lưu trước đây. Chưa xác định được một bug trong pipeline checkpoint tốt nhất đủ sức giải thích CER cao. Có bằng chứng về giới hạn tập ứng viên và một phép nén ngang mất thông tin; mức đóng góp nhân quả của biểu diễn, alignment và exposure bias vẫn phải đo riêng.

Đã triển khai một ablation nhỏ giữ DenseNet–Transformer, kiểm tra kỹ thuật và chạy GPU; chưa có bằng chứng cải thiện CER. Không huấn luyện dài, không cập nhật checkpoint, không sửa dữ liệu gốc.

## A. Tổng quan dự án

Hệ thống chuyển ảnh một dòng chữ viết tay tiếng Việt thành chuỗi ký tự. DenseNet trích đặc trưng cục bộ, Transformer Decoder kết hợp ảnh và tiền tố đã sinh, CTC bổ sung mục tiêu căn chỉnh đơn điệu. Dense connectivity là nguyên lý của [DenseNet, Huang et al.](https://arxiv.org/abs/1608.06993); backbone trong repo là cấu hình tùy chỉnh, không phải DenseNet-121 chuẩn để nạp trực tiếp trọng số ImageNet.

Mục tiêu có thể kiểm chứng là giảm corpus CER/WER và tăng Exact Match trên người viết chưa thấy. Loss train và accuracy teacher forcing chỉ hỗ trợ chẩn đoán. “WER” hiện tại tách bằng khoảng trắng: với tiếng Việt đây chủ yếu là lỗi ở đơn vị âm tiết, không phải bộ tách từ vựng tiếng Việt.

README mô tả bản khởi đầu Word → Line → Paragraph và đã lỗi thời so với notebooks 25–33. Trong repository hiện tại, pipeline tốt nhất là Line VNOnDB; chưa thấy một pipeline Paragraph hoàn chỉnh tương đương.

## B. Bản đồ source code

```text
data/raw/                         InkML Word/Line/Paragraph và split chính thức
data/processed/word/              ảnh, TSV, vocab của Word
data/processed/line/              ảnh, TSV, vocab của Line
data/processed/inkml_segments*/   dữ liệu segment cho thí nghiệm lịch sử
source_split_lists/               whitelist nguồn cho segment
src/inkml.py                      nhóm nét, nhãn, tọa độ tuyệt đối, rasterization
src/data.py                       loader/vocab cũ dạng list
src/word_dataset.py               vocab dạng dict, loader Word căn giữa
models/densenet_backbone*.py      backbone V1 và V2
models/transformer_decoder.py     decoder dùng chung
models/positional_encoding.py     sinusoidal 1D và 2D
models/hybrid_model*.py           V1, V2, mask V2C, HeightGate, HeightFusion, refinement
models/ctc_attention_rescoring.py decoder N-best phiên bản NB30
models/ctc_attention_beam_v2.py    length-aware beam + Greedy + exact CTC, NB31
scripts/prepare_*.py              chuẩn bị Word/Line
scripts/train_word.py             entrypoint Word cũ, không phải trainer Line mới nhất
scripts/build_vnondb_inkml_segments.py  tạo segment từ whitelist train
scripts/nb32_error_analysis.py    alignment, S/D/I, deletion runs, bootstrap
scripts/coverage_progress_rerank.py    diagnostic/reranking NB33
notebooks/01…33*.ipynb            training/evaluation Line chủ yếu nằm ở đây
runs/                            checkpoint, history, predictions, cache, manifest
tests/test_research_audit.py      tests mới cho metrics/CTC/memory
reports/                         báo cáo này
```

Bản đồ chi tiết được máy tạo trong `runs/research_audit_20261107_complete/`: `inventory.json` liệt kê file/kích thước; `source_map.json` chứa import, định nghĩa và dòng nguồn; `notebook_map.json` chứa config, execution count, lỗi lưu và trích output cho từng code cell. Đây là dấu vết kiểm toán tĩnh, không có nghĩa mọi cell đã được chạy lại.

Các nhóm notebook:

| Nhóm | Vai trò và trạng thái |
|---|---|
| 01–03 | Khảo sát/chuyển InkML, Word training, khởi tạo Line từ Word |
| 04–07 | Curriculum, EOS weighted CE, DenseNet V2 và CTC |
| 08–11 | Phân tích lỗi, masking, CTC input length, HeightGate |
| 12–19 | Length balancing, bootstrap, deletion/attention/TF và overfit16 |
| 20–22 | Fine-tune, tạo segment, segment→line; có metrics lịch sử cần sửa |
| 23–25 | HeightFusion và Residual Visual Refinement A/B |
| 26–29 | Kiểm toán ảnh/InkML, scratch vs transfer, visual grounding/BN |
| 30–33 | N-best rescoring, length-aware search, S/D/I và coverage/progress |

Có 35 file notebook vì có bản copy NB24 và hai phiên bản NB22. NB22 `Fixed` không có execution count đã lưu; không coi nó là bằng chứng một lượt chạy đã thực hiện. NB01, NB02, NB06 có lỗi trong output lịch sử. Các lỗi này không tự chứng minh bản cuối còn hỏng.

Không có manifest UIT-HWDB trong pipeline Line đang kiểm tra. Các comment “Week 7” chỉ cho biết nguồn sao chép code; không chứng minh toàn bộ lịch sử pretraining của trọng số. Không nhập dữ liệu/vocab từ các dự án UIT nằm ngoài workspace.

## C. Phân tích kiến trúc và dữ liệu

### Đường đi đã xác minh

```text
InkML absolute XY + Tg_Truth
  → rasterize(height=64, pad=6, stroke=2)
  → PNG grayscale nền trắng, nhãn NFC, TSV theo split nguồn
  → resize fit 64×1024 bằng BICUBIC
  → pad trắng bên phải, căn giữa theo chiều cao, tensor [0,1]
  → DenseNet V2
      ├─ mean(height) → Linear → CTC [B,256,279]
      └─ residual refinement → avgpool(width 256→64)
           → 2D sinusoidal PE → flatten hàng trước, cột sau
           → memory [B,256,256]
  → Transformer Decoder nhận SOS + tiền tố
  → logits [B,L,278]
  → Greedy hoặc attention beam + exact CTC rescoring
  → dừng EOS hoặc 180 bước → chuỗi văn bản
```

Notebook 25 và 31 dùng preprocessing khớp nhau. Không được thay bằng `src.word_dataset.resize_pad_grayscale`: hàm đó căn giữa theo chiều ngang, dùng margin và LANCZOS, khác pipeline Line. `src.data.WordDataset` cũng dùng LANCZOS. Dùng sai loader khi đánh giá checkpoint Line là một thay đổi phân phối đầu vào.

### Tensor shapes

| Tầng | Shape với ảnh 64×1024 |
|---|---|
| Input | `[B,1,64,1024]` |
| Stem stride2 + maxpool2 | `[B,48,16,256]` |
| DenseBlock1, 4 lớp, growth96 | `[B,432,16,256]` |
| Transition1 pool(2,1) | `[B,216,8,256]` |
| DenseBlock2 | `[B,600,8,256]` |
| Transition2 pool(2,1) | `[B,300,4,256]` |
| DenseBlock3 | `[B,684,4,256]` |
| Projection 1×1 | `[B,256,4,256]` |
| Refined features | `[B,256,4,256]` |
| Attention pooling + PE + flatten | `[B,256,256]`, tương ứng 4×64 |
| CTC height mean + head | `[B,256,279]` |
| Attention output | `[B,L,278]` |

Source quan trọng: `models/densenet_backbone_v2.py:8`, `models/hybrid_model_v2.py:49`, `:60`, `models/hybrid_model_v2_visual_refinement.py:85`.

Decoder: d_model=256, 8 heads, 4 lớp, FFN=1024, GELU, dropout=0,1, Pre-LN, final LayerNorm, embedding nhân √256, sinusoidal 1D tối đa 512. Causal mask và target padding mask là bool. Decoder gốc không nhận memory padding mask; V2C có đường giải mã riêng cho việc này. Không thấy lỗi future-token leakage trong cấu trúc mask đã đọc; chưa thực hiện causal-invariance test cho mọi cấu hình lịch sử.

Refinement dùng GroupNorm, depthwise convolution ngang kernel7 và dilated kernel7 dilation2, GELU, mixer 1×1. Công thức:

`F_refined = F + 0.25*tanh(gate)*delta(F)`.

Gate ban đầu bằng 0; CTC vẫn dùng F gốc. Do đó CTC loss không trực tiếp huấn luyện refinement, nhưng CE và CTC cùng truyền gradient về backbone. Gate=0 khiến các trọng số nhánh delta chưa nhận gradient ở bước đầu, còn gate nhận gradient; đây là hệ quả của thiết kế identity, không phải mất gradient vĩnh viễn. Ở checkpoint đã học, scale gate lớn nhất khoảng 0,02456 theo history.

### Vocabulary và CTC

Đọc trực tiếp `data/processed/line/vocab.json`: **278 token = 274 ký tự thường + PAD0/SOS1/EOS2/UNK3**. `stoi` khớp `itos`, không lệch ID trong checkpoint được nạp strict. CTC thêm blank=278 nên có 279 lớp. Hai nhánh dùng cùng ID ký tự; CTC loại bốn special token, không dịch index.

`ctc_auxiliary_loss` che PAD/SOS/EOS/UNK bằng -1e4, dùng FP32 log_softmax và CTCLoss `zero_infinity=False`. Hàm kiểm tra `T_required = U + số cặp ký tự kề nhau giống nhau`. Với full T=256, max required train=159, validation=110, test=112: không có mẫu thiếu bước theo kiểm tra này. Điều này không chứng minh việc dùng vùng padding cho CTC là tối ưu. Không tự đổi sang content width vì NB10 đã thử hướng input length.

Exact CTC DP đã được đối chiếu với phép liệt kê mọi đường đi trên bài toán nhỏ, gồm blank, ký tự lặp, chuỗi rỗng và chuỗi không khả thi.

### Kiểm toán split và nguồn InkML

| Split | Dòng | Ký tự | File InkML | Writer_ID phân biệt |
|---|---:|---:|---:|---:|
| Train | 4.433 | 298.212 | 153 | 106 |
| Validation | 1.229 | 83.806 | 38 | 35 |
| Test | 1.634 | 111.393 | 64 | 60 |

Tái kiểm tra 5.662 ảnh train+validation: không thiếu, không hỏng, không OOV, nhãn đều NFC. Không có source path hay image path chung giữa các split. Hash ảnh train/validation có các nhóm trùng nội bộ; không có nhóm trùng qua split theo kết quả chi tiết. Nhãn văn bản trùng nhau không đồng nghĩa rò rỉ ảnh.

Kiểm tra mới đọc `Writer_ID` của toàn bộ 255 InkML: **không giao nhau giữa ba split theo metadata người viết**. Đối chiếu trực tiếp 5.662 nhãn bằng `source_inkml + group_index` với XML, không tìm nhóm bằng cách dò nhãn: **0 mismatch**. Với 32 ảnh gồm những mẫu đầu và mẫu ít pixel/ký tự nhất, raster dựng lại giống pixel hoàn toàn. Artifact: `runs/inkml_links_audit_20261107/source_links.json`.

Giới hạn: XML annotation vẫn có thể sai với chữ viết thật; kiểm tra này xác nhận chuyển đổi theo annotation, không thay thế đọc ảnh thủ công. Rasterizer được tái sử dụng, còn việc lấy group và parse tọa độ ở audit là độc lập. Test chỉ được kiểm tra metadata/nhãn/presence; chưa hash ảnh test, chưa suy luận và chưa chọn tham số trên test.

Ngưỡng pixel/ký tự phụ thuộc cách tính. Audit mới tính content width sau resize: có 7 mẫu train và 8 validation dưới 5 px/ký tự; 400 train và 110 validation có padding ngang trên 50%. Không dùng các con số này thay cho 17 cờ QC lịch sử vì tiêu chí khác nhau. Chưa kiểm tra mọi nét dấu bằng mắt.

## D. Tình trạng phát triển và checkpoint

Checkpoint giữ làm mốc:

`runs/line_v2_visual_refinement_full_ab_v1/branch_B/best_cer.pt`

SHA256:

`1bfb79215b54df6cec58f3a70154f6730a82e634923eb220eb740947ee71ba59`

Đây là branch B epoch2 theo artifact NB25. Nạp strict được toàn bộ state_dict với vocab thực. Hash checkpoint, vocab, validation TSV, decoder code, refinement code và Greedy CSV đều khớp manifest NB31. Trên GPU GTX1650, tái tạo đúng Greedy text và EOS cho validation index 0, 1, 63. Chưa chạy lại toàn bộ 1.229 ảnh từ checkpoint trong lượt này; chỉ số full được tái tính độc lập từ CSV và cache đã lưu.

Pipeline inference tốt nhất trong artifact là NB31 + `models/ctc_attention_beam_v2.py`: beam5, 8 beam candidates và Greedy được thêm vào, max180, search alpha0,8, min EOS1, truncated penalty5, rescoring CTC0,07/alpha0,8. Đây là **attention N-best rồi CTC rescoring**, không phải CTC prefix search.

| Thí nghiệm | Bằng chứng đang có | Cách diễn giải |
|---|---|---|
| V4-B | checkpoint và full prediction artifacts | mốc lịch sử khoảng 58,0293% CER |
| NB20 epoch2 | CSV được báo cáo 55,8003%, snapshot đúng epoch không bảo toàn | không dùng `last.pt` thay cho epoch2 |
| Segment→Line | CSV corrected và checkpoint corrected | khoảng 56,8551%; kiểm tra tên CORRECTED khi tái dùng |
| HeightFusion | verified_AB_history + snapshots | B best69,8757%, A khoảng55,92%; không lặp lại nguyên thiết kế |
| Refinement | epoch1/2 snapshots, history và best_cer | B55,7848%, A55,9196%; lợi ích A/B nhỏ khoảng0,135pp |
| Scratch vs transfer | history12 epoch scratch | scratch82,4965%; chưa chứng minh scratch không thể hội tụ |
| BN recalibration | diagnostic JSON và full validation JSON | 56,3456%, kém hơn baseline refinement |
| Length-aware rescoring | cache1229, manifest, selected config, predictions | tốt nhất trong artifact đã xét |
| Coverage/progress | tuning cache và selected config | chọn baseline, các beta=0; không có cải thiện |

Training checkpoint NB25: FP32, microbatch1, accumulation4, AdamW sharedLR1e-5/refinementLR2e-4, weight_decay0, 2 epoch, sampler_alpha0,45, EOS_weight3, CTC_weight0,1. Khoảng 1.109 updates/epoch; epoch2=2.218 updates. Không có warmup/scheduler trong thí nghiệm NB25; không label smoothing hay augmentation trong đường train đã đọc. Gradient clip1. Resume có RNG, cursor, phase, signature, optimizer và snapshot trước validation. BN vẫn cập nhật với microbatch1; accumulation không biến BN thành batch4.

NB28 scratch dùng lịch LR và ngân sách khác transfer; so sánh phản ánh ngân sách thử nghiệm, không cô lập riêng ảnh hưởng initialization. Notebook outputs và filename không đủ chứng minh metadata của mọi checkpoint lịch sử; lượt này chỉ nạp xác thực checkpoint tốt nhất.

## E. Thành tựu được kiểm chứng

### Metrics độc lập từ predictions

| Phạm vi | Giải mã | CER% | WER% | Exact |
|---|---|---:|---:|---:|
| Full validation1229, gồm tuning | Greedy | 55,7848 | 81,2092 | 1/1229 |
| Full validation1229, gồm tuning | Rescoring | 46,9883 | 71,7931 | 2/1229 |
| 1165 validation còn lại | Greedy | 55,0638 | 80,3924 | 1/1165 |
| 1165 validation còn lại | Rescoring | 46,3417 | 71,0342 | 2/1165 |
| Tuning64 đầu | Greedy | 70,5325 | 97,6009 | 0/64 |
| Tuning64 đầu | Rescoring | 60,2151 | 87,0229 | 0/64 |

Full denominator=83.806 ký tự, 19.318 đơn vị khoảng trắng. Công thức là tổng edit errors/tổng reference units; không lấy trung bình CER từng dòng. NFC được áp dụng; CER giữ khoảng trắng nguyên trạng. Chuỗi reference rỗng có rate không xác định nếu tổng denominator=0, nhưng insertion vẫn được tích lũy. Tests bao gồm những trường hợp này.

Paired bootstrap 2.000 lượt, seed42 trên cùng 1.165 dòng: chênh CER rescoring−Greedy = **−8,7222pp**, CI95 **[−9,7878; −7,7621]pp**. Đây là interval resample theo dòng, có điều kiện trên checkpoint/cấu hình đã chọn; không tính phụ thuộc cùng writer/page và không phải bảo đảm trên test.

**1165 dòng này không phải test độc lập toàn bộ quá trình nghiên cứu.** Chúng chưa tham gia tuning64 của decoder, nhưng validation đã dùng chọn checkpoint và nhiều thiết kế trước đó. Với 64 dòng đầu, CER Greedy70,53% cao hơn phần còn lại55,06%; tuning64 không đại diện tốt cho toàn validation. Không tiếp tục dùng kết quả 1165 để điều chỉnh hàng loạt rồi gọi là holdout chưa thấy.

| S/D/I full | Greedy | Rescoring | Thay đổi |
|---|---:|---:|---:|
| Substitution | 26.311 | 20.085 | −6.226 |
| Deletion | 8.961 | 14.581 | +5.620 |
| Insertion | 11.479 | 4.713 | −6.766 |

Mean prediction length70,239→60,161, reference mean68,190. D cuối dòng3.632→7.360, giữa2.950→4.676, đầu2.379→2.545. Đây là một alignment Levenshtein tối ưu với tie M>S>D>I; vị trí deletion không tự chứng minh EOS sớm hay một cơ chế attention cụ thể.

| Độ dài reference | Dòng | Greedy CER% | Rescoring CER% |
|---|---:|---:|---:|
| ≤30 | 79 | 109,7059 | 59,0441 |
| 31–60 | 160 | 48,9248 | 40,4933 |
| 61–90 | 942 | 55,0310 | 47,0931 |
| >90 | 48 | 63,5492 | 53,4772 |

CER có thể trên100% do insertion. Không suy ra “chỉ dòng dài mới khó”: nhóm ngắn có lỗi sinh thừa rất lớn. Số mẫu >90 ít nên uncertainty cao.

| Nhóm chất lượng ảnh validation | Dòng | Greedy CER% | Rescoring CER% |
|---|---:|---:|---:|
| Padding ngang >50% | 110 | 90,8670 | 62,0179 |
| Padding ngang ≤50% | 1119 | 54,3735 | 46,3837 |
| Content width/ký tự <5 | 8 | 89,8077 | 78,2692 |
| Content width/ký tự ≥5 | 1221 | 55,5724 | 46,7930 |

Các nhóm này chồng lấn và có thể bị nhiễu bởi độ dài/chữ viết, nên chưa chứng minh padding hay độ phân giải gây ra mức chênh trên. Chỉ8 mẫu ít pixel/ký tự không đủ để giải thích toàn bộ CER. Cần phân tầng theo độ dài/người viết hoặc paired preprocessing intervention để kiểm tra nhân quả.

Greedy EOS99,3491%, hit limit0,6509% trên full validation. Rescoring được kiểm tra lại từ candidate cache: EOS100%, hit limit0%; chọn đúng toàn bộ1.229 prediction đã lưu. EOS rất thường xuất hiện nhưng không đảm bảo đã đọc đủ ảnh. N-best oracle được tính lại từ văn bản mọi candidate: full44,9658%, phần1165 là44,3454%. So với rescoring46,3417% trên1165, selector hoàn hảo trong tập ứng viên hiện tại chỉ còn khoảng1,9963pp dư địa trên chính tập này. Oracle là diagnostic dùng nhãn sau sinh, tuyệt đối không phải dự đoán có thể triển khai.

### Phân lập tác động CTC trên cùng tập ứng viên

Giữ nguyên candidates, length_alpha0,8, EOS/truncation policy; chỉ thay CTC weight từ0 thành0,07, không tuning lại:

| Full1229 | Greedy | Beam candidates, attention score/alpha0,8 | Cùng candidates + CTC0,07 |
|---|---:|---:|---:|
| CER% | 55,7848 | 50,1480 | 46,9883 |
| WER% | 81,2092 | 73,4755 | 71,7931 |
| Deletion | 8.961 | 17.382 | 14.581 |
| Mean pred length | 70,2392 | 57,9105 | 60,1611 |

Trên1165, attention-only CER49,4981%, D16.679; thêmCTC cho46,3417%, D14.062. **Trong counterfactual cố định này, CTC giảm deletion, không gây toàn bộ mức tăng deletion so với Greedy.** Beam/length-based selection đã chọn các chuỗi ngắn hơn trước khi thêmCTC; CTC sửa bớt xu hướng đó. Chênh lệch với Greedy vẫn gồm cả candidate generation và selection policy, nên chưa cô lập riêng alpha hay EOS. Đây là bằng chứng ưu tiên mạnh hơn việc chỉ so Greedy với rescoring rồi quy lỗi choCTC. Artifact: `nbest_analysis.json`.

## F. Điểm yếu: phân loại và bằng chứng

| Mức | Loại | Phát hiện và vị trí | Ý nghĩa |
|---|---|---|---|
| Cao | Thiếu sót thiết kế đã xác nhận | `hybrid_model_v2.py:49–55`: avgpool256→64 ngang | mất khả năng phân biệt một số pattern ngang; chưa chứng minh là nguyên nhân CER lớn nhất |
| Cao | Giới hạn đã quan sát | NB31 chỉ sinh attention candidates; CTC chỉ xếp lại | CTC không cứu được chuỗi vắng khỏi N-best; oracle vẫn cao |
| Cao | Giới hạn đánh giá đã xác nhận | NB25 chọn checkpoint bằng toàn validation, NB31 tuning64 trong validation | cần test writer-disjoint sau khi khóa lựa chọn |
| Vừa | Bug entrypoint lịch sử đã tái hiện | `src/data.py:18`, `scripts/train_word.py:33` | `Vocab.load` nhận dict hiện có nhưng xem như list; len=2 và encode('a') báo OOV. Không đi qua pipeline Line tốt nhất |
| Vừa | Bug lịch sử theo source | `scripts/train_word.py:23` luôn chia loss/accum | chunk cuối ít hơn accum bị giảm gradient; trainer NB25 chia len(indices) đúng. Chưa lượng hóa ảnh hưởng run Word cũ |
| Vừa | Sai khác loader đã xác nhận | `src/word_dataset.py:60` so với NB25/NB31 | centering/interpolation khác; không dùng lẫn khi reproduce |
| Vừa | Giới hạn thiết kế | `transformer_decoder.py:forward` không memory padding mask | có attention lên padding; V2C đã thử, chưa chứng minh sửa lại có lợi |
| Vừa | Giả thuyết có bằng chứng | TF validation khoảng70,735%, autoregressive CER55,785% | gợi ý lỗi tích lũy, nhưng hai đại lượng khác nhau; chưa định lượng exposure bias |
| Vừa | Giả thuyết có bằng chứng | trainCE0,7338 vs valCE1,0786 tại NB25/E2 | khoảng cách tổng quát hóa; sampler khác phân phối nên không trực tiếp đo overfit thuần |
| Thấp | Khả năng tái lập | dependency torch không pin trong requirements, training Line nằm trong notebook | cần môi trường và config cố định khi phát triển tiếp |

Đã có lỗi Levenshtein lịch sử trong NB20/NB22 và CSV corrected; không sử dụng metrics chưa sửa để xếp checkpoint. Không khẳng định mọi notebook lịch sử đã sạch chỉ vì metrics cuối khớp.

Không sửa bug Word cũ trong lượt này để giữ ablation hiện tại chỉ thay đổi visual memory. Các file cũ được giữ làm chứng cứ lịch sử; entrypoint Word phải được cập nhật và test riêng nếu dùng lại.

## G. Root cause analysis: trả lời A–J

| Câu hỏi | Bằng chứng source/thực nghiệm | Chưa xác nhận | Phép kiểm nhỏ nhất và điều kiện bác bỏ |
|---|---|---|---|
| A: DenseNet đủ nét/dấu? | backbone giữ256 cột nhưng stem giảm4×; ít mẫu có px/char thấp; swap-image diagnostic lịch sử acc72,66→31,04% | không có phép đo riêng lỗi dấu hay oracle feature | phân nhóm dấu/base, crop dấu đối chứng, probe CTC ở độ phân giải cao; nếu tăng resolution không cải thiện paired CER sau adaptation thì giảm ưu tiên giả thuyết thiếu nét |
| B: bridge mất thông tin? | avgpool256→64 không khả nghịch; test null-space đã thêm; memory128 giữ gấp đôi cột | mất thông tin có quan trọng cho chữ hay không | cùng checkpoint, 4×64 vs4×128 giữ miền PE; train A/B cùng ngân sách. Bác bỏ hướng này nếu hiệu quả ngoài uncertainty không có sau ngân sách đã định |
| C: alignment hay ngữ cảnh? | model dùng ảnh theo swap; attention stall/deletion đã quan sát | không thể lấy centroid làm alignment đúng | giữ tiền tố cố định, dịch/che một vùng ảnh và đo logp/ký tự; alignment không đổi dưới perturbation đúng vùng sẽ củng cố giả thuyết yếu alignment, phản ứng có vị trí đúng sẽ chống lại nó |
| D: overfit16 nhưng val kém? | mạng có năng lực nhớ; train-valCE lệch; writer disjoint106/35 | chưa tách thiếu dữ liệu, regularization và học lệch tiền tố | learning curves trên train subsets writer-disjoint, cùng số updates; nếu thêm writer không giúp và train cũng lỗi cao thì không quy hết cho generalization |
| E: exposure bias bao nhiêu? | TF/free-running khác nhau, nhưng không cùng đơn vị đo | chưa có con số nhân quả; không lấy100−TFacc so CER | trên train-development cố định, thay đúng một token tiền tố ở vị trí20/40/60 và đo recovery horizon; đối chứng prefix sạch, token thay dùng dự đoán model. Không tăng lỗi hậu tố thì giảm ưu tiên exposure bias |
| F: CTC giúp gì? | DP đúng, T khả thi, gradient CTC_head khác0; cùng candidates thêmCTC giảm CER50,1480→46,9883 và D17.382→14.581 | chưa cô lập tác động trainingCTC; chưa có full blank-rate | đã chạy fixed-candidate counterfactual; bước sau ablate lossCTC cùng seed/update. Nếu nhánh bỏ lossCTC vẫn tương đương sau training thì giảm ưu tiên lợi ích của auxiliary training |
| G: oracle vẫn cao? | oracle≈44,35%, selector≈46,34%; tất cả candidates attention-generated | có thể cả feature lẫn search | tăng candidate diversity bằng CTC-prefix search một lần đã định, giữ model/weights; oracle không giảm thì search riêng lẻ khó giải quyết |
| H: deletion từ đâu? | D tăng+5620 vsGreedy; weight0 còn D17.382, thêmCTC giảm2.801 deletion; selectedEOS100% | chưa tách riêng EOS, alpha và attention skip | đã loại cách giải thích CTC là nguồn duy nhất; tiếp theo so các ended candidates cùng chiều dài và đo attention trên mẫu deletion. Nếu progress đầy đủ mà vẫn mất chữ thì attention centroid không giải thích đủ |
| I: bug implementation? | Word vocab bug được tái hiện; metrics tốt nhất khớp, IDs/CTC/shapes/strict load qua kiểm tra | chưa có full end-to-end test mọi model/checkpoint lịch sử | giữ regression metrics+3 reproduction, thêm causal-invariance/resume-equivalence khi sửa trainer; lỗi reproduction mới sẽ bác bỏ tuyên bố tương thích |
| J: giới hạn lớn nhất? | candidate quality/recognition còn kém ngay với oracle; selector đã giảm8,72pp | chưa đủ bằng chứng xếp chính xác data vs feature vs decoder | ưu tiên bridge ablation có kiểm soát và prefix-recovery diagnostic; chỉ xếp lại nguyên nhân khi có paired result và uncertainty |

Xếp hạng ưu tiên kiểm chứng, không phải xác suất nhân quả: (1) chất lượng biểu diễn/alignment/candidate generation; (2) tổng quát hóa và độ bền tiền tố; (3) selector/length policy. Dữ liệu chưa có bằng chứng lỗi chuyển đổi hàng loạt; metric bug hiện tại không giải thích được CER đã tái tính. Ngân sách training scratch còn thấp so với kết luận “không thể học”.

## H. Tối đa ba hướng phát triển

### 1. Giảm nén ngang, giữ cấu trúc 2D và tọa độ pretrained — ưu tiên thử trước

Vấn đề: 256 cột native bị trung bình thành64 cột trước cross-attention. Thay đổi tối thiểu: memory4×128, vẫn đủ bốn hàng; nội suy PE từ miền64 cột để tránh tự nhân đôi phạm vi tọa độ. Giữ backbone, refinement, CTC và decoder weights. Không dùng lại HeightFusion1×256 đã thất bại.

Cơ sở: pooling có null-space nên loại một số pattern; CNN+Transformer có thể nhận visual tokens không gian như [DAN](https://arxiv.org/abs/2203.12273). Bài báo này hỗ trợ tính hợp lý của hướng kết hợp, **không chứng minh** module 4×128/interpolated-PE này hiệu quả trên VNOnDB.

File mới: `models/hybrid_model_v2_dense_memory.py`; runner `scripts/diagnose_dense_memory.py`; tests `tests/test_research_audit.py`. Width64 đi đúng implementation cũ; width128 thay pooling+PE duy nhất. Không thêm parameter hay state_dict key; strict load tái dùng100% checkpoint.

Chi phí: cross-attention memory tăng256→512 tokens, phần QK/AV tương ứng tăng gần2×; self-attention decoder và DenseNet không đổi. Smoke train8 đo inference2,715s→2,882s, chưa đủ dự báo training. Phải benchmark20 updates trước dự toán GPU giờ. Không hứa một con số giờ chưa đo. Cấp ngân sách tối đa2 epoch/nhánh,1.109 updates/epoch, rồi dừng để đánh giá; batch1/accum4 phù hợp thử trên GTX1650.

A/B: cùng checkpoint, seed, sample order, loader, loss/EOS3/CTC0,1, optimizer, LR, BN policy, số updates và decoder. A cũng tiếp tục train; không so B fine-tune với A checkpoint đứng yên. Chỉ khác width64/128. Chạy seed42 trước; chỉ lặp seed43/44 nếu có tín hiệu nhất quán.

Tiêu chí định trước: kỹ thuật phải qua strict load/identity/finite gradients; sau adaptation, full validation paired CER CI95 của B−A dưới0 và mức giảm đạt ngưỡng có ý nghĩa đã đăng ký trước, ví dụ≥1pp, WER không tăng và D cuối dòng không tăng rõ. Đây là **ngưỡng quyết định**, không phải dự báo cải thiện. Nếu hết ngân sách không đạt thì giữ A, dừng width128; không dò thêm nhiều width trên test.

### 2. CTC tham gia sinh ứng viên, thay vì chỉ xếp lại attention N-best

Vấn đề: oracle cao và CTC chỉ thấy candidates đã bị attention lọc. Cơ chế: CTC-prefix scorer trong beam hoặc CTC-prefix beam riêng tạo candidates rồi chấm attention. Công thức score tổng quát `lambda*log P_CTC(prefix|x)+(1-lambda)*log P_att(prefix|x)`; CTC prefix probability cần đúng DP, không thay bằng xác suất completed sequence của prefix.

Cơ sở là [Hori et al., Joint CTC/attention decoding](https://aclanthology.org/P17-1048/). Kết quả bài báo thuộc ASR; áp dụng ở HTR là giả thuyết cần đối chứng. Đây khác NB31 vì CTC tham gia trước khi prune, khác NB33 vì không chỉ cộng coverage heuristic.

File dự kiến mới `models/ctc_prefix_search.py` và runner đối chứng; tái dùng nguyên checkpoint, ID mapping, preprocessing. Rủi ro: blank/repeat DP, prefix/EOS semantics, beam latency và CTC chưa tốt. Đầu tiên unit test brute-force, sau đó32 train-development samples, giữ beam budget định trước; không dùng reference trong search.

Chi phí: inference bổ sung DP; benchmark theo số frame/classes/beam thực tế, đặt trần2× latency baseline trước thử full. Không cần training GPU ở giai đoạn đầu. Đối chứng cùng attention beam5/N-best budget, báo cả oracle sau sinh và selected CER. Giữ nếu oracle và selected CER cải thiện có ý nghĩa trên validation sau khóa cấu hình; loại nếu chỉ selector nhích nhỏ còn oracle không tốt hơn hoặc latency vượt trần.

### 3. Huấn luyện phục hồi sau tiền tố lỗi — chỉ sau diagnostic

Vấn đề: khả năng error propagation chưa được lượng hóa. Đo prefix-recovery trước. Nếu có tín hiệu, chỉ thêm mục tiêu CE với một đoạn tiền tố model-generated cố định; giữ mục tiêu ground truth, trộn với CE sạch và CTC. Không thêm đồng thời thay đổi memory trong thí nghiệm này.

[PARSeq](https://arxiv.org/abs/2207.06966) nghiên cứu các thứ tự/ngữ cảnh autoregressive khác và iterative refinement cho scene text, gợi ý nghiên cứu robustness của decoder. Nó không xác nhận objective prefix-noise cụ thể ở đây. [Huszár](https://arxiv.org/abs/1511.05101) chỉ ra vấn đề tính nhất quán của scheduled sampling; vì vậy không đề xuất bật scheduled sampling như cách chữa mặc định.

File dự kiến: objective/runner Line riêng, tests cho target shift, causal mask, không dùng validation/test prefix để train. Tái dùng toàn checkpoint, chỉ fine-tune. Rủi ro: đầu vào sai nhưng target sạch có thể mơ hồ, tăng phụ thuộc language model và giảm bám ảnh; phải theo dõi swap-image gap cùng prefix recovery.

Chi phí: thêm pass sinh tiền tố có thể gần2× một số phần decoder; chưa đo GPU giờ. Budget giống hướng1, chạy riêng. Đối chứng clean CE+CTC cùng updates. Giữ chỉ khi free-running paired CER/WER và recovery cùng tốt lên; loại nếu chỉ TFacc/trainloss tốt hoặc độ phụ thuộc ảnh giảm mạnh.

Pretraining có cơ sở ở [TrOCR](https://arxiv.org/abs/2109.10282), nhưng kiến trúc/tokenization của TrOCR khác; không thay DenseNet bằng TrOCR rồi nhận là cải tiến đề tài. Dữ liệu segment cũ chủ yếu ngắn (43.981/50.826 ≤30 ký tự), không giải quyết đầy đủ alignment dòng dài. Không lặp lại segment→line, BN recalibration hoặc coverage weight sweep thiếu thay đổi có ý nghĩa. Self-supervision/distillation chưa đủ bằng chứng và chi phí để đưa vào ba ưu tiên.

## I. Kế hoạch triển khai và kết quả thực hiện

### Đã thực hiện

1. Quét source/notebook/dataset/runs và lưu bản đồ máy đọc được.
2. Kiểm lại metrics bằng Levenshtein1D + full-matrix alignment độc lập, corpus aggregation, length groups, positions và bootstrap.
3. Kiểm hash artifact tốt nhất; strict load và tái tạo Greedy index0/1/63.
4. Kiểm Writer_ID, source/group ordinal, nhãn và32 raster samples.
5. Thêm module ablation4×128, tests và runner không optimizer.step.
6. Smoke GPU thật: Python3.11.9, torch2.11.0+cu126, GTX1650 4GB; FP32, seed42.
7. Sáu regression tests đã chạy và qua; log sạch có exit_code0 ở `runs/dense_memory_smoke_20261107/tests_clean.log`. Unittest trên CPU kiểm tra ma trận khoảng cách,225 cặp chuỗi nhị phân,Unicode/whitespace/aggregation,CTC enumeration,pooling null-space,strict load/identity và backward.

| Train8, **chỉ smoke** | Memory4×64 | Memory4×128 |
|---|---:|---:|
| Reference chars | 520 | 520 |
| CER% | 35,5769 | 35,7692 |
| WER% | 52,5000 | 53,3333 |
| S/D/I | 99/57/29 | 114/43/29 |
| Exact | 1/8 | 1/8 |
| CE/token | 0,53055 | 0,49566 |
| TF char accuracy% | 83,0769 | 83,8462 |
| EOS% / hit limit% | 100/0 | 100/0 |

**Quyết định hiện tại: giữ baseline4×64.** TFacc/CE tốt hơn trong smoke không đi kèm CER tốt hơn; không tuyên bố width128 thành công. Nó được giữ dưới dạng mã thử nghiệm cho controlled adaptation, không đổi model mặc định.

Real-image backward width128: CE0,17050, CTC0,66395; gradient norms backbone13,7735, decoder7,3832, CTC_head0,20010, refinement0,03645, đều hữu hạn và khác0. Không optimizer step. Checkpoint SHA256 trước/sau bằng nhau.

### Lệnh tái lập

Chạy từ repository root, trong môi trường có PyTorch/Pillow/numpy. Mỗi `--out` phải là thư mục **chưa tồn tại**; thay tên khi chạy lại để không ghi đè.

```powershell
python -X utf8 -m unittest discover -s tests -v
python -X utf8 -m scripts.research_audit --out runs/research_audit_new
python -X utf8 -m scripts.audit_inkml_links --out runs/inkml_links_new
python -X utf8 -m scripts.diagnose_dense_memory --out runs/memory_smoke_new --split train --limit 8
```

Runner diagnostic chỉ nhận train/validation, không có tùy chọn test. Muốn làm **inference ablation** full validation, không huấn luyện:

```powershell
python -X utf8 -m scripts.diagnose_dense_memory --out runs/memory_validation_new --split validation --limit 0
```

Lệnh cuối chưa được chạy trong lượt này và không thay thế A/B sau adaptation. Nó sẽ so hai độ rộng trực tiếp bằng cùng checkpoint, ghi rõ split và sample IDs. Rescoring64/128 sau adaptation cần sinh lại candidate cache với hash/config riêng; không dùng cache NB31 cho memory128.

### Roadmap còn lại

| Bước | Điều kiện / đầu ra | Dừng khi |
|---|---|---|
| Khóa protocol | lưu IDs tuning/development/evaluation theo writer, config, seed, hashes | phát hiện overlap, vocab hoặc loader drift |
| Benchmark A/B20 updates | trainer Line tái dùng logic NB25, có mode width64/128, snapshot và resume | OOM, nonfinite, regression identity/resume |
| A/B2 epoch | cùng sample order và optimizer budget, checkpoint riêng từng nhánh | hết budget; không kéo dài tùy kết quả |
| Full validation | Greedy trước, CER/WER/Exact/S-D-I/length/EOS/limit/TF/CTC, groups padding/resolution | CI không ủng hộ hoặc D tăng không chấp nhận được |
| Rescoring đóng băng | so baseline đã tái tạo với cache mới mỗi model; tuning chỉ trên development đã quy định | cải thiện chỉ có trên tuning nhỏ |
| Test1634 một lần | khóa toàn bộ lựa chọn, kiểm hash ảnh/source và writer protocol trước inference | thiếu provenance; không tối ưu tham số bằng test |

Chưa viết/chạy trainer A/B mới, chưa chạy adaptation, chưa đo full-validation của memory128, chưa có test CER, chưa chứng minh exposure bias hay alignment là nguyên nhân lớn nhất. Đây là các công việc nghiên cứu còn lại, không được trình bày như kết quả đã có. Báo cáo/patch hiện tại đáp ứng giai đoạn kiểm toán và kiểm chứng kỹ thuật đầu tiên, không phải một mô hình đã được cải thiện hoàn tất.

## J. Công việc cụ thể nên làm tiếp

**Thực hiện A/B adaptation duy nhất4×64 vs4×128, sau benchmark20 updates, theo protocol ở H1.** Lý do chọn: phép nén ngang được xác nhận trực tiếp từ source và có thể thay đúng một biến mà tái dùng toàn checkpoint. Giữ4 hàng và miền PE giảm thay đổi hệ tọa độ so với HeightFusion đã thất bại. Smoke hiện tại không cho lợi ích nhận dạng; vì vậy cần A cũng fine-tune cùng ngân sách trước khi quyết định.

File đã chuẩn bị: `models/hybrid_model_v2_dense_memory.py`, `scripts/diagnose_dense_memory.py`, `src/research_metrics.py`, `tests/test_research_audit.py`. File cần bổ sung cho bước tiếp theo: trainer Line A/B sử dụng logic checkpoint/resume/sampler của NB25; không sửa notebook lịch sử tại chỗ. Cần lưu config mô hình kèm dense_memory_width vì width không nằm trong state_dict dù strict load thành công.

Kết quả mong đợi dưới dạng đo được: chạy kỹ thuật không lỗi, gradient hữu hạn, baseline tái tạo, mỗi nhánh2.218 updates, sau đó full validation paired CER/WER có uncertainty và S/D/I. Chỉ giữ B nếu đạt tiêu chí đã đăng ký; nếu không, loại width128 và chuyển sang hướng2. Không dùng8 ảnh train hoặc64 ảnh tuning để tuyên bố thành công.

### Artifact bằng chứng

- `runs/research_audit_20261107_complete/`: kiểm toán cuối, metrics theo length/position/image-quality, bootstrap, source map, notebook map, provenance và N-best counterfactual.
- `runs/research_audit_20261107_final/`: snapshot trước khi bổ sung nhóm image-quality.
- `runs/research_audit_20261107/`: snapshot kiểm toán ban đầu, được giữ nguyên.
- `runs/inkml_links_audit_20261107/source_links.json`: writer/source/group/raster checks.
- `runs/dense_memory_smoke_20261107/diagnostic.json`: môi trường, input/code/checkpoint hashes, shapes/identity, reproduction, metrics và gradients.
- `runs/dense_memory_smoke_20261107/paired_predictions.csv`: dự đoán thật train8 cho hai độ rộng.
- `tests/test_research_audit.py`: metrics dual DP, Unicode, whitespace, aggregation, exact CTC enumeration, pooling null-space và model compatibility/backward.

Các artifact của lượt này không ghi đè run cũ. Các kết luận nghiên cứu phải được cập nhật nếu controlled experiment hoặc test độc lập bác bỏ giả thuyết.

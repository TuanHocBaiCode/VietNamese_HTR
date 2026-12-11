# BÀN GIAO DỰ ÁN DENSENET–TRANSFORMER CHO CHATBOT HỖ TRỢ VIẾT KHÓA LUẬN

**Ngày tổng hợp:** 14/11/2026; **cập nhật kết quả64 và notebook65 đã qua QA:** 24/11/2026, múi giờ Việt Nam.  
**Ngôn ngữ báo cáo:** tiếng Việt.  
**Thư mục dự án trên máy người dùng:** `D:\KhoaLuanTotNghiep\Vietnamese_OCR_HTR`.

Tài liệu này cung cấp bối cảnh độc lập để một chatbot khác hỗ trợ viết khóa luận, kể cả khi không đọc được repository hoặc lịch sử hội thoại. Các đường dẫn bên dưới là chỉ dẫn đối chiếu trên máy người dùng, **không có nghĩa chatbot nhận file này tự truy cập được các file đó**.

Đây là tài liệu tổng hợp kỹ thuật và bằng chứng thực nghiệm; chưa phải bản khóa luận hoàn chỉnh. Kết quả đang chạy có thể thay đổi sau ngày tổng hợp. Không suy diễn kết quả chưa có từ tên notebook, checkpoint hoặc số update.

---

**Quyết định mới nhất của người dùng (24/11/2026):** chốt **A55 epoch 4 + giải mã 61/G1**
để xây dựng demo Streamlit, tạm dừng các hướng cải tiến mô hình. Các mục mô tả nghiên cứu
tiếp theo bên dưới là lịch sử, không phải yêu cầu chạy thêm training. CER 7,7727% và
WER 20,9701% là validation lịch sử. Demo địa phương đã được triển khai trong
`streamlit_app.py`, dùng `demo/model_manifest.json` để khóa checkpoint/runtime/tài nguyên.
Chạy bằng môi trường Python đã có torch: `python -m pip install -r requirements-demo.txt`,
sau đó `python -m streamlit run streamlit_app.py`, mở `http://localhost:8501`.
Hỗ trợ tải ảnh một dòng, cắt/xoay ảnh, nhận dạng và xuất TXT/JSON; chưa tự tách trang nhiều dòng.
Ba ảnh mẫu thuộc tập train và được ghi rõ nguồn trên giao diện. Không xem chúng là đánh giá ảnh mới.
Hướng dẫn đầy đủ ở phần Demo Streamlit đầu `README.md`; bằng chứng kiểm thử ở
`runs/streamlit_demo_20261124/verification.json`.

## 0. Những điều chatbot tiếp nhận cần nhớ ngay

1. Đề tài cốt lõi là **nhận dạng ảnh một dòng chữ viết tay tiếng Việt bằng DenseNet–Transformer Decoder**, có nhánh CTC hỗ trợ. Phải giữ DenseNet và Transformer là hai thành phần chính.
2. Dữ liệu thực nghiệm chính là ảnh dòng **raster hóa từ InkML của VNOnDB/HANDS-VNOnDB**. Đây không phải thí nghiệm trên một bộ ảnh scan thực tế mới hoặc dữ liệu UIT-HWDB bên ngoài dự án.
3. Tập Line địa phương: **4.433 train, 1.229 validation, 1.634 test**, tổng 7.296 dòng. Các split không giao `Writer_ID` theo kiểm toán metadata.
4. Validation đã được sử dụng nhiều lần để nghiên cứu. Những số CER/WER gần đây là **validation lịch sử**, không được viết thành kết quả test độc lập mới.
5. Kết quả nổi bật được lặp ở ba seed: thêm ngữ cảnh BiGRU vào nhánh CTC giảm trung bình **6,3412 điểm phần trăm CER** và **7,3230 điểm phần trăm WER** so với đối chứng tương ứng. Đây là ba seed fine-tuning/sampling/dropout từ cùng checkpoint, không phải ba lần pretraining độc lập.
6. **Nguồn nghiên cứu tiếp ưu tiên A55epoch4 control**, fullhybrid CER9,1163%/WER25,9706%, đã đạt mục tiêu hybrid<10%. B55 có CERfullhybrid quan sát9,1044% nhưng WER26,0275% và trượt gatealignment. B54 vẫn là baselineCTC9,5769%/28,3777%. Không tự thay modeldemo. Giải mã59 bổ sungtrainLM đạtCER8,6175%/WER24,6195%; checkpointvẫnA55 vàphảinạpthêmLM. Giải mã 60 đạt CER 8.1450% / WER 22.6162%, cần thêm lexicon train và scorer 60. Giải mã 61 đạt CER 7.7727% / WER 20.9701%, allguards=True; cần LM, lexicon và scorer hai bước. Bước62 đạt CER7.6629%/WER20.4783%, allguards=False; cần đọc mục47 trước khi chọn cấu hình. Chi tiết mục38/44–47; đây là validation lịch sử.
7. Notebook46 tăng alignment KL lên0,20 **không đạt tiêu chí**. WER giảm rất nhỏ nhưng CER/deletion/chữ số xấu hơn, khoảng tin cậy chứa0.
8. **Notebook57 đã hoàn tất2epoch/fullvalidation**. A57CER8,9659%/WER26,0845%; B57CER8,9671%/cùngWER. B nhiều hơnA1charerror, CI chứa0, khôngqua gate; CEcontinuation cũngchỉbớt3charerrors so nguồn. GiữA55full/lite là baseline ổn định, khôngtựpromote57. Notebook58 đã hoàn tất nhưng không giảm WER so đối chứng. Giải mã59 A55P0+trainbigram đã đạtCER8,6175%/WER24,6195% trên cachedvalidation1.229dòng, tái lậpGPU3ảnh; không phải test mới. Bước60đãhoàntấtCER8.1450%/WER22.6162%; allguards=True. Bước 61 đạt CER 7.7727% / WER 20.9701%; allguards=True. Bước62 đạtCER7.6629%/WER20.4783%; allguards=False. Chưa đạt WER<15%; pool62oracle18,1696%. Notebook64 đã hoàn tất nhưng A/BWER21,6482%, kém61; giữ61. Notebook65 đã quaQA, chưa fulltraining. Chi tiết mục42–51.
9. `WER` trong code tách bằng khoảng trắng. Với tiếng Việt, cần mô tả rõ đây là lỗi trên **đơn vị phân tách bởi khoảng trắng**, chủ yếu tương ứng âm tiết; không phải đánh giá với bộ tách từ vựng tiếng Việt.
10. Không bịa kết quả, tài liệu tham khảo, chứng minh nhân quả, tuyên bố SOTA, mức chính xác sản phẩm hoặc mức cải thiện của notebook 47.

## 1. Bài toán, mục tiêu và phạm vi

### 1.1. Tên đề tài

Tên tiếng Việt đang dùng:

**Nhận dạng chữ viết tay tiếng Việt ứng dụng mô hình lai DenseNet – Transformer Decoder.**

Tên tiếng Anh tham khảo:

**Vietnamese Handwritten Text Recognition using a Hybrid DenseNet–Transformer Architecture.**

Tên chính thức trên biểu mẫu của trường cần người dùng xác nhận; không tự đổi tên đã đăng ký.

### 1.2. Đầu vào và đầu ra

- Đầu vào: ảnh đã chứa **một dòng chữ viết tay**, được chuẩn hóa thành tensor grayscale.
- Đầu ra: chuỗi ký tự Unicode tiếng Việt, gồm chữ, dấu, chữ số, khoảng trắng và dấu câu theo vocabulary.
- Đơn vị sinh của decoder là **ký tự**, không phải từ hoặc subword/BPE.
- Suy luận không sử dụng văn bản tham chiếu hoặc độ dài chuỗi đúng.

Pipeline chưa phải hệ thống xử lý trọn trang tài liệu: chưa có bằng chứng về một module phát hiện/tách dòng trên ảnh trang, nhận dạng paragraph hoàn chỉnh hoặc OCR ảnh chụp điện thoại ngoài phân phối.

### 1.3. Mục tiêu nghiên cứu

- Khai thác DenseNet để trích đặc trưng thị giác của chữ viết, dấu và cấu trúc ký tự.
- Dùng Transformer Decoder để kết hợp tiền tố ký tự với đặc trưng ảnh.
- Dùng CTC làm mục tiêu phụ và nguồn căn chỉnh/ứng viên chuỗi.
- Giảm corpus CER/WER, theo dõi Exact Match và các lỗi bỏ sót nội dung.
- Kiểm chứng can thiệp bằng A/B có cùng nguồn khởi tạo, ngân sách, dữ liệu và endpoint.

Không thay DenseNet–Transformer bằng một mô hình khác rồi gọi đó là hoàn thành đề tài. Các kiến trúc ngoài phạm vi chỉ có thể được giới thiệu trong tổng quan hoặc đối chứng có thiết kế riêng.

### 1.4. Ý tưởng curriculum ban đầu và phần thực sự đã làm

README ban đầu định hướng **Word → Line → Paragraph**. Lịch sử có chuẩn bị/huấn luyện Word, chuyển sang Line và thử dữ liệu segment. Tuy nhiên, pipeline được kiểm toán và đánh giá kỹ nhất hiện nay là **Line-level**.

**Chưa có bằng chứng một curriculum Word → Line → Paragraph hoàn chỉnh đã được triển khai và đánh giá thành công.** Không viết toàn bộ curriculum như kết quả đã đạt. Những phần đầu README mô tả bản khởi đầu, không thay thế trạng thái mới trong tài liệu này và các báo cáo gần đây.

## 2. Dữ liệu và tính đúng đắn của phân chia

### 2.1. Nguồn và cách sử dụng

Dữ liệu gốc là InkML, chứa nhóm nét và nhãn `Tg_Truth`. Dự án dựng ảnh tĩnh từ tọa độ nét để huấn luyện HTR trên ảnh. Mô hình hiện tại không trực tiếp nhận chuỗi tọa độ bút, thời gian hoặc áp lực.

Nguồn giới thiệu chính thức: [trang Database & Tools của VOHTR2018](https://sites.google.com/view/icfhr2018-vohtr-vnondb/database-tools). Trang này mô tả HANDS-VNOnDB là dữ liệu chữ viết tay **online**. Cần phân biệt nguồn thu thập online với cách dự án chuyển thành ảnh để nhận dạng offline.

Không khẳng định bộ ảnh raster địa phương hoàn toàn tương đương ảnh scan hoặc benchmark offline khác chỉ vì dùng chung tên VNOnDB.

### 2.2. Thống kê bản Line trong dự án

| Split | Số dòng | Tổng ký tự tham chiếu | Số file InkML nguồn | Số giá trị Writer_ID phân biệt |
|---|---:|---:|---:|---:|
| Train | 4.433 | 298.212 | 153 | 106 |
| Validation | 1.229 | 83.806 | 38 | 35 |
| Test lịch sử | 1.634 | 111.393 | 64 | 60 |
| Tổng | 7.296 | 493.411 | 255 | 201 |

Các số ký tự này là thống kê annotation trong dự án, gồm khoảng trắng theo định nghĩa metrics. Validation có **19.318 đơn vị tách bằng khoảng trắng**.

**Điểm cần nêu chính xác về writer:** trang mô tả công khai của bộ dữ liệu nói200 người tham gia; kiểm toán bản dữ liệu địa phương ghi201 giá trị `Writer_ID` khác nhau. Chưa có kết luận giải thích đầy đủ chênh lệch này. Khi viết, dùng cách diễn đạt “201 giá trị Writer_ID trong metadata bản dữ liệu được kiểm toán”, không tự sửa thành200 hoặc khẳng định đã xác minh201 cá nhân thực tế. Cần đối chiếu bản phát hành/source nếu muốn giải thích sâu.

### 2.3. Bằng chứng về chuẩn bị dữ liệu

- `data/processed/line/prepare_report.json`: đã xử lý đủ255 file; split train/validation/test không chồng nguồn; không có unmatched/ambiguous/empty/error theo báo cáo conversion.
- Đối chiếu5.662 nhãn train+validation bằng `source_inkml + group_index` với XML:0 mismatch.
- Kiểm toán đã xác nhận không giao `Writer_ID` giữa train/validation/test theo metadata.
- Kiểm tra5.662 ảnh train+validation: không thiếu/hỏng/OOV, nhãn NFC.
- Một kiểm tra raster trên32 ảnh tái dựng khớp pixel với ảnh đã lưu.
- Các kết luận trên xác nhận pipeline theo annotation; không chứng minh mọi annotation hoặc mọi dấu viết tay đều đúng bằng kiểm tra mắt người.

Nguồn chi tiết: `reports/DenseNet_Transformer_Audit_20261107.md`, `runs/inkml_links_audit_20261107/source_links.json`.

### 2.4. Word, segment và paragraph

Có các thư mục Word và segment lịch sử. Bộ segment được nhắc trong kiểm toán có50.826 mẫu, phần lớn chuỗi ngắn; không coi số segment là số dòng độc lập hoặc số người viết mới. Không dùng số nhãn phân biệt từ prompt ban đầu nếu chưa đối chiếu manifest tương ứng.

`data/processed/` hiện có `word`, `line`, `inkml_segments_train_v1`; không có bằng chứng một pipeline paragraph đã hoàn thiện tương đương Line.

### 2.5. Không có holdout writer mới

Người dùng đã xác nhận không có ảnh từ người viết mới. Rà soát metadata cả Word/Line/Paragraph: mỗi nguồn255 file, đều bao phủ các writer lịch sử; không phát hiện writer mới đủ điều kiện sơ bộ.

Chia lại các tập đã dùng, hoặc lấy ảnh khác của writer đã biết, không tự tạo test độc lập mới. Không tiếp tục hỏi người dùng về nguồn writer mới như thể chưa có thông tin này.

Nguồn: `reports/New_Holdout_Availability_20261110.md`.

## 3. Tiền xử lý và vocabulary

### 3.1. Pipeline ảnh Line

1. Đọc InkML và lấy đúng nhóm nét cùng nhãn `Tg_Truth`.
2. Raster hóa nét tuyệt đối XY thành ảnh grayscale, nền trắng; cấu hình được kiểm toán gồm chiều cao64, padding6 và stroke2 ở bước dựng ảnh.
3. Chuẩn hóa nhãn Unicode NFC.
4. Khi nạp vào mô hình: resize giữ tỉ lệ bằng BICUBIC, fit trong canvas **64×1024**.
5. Căn trái theo chiều ngang, căn giữa theo chiều cao; pad trắng bên phải.
6. Đưa pixel về `[0,1]`, tensor `[B,1,64,1024]`.

Hàm tham chiếu của các thí nghiệm mới: `scripts/diagnose_dense_memory.py::load_image`.

Không thay bằng loader Word dùng căn giữa ngang/LANCZOS mà không thiết kế thí nghiệm mới. Không mô tả pipeline có normalization mean/std kiểu ImageNet khi code hiện tại chia255.

### 3.2. Vocabulary ký tự

| Thành phần | Giá trị |
|---|---|
| File | `data/processed/line/vocab.json` |
| Tổng token attention | 278 |
| Ký tự thường | 274 |
| PAD | 0 |
| SOS | 1 |
| EOS | 2 |
| UNK | 3 |
| CTC blank | 278 |
| Số lớp CTC | 279 |

274 ký tự thường không có nghĩa tiếng Việt có274 chữ cái. Vocabulary bao gồm các ký tự xuất hiện trong corpus, dấu câu, chữ số, khoảng trắng và các biến thể Unicode phù hợp.

Giữ nguyên dấu, chữ hoa/thường và khoảng trắng theo annotation/metrics; không tự lowercase hoặc bỏ dấu để làm đẹp điểm.

## 4. Kiến trúc thực tế

### 4.1. Sơ đồ tổng quát của model contextual CTC đã huấn luyện

```text
Ảnh dòng grayscale64×1024
           |
     DenseNet V2 tùy chỉnh
           |
     F: [B,256,4,256]
       /                 \
mean theo height       Residual Visual Refinement
       |                         |
X: [B,256,256]           avgpool ngang256→64
       |                         |
LayerNorm + BiGRU         2D positional encoding
 + projection + residual          |
       |                  memory4×64=256tokens
    CTC head                      |
 [B,256,279]              Transformer Decoder
       |                 + SOS/tiền tố ký tự
ứng viên/score CTC                 |
       \                 logits[B,L,278]
        \                         /
          candidate union + chấm điểm
                       |
                chuỗi văn bản
```

DenseNet là visual encoder. Không có một Transformer Encoder riêng trong pipeline chính được mô tả ở đây; thành phần Transformer là **decoder có causal self-attention và cross-attention**.

### 4.2. DenseNet V2

Backbone tùy chỉnh, không phải DenseNet-121 chuẩn hoặc DenseNet pretrained ImageNet được nạp nguyên bản.

- Stem: convolution7×7 stride2,48 channels, BN, GELU, maxpool2.
- Ba Dense Blocks, mỗi block4 layer, growth rate96.
- Dense layer trong code: BN → GELU → Conv3×3; nối đặc trưng theo channel.
- Hai transition giảm channel một nửa; V2 dùng pooling `(2,1)` để giảm height và giữ width.
- Projection1×1 về256 channels.

| Vị trí | Shape với ảnh64×1024 |
|---|---|
| Input | `[B,1,64,1024]` |
| Sau stem | `[B,48,16,256]` |
| DenseBlock1 | `[B,432,16,256]` |
| Transition1 | `[B,216,8,256]` |
| DenseBlock2 | `[B,600,8,256]` |
| Transition2 | `[B,300,4,256]` |
| DenseBlock3 | `[B,684,4,256]` |
| Projection | `[B,256,4,256]` |

Mã: `models/densenet_backbone.py`, `models/densenet_backbone_v2.py`.

### 4.3. Visual refinement và memory Transformer

Module residual visual refinement gồm GroupNorm, depthwise convolution ngang kernel 7, nhánh dilation 2, GELU và mixer1×1:

```text
F_refined = F + 0.25 × tanh(g_refine) × delta(F)
```

Gate khởi tạo0 để giữ hành vi model gốc. Tiếp theo adaptive average pooling ngang từ256 xuống64 cột, giữ4 hàng; thêm positional encoding2D rồi flatten thành256visual tokens có dimension256.

CTC của model trước cầu nối47 vẫn đọc F gốc, không đọc F_refined. CE và CTC vẫn cùng tác động lên backbone qua các đường gradient khác nhau.

Mã: `models/hybrid_model_v2_visual_refinement.py`, `models/hybrid_model_v2.py`.

### 4.4. Transformer Decoder

- Embedding dimension256, nhân embedding với√256.
- Sinusoidal positional encoding1D, tối đa512 vị trí trong cấu hình model.
- 4decoder layers,8 heads/layer, FFN dimension1024.
- Dropout0,1; GELU; Pre-LN (`norm_first=True`), final LayerNorm.
- Bool causal mask và target padding mask.
- Output projection sang278 token.
- Teacher forcing khi train; tự sinh tiền tố khi attention greedy/beam inference.
- Giới hạn decode thường dùng180 bước, khác với max positional length512.

Mã: `models/transformer_decoder.py`, `models/positional_encoding.py`.

### 4.5. Nhánh CTC ban đầu và contextual CTC

Nhánh ban đầu: mean theo height của F, rồi linear classifier; giữ256 frame ngang.

Thí nghiệm44 bổ sung:

```text
X = mean_height(F), layout[B,T=256,C=256]
R = Linear(BiGRU(LayerNorm(X)))
X_context = X + tanh(g_ctc) × R
CTC_logits = CTCHead(X_context)
```

BiGRU có128 hiddenunits mỗi chiều, một layer, dropout 0; projection về256. Tổng phần thêm362.753 tham số. Dùng nativeGRU để hỗ trợ backward khi risk scorer chạy `eval()` nhưng vẫn có autograd.

Gate 0 là identity ban đầu. Trọng số GRU có thể nhận gradient0 từ đường gated residual ở bước đầu, nhưng gate có gradient; khi gate rời0, nhánh bắt đầu học. Không gọi đây là lỗi mất gradient.

Contextual CTC đã có bằng chứng A/B lặp ba seed; không đồng nhất bằng chứng này với prototype cầu nối47.

Mã: `scripts/contextual_ctc_adapter.py`, `scripts/controlled_contextual_ctc.py`.

### 4.6. Cầu nối memory đang thử ở notebook 47

Tái sử dụng residual CTC đã học:

```text
Delta_ctc = ctc_context(X) - X
F_memory = F + tanh(g_memory) × broadcast_height(Delta_ctc)
```

Sau đó vẫn qua visual refinement/pooling/PE cũ. Chỉ thêm **một scalar gate** mới, khởi tạo0.

- A: gate memory frozen0, bypass phần tính context thêm cho memory.
- B: memory bridge active/trainable từ0.
- Contextual CTC vẫn active/trainable ở cả A/B.
- CTC đọc F gốc; bridge không sửa F tại chỗ.
- CTC logits bất biến với bridge khi so cùng F/cùng weights; sau fine-tuning shared weights có thể đổi, nên không đảm bảo CTC vẫn giữ nguyên chất lượng.

Prototype không bổ sung GRU thứ hai về mặt tham số, nhưng có thêm phép gọi GRU trên đường memory, nên có chi phí tính toán.

Mã: `scripts/contextual_memory_bridge.py`, `scripts/controlled_contextual_memory_bridge.py`.

## 5. Hàm mất mát và lịch huấn luyện gần đây

### 5.1. Loss nền đang giữ ở notebook 47

```text
L_base = 0.75 L_CE_EOS3
       + 0.25 L_suffix_CE
       + 0.10 L_CTC
       + 0.05 L_alignment_KL

L_total = L_base + 0.4259608348078165 L_CER_risk
```

- `L_CE_EOS3`: CE trên tiền tố sạch, EOS được weight3, PAD bị bỏ qua; chuẩn hóa theo tổng weight hợp lệ.
- `L_suffix_CE`: CE tập trung suffix sau khoảng1/4 đầu reference, bao gồm EOS, để chú trọng nội dung về sau. Đây là suffix trên prefix sạch ở cấu hình hiện tại.
- `L_CTC`: CTC trên frame256, blank278; loại special tokens của attention khỏi label CTC.
- `L_alignment_KL`: target là occurrence posterior CTC điều kiện theo nhãn train từ teacher A35, gộp256 frame→64 cột, smooth lân cận0,25/0,5/0,25. So với cross-attention layer cuối, trung bình heads và cộng chiều cao; không dùng EOS trong target ký tự.
- `L_CER_risk`: expected character edit cost xấp xỉ trên tập ứng viên hữu hạn.

Target alignment là **pseudo-alignment**, không phải bounding box ký tự được con người gán nhãn.

### 5.2. Sequence risk

Với8ứng viên cache cho mỗi ảnh train:

```text
c_i = Levenshtein(reference, candidate_i) / số_ký_tự_reference
q_i = softmax(score_i / temperature), temperature=1
mean_c = trung bình số học của các c_i
L_CER_risk = sum_i q_i × (c_i - mean_c)
```

Chi phí `c_i` detached; gradient đi qua scorer attention/CTC. Risk loss đã centered nên có thể âm; không suy ra lỗi lập trình chỉ từ loss risk âm.

Cache đối chứng dùng nguồn A39; B48 dùng cache sinh một lần từ frozen A47. Mỗi cache đủ4.433 ảnh train, tối đa8ứng viên/ảnh. Ứng viên được cache cố định, nhưng scorer dùng model hiện tại và có gradient. Risk forward chạy `eval()` để tắt dropout/BN updates nhưng **không** dùng `no_grad()`.

Đây là expected-CER trên N-best support hữu hạn, không phải tối ưu trực tiếp CER toàn không gian chuỗi hoặc phương pháp đảm bảo WER giảm. Notebook41 đã cho thấy CER giảm nhưng WER có thể tăng.

Mã: `scripts/sequence_risk.py`, `scripts/sequence_risk_costs.py`, `scripts/contextual_alignment_training.py`.

### 5.3. Hyperparameters cần dùng khi mô tả các A/B mới

| Thành phần | Cấu hình |
|---|---|
| Microbatch | 1 ảnh |
| Gradient accumulation | 4 |
| Optimizer | AdamW |
| LR shared | 1e−5 |
| LR visual refinement | 2e−4 |
| LR contextual CTC | 2e−4 |
| LR memory bridge mới | 2e−4, chỉ trainable ở B47 |
| Weight decay | 0 |
| Precision | FP32 |
| Gradient clipping | global norm1 |
| Ngân sách mỗi nhánh | 2 epoch,2.218optimizer updates |
| Seed sampler / dropout | 42 /143 cho A/B chính gần đây |
| Sampler | cân bằng nhóm độ dài với alpha 0,45 |
| Nhóm chiều dài | ≤30,31–60,61–90,>90 ký tự |
| Lựa chọn checkpoint | epoch 2 cố định, không chọn best epoch riêng cho A/B |

Sampler phối trộn phân bố độ dài gốc và phân bố đồng đều bốn nhóm, giữ số draw/epoch bằng số ảnh train; có thể lặp một số ảnh ở nhóm ít mẫu. Accumulation4 không biến BatchNorm thành batch4: BN vẫn hoạt động theo microbatch1 trong base forward.

Các epoch ở từng stage là **fine-tuning nối tiếp**, không phải toàn bộ quá trình học chỉ có2 epoch. Muốn tính tổng compute toàn dự án phải cộng đúng các stage và diagnostic, không suy từ một notebook.

## 6. Giải mã và candidate union

Phải phân biệt:

1. **Attention greedy:** autoregressive argmax từ SOS, dừng EOS/giới hạn.
2. **CTC greedy:** argmax frame, gộp ký tự lặp liên tiếp rồi bỏ blank; không phải attention greedy.
3. **Attention N-best + CTC rescoring:** sinh ứng viên từ attention rồi dùng CTC chấm lại; không đồng nghĩa joint CTC prefix search.
4. **Joint CTC prefix:** dùng thông tin CTC trong quá trình tìm kiếm.
5. **Candidate union:** hợp các nguồn ứng viên, rồi chấm lại bằng quy tắc thống nhất.

Các thí nghiệm từ notebook 37 dùng union gồm các path từ joint, attention và CTC, cộng greedy, loại trùng; tối đa khoảng26 path trước/qua dedup theo cấu hình. Không phải mọi ảnh có đúng26 path.

Scorer cố định cho các thí nghiệm gần đây:

```text
score(y) = [0.5 log P_attention(y|x) + 0.5 log P_CTC(y|x)] / LP(n,0.8)
           - 5 × I(chưa kết thúc EOS)

LP(n,alpha) = ((5 + max(1,n))/6)^alpha
```

Generation CTC beam có pruning xấp xỉ; score CTC cuối được tính bằng exact dynamic programming trên path khả thi. “Exact CTC score” không có nghĩa search toàn cục exact.

Ranking score không phải confidence đã hiệu chuẩn hoặc xác suất phần trăm đúng. Không sử dụng ground-truth/reference length để chọn candidate trong inference. Oracle có dùng nhãn chỉ để phân tích, không được báo như chất lượng nhận dạng thực tế.

Mã: `scripts/ctc_candidate_union.py`, `scripts/evaluate_candidate_union.py`, `models/ctc_attention_beam_v2.py`, `models/ctc_prefix_search.py`.

## 7. Chỉ số và cách diễn giải kết quả

### 7.1. Corpus CER, WER và Exact Match

```text
CER(%) = 100 × sum(S_char + D_char + I_char) / sum(N_char_reference)
WER(%) = 100 × sum(word_edits) / sum(N_whitespace_units_reference)
ExactMatch(%) = 100 × số_dòng_khớp_toàn_bộ / số_dòng
```

Tính trên tổng lỗi/tổng denominator toàn corpus; không lấy trung bình CER từng dòng. NormalizeNFC trước metrics; CER và Exact giữ nguyên khoảng trắng. WER dùng `.split()`.

CER/WER là error rates và có thể vượt100% khi insertion nhiều. Không đổi CER 15,35% thành phát biểu “accuracy84,65%” nếu chưa định nghĩa rõ loại accuracy. Không đổi WER thành tỷ lệ từ đúng đơn giản.

### 7.2. Lỗi cấu trúc và chữ số

- `S/D/I`: substitution/deletion/insertion trong một optimal Levenshtein alignment.
- Tie-break metrics: match → substitution → deletion → insertion.
- `D_end`: deletion tại một phần ba cuối reference, **khác** trailing deletion sau ký tự khớp cuối cùng.
- Digit edits: S/D theo ký tự reference thuộc nhóm số, I theo ký tự prediction; phụ thuộc alignment.
- Validation hiện có1.137reference digits. Không coi477edit chữ số là477 ảnh sai hoặc đổi trực tiếp thành accuracy chữ số.
- Tìm thấyEOS 100% không chứng minh nội dung kết thúc đúng lúc.

Mã chuẩn: `src/research_metrics.py`, `scripts/sequence_risk_replication_summary.py::number_edits`.

### 7.3. Khoảng tin cậy và lặp seed

Paired bootstrap so sánh trên cùng ảnh, theo dòng hoặc writer. Δ quy ước **B−A**; âm tốt hơn với CER/WER. Resamplingwriter hỗ trợ xét cụm người viết nhưng không đo biến thiên trainingseed và không biến validation tái sử dụng thành test mới.

Lặpseed báo mean và sampleSD của **paired deltas**, không pool ba lần cùng 35 writer thành105 writer độc lập. Ba seedsampling/dropout từ một nguồn không đo toàn bộ bất định initialization/pretraining.

“Giảm0,5 điểm phần trăm” khác “giảm tương đối0,5%”. Ví dụ CER 23,9517%→17,0751% là giảm6,8766 điểm %, tương đối khoảng28,71%.

## 8. Lịch sử phát triển: nên trình bày theo câu hỏi nghiên cứu

### 8.1. Nhóm notebook01–33

| Nhóm | Vai trò chính | Cách dùng trong khóa luận |
|---|---|---|
| 01–03 | Kiểm tra InkML, Word, khởi tạoLine | Chuẩn bị dữ liệu và hướng curriculum ban đầu |
| 04–07 | EOS-weightedCE, DenseNetV2, CTC | Phát triển baseline lai |
| 08–19 | Masking, CTC length, HeightGate, length balancing, attention/deletion/overfitdiagnostic | Thí nghiệm phân tích; không coi mọi biến thể đều thành công |
| 20–22 | Fine-tune và segment→line | Dùng artifacts corrected khi có; một số metrics lịch sử đã được sửa |
| 23–25 | HeightFusion và Residual Visual Refinement | Ablation kiến trúc; lợi ích refinement nhỏ trong A/B |
| 26–29 | Kiểm toán ảnh/nhãn, scratch/transfer, grounding/BN | Bằng chứng kiểm soát pipeline; so scratch/transfer có ngân sách khác nhau |
| 30–33 | N-best/rescoring, search theo độ dài, S/D/I, coverage | Nút thắt tìm kiếm và lỗi bỏ sót |

Mốc validation lịch sử cùng checkpoint refinement: attention greedy CER 55,7848%/WER 81,2092%; length-aware rescoring CER 46,9883%/WER 71,7931%. Đây là số validation gồm phần đã dùng tuning/checkpoint selection, không phải independent test.

Nguồn: `reports/DenseNet_Transformer_Audit_20261107.md`. Không lấy mọi output notebook cũ làm ground truth; có bản copy, cell lỗi lịch sử và checkpoint không bảo toàn đúng epoch.

### 8.2. Notebook34–38: biểu diễn, alignment và decoding

| Notebook/hướng | So sánh và phạm vi | Kết quả chính | Kết luận |
|---|---|---|---|
| 34: memory4×128 | Full validation, attentiongreedy, A4×64/B4×128 | CER 54,1334%→52,0213%; WER 79,8840%→77,1974% | Không đạt guard deletion cuối dòng |
| 35: prefixrecovery | Full validation, joint cố định | A sạch37,8601/63,5159; B prefixnoise37,9114/63,5262 (CER/WER%) | Prefixnoise không hơnA |
| 36: CTC-guided alignment | Full validation, joint cố định | A36,8625/62,1700; B36,5177/61,8025 | Có lợi ích nhỏ, chưa đạt ngưỡng1 điểm CER đã đăng ký |
| 37: candidateunion | Confirmation988 dòng/28 writer, checkpoint B36 | Joint36,1512/61,5256→union30,8179/59,2449 | Đạt tiêu chí decoder,28/28 writer cải thiệnCER |
| 38: frozenunion | Test lịch sử1.634 dòng/60 writer, config khóa | Joint34,3962/59,0935→union28,7128/57,0208 | Hồi quy lịch sử, không phải test độc lập mới |

Notebook37 dùng development241 dòng/7 writer để khóa weight0,5, rồi confirmation988 dòng/28 writer. Gộp cả1.229validation: jointCER 36,5177%→union31,3355%, WER 61,8025%→59,6956%. Không thay kết quả confirmation bằng số gộp chứa development.

B36 được dùng làm nguồn nghiên cứu decoding; việc đó không biến thí nghiệm alignment36 thành “đạt gate”. Thành công37 là bằng chứng cho cơ chế ứng viên/decoding trên checkpoint ấy.

### 8.3. Hai mốc test phải phân biệt

| Mốc | Dữ liệu | Baseline CER/WER% | Phương án CER/WER% | Cách gọi đúng |
|---|---|---:|---:|---|
| CTCprefix test08/11 | 1.634 dòng/60 writer, config khóa trước lượt test lúc đó | 45,1698 /69,1287 | 37,5077 /62,6513 | Lượt test độc lập của giai đoạn lịch sử đó |
| Frozenunion notebook 38 | Cùng tập test đã từng được xem, checkpoint/config khác | 34,3962 /59,0935 | 28,7128 /57,0208 | Benchmark hồi quy trên test lịch sử |

Không viết notebook 38 là test mới chưa thấy. Không đặt sốvalidationA46=15,3509% cạnh test37,5077% hoặc28,7128% rồi tính mức cải thiện như cùng protocol/dữ liệu.

Nguồn: `reports/Locked_Test_CTC_Prefix_Results_20261108.md`, `reports/Locked_Legacy_Regression_Results_20261110.md`.

### 8.4. Notebook39–46: các A/B training với union cố định

Các hàng dưới đây dùng full validation1.229 ảnh, trừ phần lặp seed được ghi riêng; mỗi A/B có nguồn riêng. Số dạngCER/WER đều là phần trăm.

| NB | Can thiệp | A CER /WER | B CER /WER | Kết luận |
|---|---|---:|---:|---|
| 39 | Nét chữ stroke-blend | 29,1041 /57,6302 | 29,0958 /57,6975 | Không đạt gate |
| 40 | Thêm CER sequence-risk | 27,6555 /56,3102 | 26,0805 /55,7822 | Đạt ởseed 42; cần lặp |
| 41 | LặpNB40 với2 seed mới | Xem bảngseed dưới | Xem bảngseed dưới | CER tốt hơn3/3,WER xấu hơn ở2 seed; gate tổng hợp thất bại |
| 42 | CER-risk vs0,5CER+0,5WER-risk | 26,0805 /55,7822 | 27,3656 /55,9634 | Mixed-risk cấu hình này không đạt |
| 43 | CacheA39 cũ vs cacheB40 refresh1lần | 24,8216 /54,6433 | 24,6880 /54,5657 | Chênh nhỏ,CI chứa0, không đạt |
| 44 | CTC context frozen/bypass vs BiGRUcontext | 23,9517 /53,7685 | 17,0751 /46,3713 | Đạt seed 42, lợi ích lớn |
| 45 | LặpNB44 với2 seed mới | Xem bảngchi tiết dưới | Xem bảngchi tiết dưới | Cả3 seed đạt gate |
| 46 | AlignmentKL 0,05 vs0,20 | 15,3509 /42,2973 | 15,3951 /42,2870 | TăngKL không đạt |

Các số qua notebook không phải đường học của một thí nghiệm cùng nguồn/ngân sách. Từ source→A/B thường có thêm adaptation. Chỉ chênh B−A trong đúngcặp mới trực tiếp kiểm can thiệp đã định; không quy toàn bộ cải thiện nhiều stage cho một ý tưởng.

## 9. Hai lần lặp seed và ý nghĩa đối với kết luận

### 9.1. Sequence-risk notebook 40/41

| Seed | A CER | B CER | ΔCER | A WER | B WER | ΔWER |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 27,6555 | 26,0805 | −1,5751 | 56,3102 | 55,7822 | −0,5280 |
| 1337 | 25,9027 | 24,5245 | −1,3782 | 55,5855 | 55,8339 | +0,2485 |
| 2026 | 26,4957 | 25,4027 | −1,0930 | 55,3991 | 55,5078 | +0,1087 |

Mean paired ΔCER−1,3487 điểm %, sampleSD0,2424. Digit edits tăng lần lượt14/19/8 ở B. Vì WER tăng ở hai seed, không kết luận sequence-risk tự nó bảo đảm cải thiện toàn diện.

### 9.2. Contextual CTC notebook 44/45 — kết quả mạnh nhất về can thiệp kiến trúc

| Seed sampler/dropout | A CER | B CER | ΔCER | A WER | B WER | ΔWER |
|---|---:|---:|---:|---:|---:|---:|
| 42 /143 | 23,9517 | 17,0751 | −6,8766 | 53,7685 | 46,3713 | −7,3972 |
| 1337 /1438 | 22,5712 | 17,0382 | −5,5330 | 53,5925 | 46,7026 | −6,8899 |
| 2026 /2127 | 23,3468 | 16,7327 | −6,6141 | 53,4010 | 45,7190 | −7,6820 |

Mean paired ΔCER=**−6,3412 điểm %**, sampleSD=**0,7121**.  
Mean paired ΔWER=**−7,3230 điểm %**, sampleSD=**0,4012**.

| Seed | D A→B | D_end A→B | Digit edits A→B | Mean inferenceB/A |
|---|---:|---:|---:|---:|
| 42 | 8.752→4.684 | 3.578→1.769 | 881→605 | 1,05545× |
| 1337 | 7.449→4.323 | 3.218→1.647 | 915→586 | 1,02499× |
| 2026 | 8.003→4.279 | 3.443→1.682 | 879→544 | 1,00033× |

Mỗi seed có35/35 writer cải thiện cảCER và WER. CI95 ΔWER theo writer lần lượt:

- Seed42: `[−8,5424; −6,2532]`điểm %.
- Seed1337: `[−7,7453; −5,9684]`điểm %.
- Seed2026: `[−8,6498; −6,7383]`điểm %.

Cảba seed đạt các guard đã đăng ký. Tuy nhiên, cùng A43start và contextinitializationseed 42; chỉ sampling/dropout thay đổi. Không gọi là ba mô hình train từ đầu độc lập hoặc xác nhận trên người viết mới ngoài dữ liệu hiện có.

Nguồn: `reports/Contextual_CTC_Replication_Results_20261114.md`, `runs/contextual_ctc_replication_review_20261114/verified_results.json`.

## 10. Kết quả notebook46: alignment KL0,05 so với0,20

### 10.1. A/B alignment

| Chỉ số | A KL 0,05 | B KL 0,20 |
|---|---:|---:|
| CER (%) | 15,3509 | 15,3951 |
| WER (%) | 42,2973 | 42,2870 |
| Character edits | 12.865 | 12.902 |
| Word/whitespace-unit edits | 8.171 | 8.169 |
| S | 7.966 | 7.968 |
| D | 3.851 | 3.901 |
| I | 1.048 | 1.033 |
| D_end | 1.496 | 1.500 |
| Digit edits | 477 | 484 |
| Exact dòng | 27/1.229 | 28/1.229 |

ΔCER=+0,0441496 điểm %; ΔWER=−0,0103530 điểm %. CI95 writer ΔCER`[−0,0515;+0,1496]`, ΔWER`[−0,1903;+0,1878]`: đều chứa0.

WERB thấp hơnA đúng2 lỗi từ nhưng không đạt mức giảm0,5 điểm % đã chốt. CER/deletion/chữ số tăng. **Không chọnB vì WER điểm ước lượng nhỉnh hơn rất ít.**

A46 so với nguồn B44 cải thiện CER 1,7242 điểm % và WER 4,0739 điểm % sau thêm training. Đây là lợi ích chung của adaptation dưới đối chứng; không chứng minh tăngKL là nguyên nhân.

### 10.2. Nút thắt còn lại ở A46

| Đường giải mã | CER (%) | WER (%) |
|---|---:|---:|
| Attention greedy | 44,9300 | 69,0185 |
| CTC greedy | 15,9487 | 45,7811 |
| Union primary | 15,3509 | 42,2973 |

Union vẫn có ích so với CTC greedy. Không bỏ Transformer khỏi đề tài chỉ vì CTC greedy cóCER tốt hơn attention greedy.

OracleCER hữu hạn trong pool A46=14,0252%, selectorgap1,3257 điểm %. Chỉ41 dòng có candidate hoàn toàn đúng, selector đạt27 dòng. Dò reranker trong pool cũ không xử lý phần lớn lỗi còn lại.

Lossalignment100 update cuối giảm1,1476→1,0654 ở B nhưng primary không tốt hơn. Không dùng surrogate loss để thay kết luận nhận dạng.

Nguồn: `reports/Contextual_Alignment_Weight_AB_Results_20261114.md`, `runs/contextual_alignment_review_20261114/verified_results.json`.

## 11. Kết quả notebook47 đã hoàn tất, cập nhật15/11/2026

Cả hai nhánh cùng khởi tạo từ A46, giữ contextual CTC active/trainable. A giữ bridge frozen0/bypass; B có bridge active/trainable. Đủ2epoch/2.218update mỗi nhánh và1.229prediction union; notebook không có output lỗi.

| Chỉ số | A | B |
|---|---:|---:|
| CER (%) | 14,7782 | 14,7519 |
| WER (%) | 40,6357 | 40,4649 |
| Character edits | 12.385 | 12.363 |
| Word/whitespace-unit edits | 7.850 | 7.817 |
| D | 3.660 | 3.629 |
| D_end | 1.425 | 1.416 |
| Digit edits | 395 | 400 |
| Exact dòng | 31/1.229 | 32/1.229 |

ΔCER B−A=−0,0263điểm phần trăm; CI95 theo writer `[−0,0725; +0,0248]`, chứa0.
ΔWER=−0,1708điểm phần trăm; CI95 theo writer `[−0,3088; −0,0124]`, âm. CI theo dòng của ΔWER cũng âm.

B có tín hiệu WER nhỏ, không phải “mọi CI đều chứa0”. Tuy vậy, **không đạt gate tổng thể** vì mức giảm WER thấp hơn0,5điểm phần trăm và digit edits tăng5. Giữ A47 làm nguồn tiếp; không tự promote hoặc chọn B chỉ theo điểm thấp hơn.

Gate A giữ0; gate B kết thúc khoảng0,00494143 và có gradient, nên không phải quên bật bridge. Mean full union latency A5,2473s/B5,7102s, tỷ lệ1,08820×, bỏ2warmup mỗi nhánh; peak training dưới3GiB.

Attention greedy A có CER43,9921%/WER68,0453%; B43,9336%/68,1126%. CTC greedy A15,3414%/43,8762%; B15,3390%/43,8555%. Finite-pool oracle CER A13,4298%/B13,4477% không phải chất lượng inference thực tế.

A47 so với A46 giảm CER0,5728điểm phần trăm và WER1,6617điểm phần trăm sau thêm training; không quy phần cải thiện chung cho bridge vì A đã bypass.

Báo cáo: `reports/Contextual_Memory_Bridge_AB_Results_20261115.md`.
Proof: `runs/contextual_memory_bridge_review_20261115/verified_results.json`, xác nhận provenance, metrics/CI/selector tính lại và run gốc nguyên vẹn.

### 11.1. Nguồn tiếp theo và giới hạn

A47: `runs/contextual_memory_bridge_ab_20261114/A/epoch_02.pt`.
SHA256: `188133078e92075015535acea244b915bafa1274aa5dfc9d8e373f88fbce6bba`.
Model kind: `DenseNetTransformerContextualMemoryBridge-v1`; context active=True, memory bridge active=False, bridge gate0, alignment KL0,05.

Một paired seed trên validation tái sử dụng, không có fresh independent test. Pipeline inference legacy vẫn không tự thay đổi.

### 11.2. Hướng mới: support CER-risk sinh từ frozen A47

Trước notebook48, cache huấn luyện vẫn từ A39. Diagnostic ngày15/11 dùng32ảnh/32writer train với cùng scorer A47, không optimizer update:

| Train32, cùng scorer | Old A39 support8 | Fresh A47 support8 |
|---|---:|---:|
| Selected corpus CER (%) | 18,0054 | 9,0253 |
| Selected corpus WER (%) | 42,4063 | 26,6272 |
| Exact dòng | 3 | 7 |
| Mean effective candidates | 2,9241 | 6,1747 |
| Mean norm λ×risk gradient, train8 | 0,2417 | 0,8322 |

Hai support trùng trung bình0,3125path/ảnh. Risk cũ vẫn có gradient khác0 ở8/8mẫu, không kết luận nó hoàn toàn bão hòa. Score parity error tối đa3,88e−6.

Mức giảm trên train này là thay pool ứng viên khi chấm cùng model, **không phải kết quả validation hoặc model đã train bằng cache mới**. Gradient lớn hơn cũng không tự có nghĩa tốt hơn.

Smoke riêng8update mỗi nhánh đã qua full loss, gradient hữu hạn và memory dưới3GiB; không đo accuracy sau training. Weights bị bỏ. Tại giai đoạn diagnostic chưa có full cache/main training; cập nhật16/11: notebook48 đã hoàn tất, xem mục22.

Notebook43 từng refresh từ B40 không đạt. Câu hỏi mới dùng A47 đã có contextual CTC; cần nêu rõ khác biệt và vẫn phải kiểm A/B.

Protocol đã thực hiện ở48: A dùng support A39 cũ, B dùng support sinh một lần từ frozen A47. Cả hai cùng A47start, giữ loss/LR/2epoch/seed/decoder và bridge bypass. **Không gọi helper47 branchB để bật bridge trong thí nghiệm cache mới.** Gate WER giảm≥0,5điểm phần trăm, CI âm, CER/D/D_end/digits không tăng, latency≤2×A và peak dưới3GiB. Kết quả48 đạt gate ở pilot42; cần replication theo mục22.

Báo cáo: `reports/Contextual_Candidate_Refresh_Diagnostic_And_Plan_20261115.md`.
Proof diagnostic/smoke/verification nằm trong `runs/contextual_candidate_refresh_diagnostic_20261115` và `runs/contextual_candidate_refresh_training_smoke_20261115`.
## 12. Tính tái lập, kiểm toán và quy ước vận hành

- Mỗi thí nghiệm có protocol/config vàhash code/data/checkpoint/cache.
- Checkpoint chứa model,optimizer,RNG,epoch/cursor/update/phase,signature và metadata version phù hợp.
- Resume kiểm signature và environment; ghi checkpoint mỗi20 update và đổi phase.
- Logs chưa commit được cắt về checkpoint khiresume.
- Train/validation mới dùng `tqdm.auto`, total/cursor/ETA và metrics, theo yêu cầu người dùng.
- Phần cuối notebook có ảnh,nhãn,câuA/B vàCSV; preview ngẫu nhiên seedcố định, không chọn câu đẹp.
- QA resume dùng bản sao; không tăng update chính ngoài ngân sách.
- Giữ code của runđã khóa; viết module/runner mới khi đổi kiến trúc hoặc protocol.
- `scripts/` chứa nhiều mở rộng model để tránh thay file `models/` đã được các protocol cũ glob/hash.
- Checkpoint có DenseNet–Transformer/CTC context/bridge khác nhau không nạp bằng cùng legacy class một cách tùy tiện.

Không chạy lại test để dò tham số. Không sửa checkpoint nguồn hoặc cache dùng chung. Trong lúc47đang chạy, không chỉnh file được protocol 47hash chỉ để làm đẹp log hoặc tài liệu.

### Môi trường đã ghi nhận

| Thành phần | Bản ghi môi trường gần đây |
|---|---|
| OS/shell | Windows,PowerShell |
| Python | 3.11.9 |
| PyTorch | 2.11.0+cu126 |
| NumPy | 2.1.3 |
| GPU | NVIDIA GeForce GTX1650,4 GiB trong máy QA |
| GRU | native backend cho eval-modeautograd |

Đây là môi trường thực nghiệm đã lưu, không phải một dependencylock đầy đủ hoặc lời khuyên cài đặt mọi máy bằng đúnglệnh này. `requirements.txt` không khóa mọi phiên bản; khi viết phần táilập nên lấy environment/runtime JSON tương ứng từng run.

## 13. Checkpoint và phả hệ quan trọng

| Mốc | Đường dẫn tương đối | SHA256 |
|---|---|---|
| Refinementbaseline lịch sử | `runs/line_v2_visual_refinement_full_ab_v1/branch_B/best_cer.pt` | `1bfb79215b54df6cec58f3a70154f6730a82e634923eb220eb740947ee71ba59` |
| Legacy B36 dùngcandidateunion37/38 | `runs/ctc_alignment_ab_20261109/B/epoch_02.pt` | `b451489cf03f57eb39a1418fbe9ea22eb0b1f0e4bfa55f91d9d7b218bc7203aa` |
| A39 | `runs/stroke_blend_ab_20261110/A/epoch_02.pt` | `e3d65c5d195744ecb53a5b0d737a16377ea1eff89e9ba4d1335e02ab0a0281d9` |
| B40 | `runs/sequence_risk_ab_20261111/B/epoch_02.pt` | `4804a0abffa2149d12db1c46ae0a0a470c4b297154568ae4903b9e4fba31ef72` |
| A43, nguồn44/45 | `runs/sequence_cache_refresh_ab_20261112/A/epoch_02.pt` | `c8d25a7a464899d5a0e002662285f4a153d5e4c63d364985e929433f8c3ec667` |
| B44 seed 42, nguồn46 | `runs/contextual_ctc_ab_20261113/B/epoch_02.pt` | `ade52f087a03f849e28bcef330b8c49f3024e497e7bfaa132cd43e35ee5e00d5` |
| A46, nguồn47 | `runs/contextual_alignment_ab_20261114/A/epoch_02.pt` | `ab6ad1bffde4b47b3e8d26be172e479dc1b397f694420e5544dd6dec61bf99a6` |
| A47, nguồn nghiên cứu sau47 | `runs/contextual_memory_bridge_ab_20261114/A/epoch_02.pt` | `188133078e92075015535acea244b915bafa1274aa5dfc9d8e373f88fbce6bba` |

Tóm tắt phả hệ phần mới:

```text
B36 → decoderunion37/38
        ↓ fine-tuning39: giữA39
A39 → CER-risk40: B40
  └→ lặp seed41 / mixed risk42: không dùng best seed
B40 → cache A/B43: giữ A43
A43 → CTC context44/45: giữ B44 seed42 làm nguồn đã chốt
B44 seed42 → KL weight46: giữ A46/KL0,05
A46 → memory bridge47: giữA47 control sau khi bridge không đạt gate
```

Sơ đồ bỏ qua một số bước lịch sử đầu. Một mũi tên không có nghĩa các số CER hai đầu so sánh nhân quả trực tiếp; kiểm A/B từng stage.

Legacy inference API `scripts/frozen_union_inference.py` dùng checkpoint B36/cấu hình đã khóa. Không tự cập nhật nó bằng A46 hoặc47. “Nguồn nghiên cứu hiện tại” và “pipeline inference đã khóa” là hai trạng thái khác nhau.

## 14. Bản đồ tài liệu để chatbot yêu cầu bổ sung khi cần

| Cần viết hoặc kiểm chứng | File nên đọc |
|---|---|
| Kiểm toán toàn dự án giai đoạn đầu | `reports/DenseNet_Transformer_Audit_20261107.md` |
| Conversion và split Line | `data/processed/line/prepare_report.json`; `runs/inkml_links_audit_20261107/source_links.json` |
| Khả năng tìm writer mới | `reports/New_Holdout_Availability_20261110.md` |
| Định nghĩa metrics | `src/research_metrics.py` |
| DenseNet, decoder và refinement | `models/densenet_backbone_v2.py`; `models/transformer_decoder.py`; `models/hybrid_model_v2_visual_refinement.py` |
| Candidate union và confirmation | `reports/Candidate_Union_Results_20261110.md` |
| Test lịch sử | `reports/Locked_Test_CTC_Prefix_Results_20261108.md`; `reports/Locked_Legacy_Regression_Results_20261110.md` |
| Sequence-risk và lặp seed | `reports/Sequence_Risk_AB_Results_20261112.md`; `reports/Sequence_Risk_Replication_Results_20261112.md` |
| Mixed risk và refresh cache | `reports/Mixed_Sequence_Risk_AB_Results_20261112.md`; `reports/Sequence_Cache_Refresh_AB_Results_20261113.md` |
| Contextual CTC qua ba seed | `reports/Contextual_CTC_Replication_Results_20261114.md`; `runs/contextual_ctc_replication_review_20261114/verified_results.json` |
| Alignment KL notebook 46 | `reports/Contextual_Alignment_Weight_AB_Results_20261114.md`; `runs/contextual_alignment_review_20261114/verified_results.json` |
| Diagnostic teacher và exposure | `reports/Contextual_Teacher_Alignment_Diagnostic_And_Plan_20261114.md` |
| Ý tưởng và QA cầu nối 47 | `reports/Contextual_Memory_Bridge_Diagnostic_And_Plan_20261114.md`; `reports/Contextual_Memory_Bridge_AB_Implementation_20261114.md` |
| Model và runner 47 | `scripts/contextual_memory_bridge.py`; `scripts/controlled_contextual_memory_bridge.py`; `scripts/train_contextual_memory_bridge_ab.py` |
| Kết quả 47 khi hoàn tất | `runs/contextual_memory_bridge_ab_20261114/comparison.json`; các file `A/status.json`, `B/status.json` trong cùng run |
| Ví dụ dự đoán | `runs/<run>/<branch>/union_epoch_02.jsonl`; CSV trong thư mục `prediction_previews/` |

`verified_results.json` là bằng chứng theo phạm vi của lần review, không tự bao phủ những lần training sau. `status.json` là tiến độ, không chứng minh accuracy. Thư mục mang tên `notebookXX_validation...` thường chứa **QA nhỏ**, không được nhầm với đánh giá khoa học trên toàn bộ validation.

## 15. Đóng góp có thể trình bày và kết luận chưa được phép

### 15.1. Những đóng góp phù hợp bằng chứng

1. Xây dựng và kiểm toán pipeline InkML → ảnh dòng → DenseNet–Transformer–CTC cho tiếng Việt, kiểm soát vocabulary, preprocessing, split và metrics.
2. Thiết kế các thí nghiệm có đối chứng về biểu diễn memory, alignment, mục tiêu huấn luyện và decoding; báo cáo cả kết quả không đạt.
3. Candidate union có xác nhận trên development và confirmation tách writer **bên trong validation lịch sử**.
4. N-best CER-risk cùng phân tích trade-off giữa CER, WER và chữ số qua lặp seed.
5. Residual BiGRU context cho CTC có lợi ích A/B rõ và lặp lại ở ba seed fine-tuning.
6. Quy trình provenance, hash, version checkpoint, resume và phân tích S/D/I, CI cùng giới hạn đánh giá.
7. Cầu nối47 không đạt gate; refresh support48 đạt gate WER trong một pilot, cần trình bày đúng giới hạn chưa replication của hướng refresh.

Không khẳng định mọi thành phần là thuật toán được công bố lần đầu. Đóng góp kỹ thuật trong phạm vi khóa luận khác với tuyên bố tính mới học thuật toàn cầu; cần rà soát nghiên cứu liên quan nếu muốn khẳng định novelty.

### 15.2. Những điều không được viết

- “Refresh support48 đã chứng minh ổn định qua nhiều seed” khi mới có pilot42; hoặc gán kết quả union cho attention greedy.
- “CER15,3509% trên test mới” hoặc “accuracy84,6491%” mà không định nghĩa loại accuracy.
- “Toàn hệ thống chỉ cần2epoch để đạt15%CER”, bỏ qua phả hệ fine-tuning.
- “Đã hoàn thành curriculum Word → Line → Paragraph”.
- “Đánh giá trên UIT-HWDB” khi dữ liệu Line hiện tại là ảnh raster từ VNOnDB.
- “DenseNet-121 pretrained ImageNet” khi backbone là cấu hình tùy chỉnh và nguồn trọng số khác.
- “Có Transformer Encoder” trong kiến trúc chính đang mô tả.
- “CTC đã hết nhược điểm” hoặc “Transformer không cần thiết” chỉ từ một phép so sánh greedy.
- “Oracle là chất lượng triển khai” hoặc “ranking score là confidence phần trăm”.
- “Ba seed là105writer độc lập” hoặc “CI bootstrap bao quát training variance”.
- “Tăng KL cải thiện model vì train loss giảm” khi primary của notebook46 không đạt.
- “Mô hình đã sẵn sàng nhận dạng hoàn toàn tự động, không cần kiểm tra”.
- Tuyên bố SOTA hoặc so trực tiếp với Google, TrOCR hay paper khác bằng số liệu khác split, preprocessing, tokenizer hoặc protocol.

## 16. Dàn ý khóa luận đề xuất

Điều chỉnh theo quy định trường; chưa có template chính thức của người dùng.

### Chương 1. Giới thiệu

Trình bày bài toán HTR tiếng Việt; khó khăn do dấu, biến thiên người viết và dòng dài; mục tiêu, phạm vi, đóng góp và cấu trúc khóa luận. Nêu rõ đầu vào là ảnh một dòng và dữ liệu ảnh được dựng từ InkML.

### Chương 2. Cơ sở lý thuyết và nghiên cứu liên quan

Giải thích dense connectivity; autoregressive Transformer Decoder; self-attention, cross-attention và masking; CTC, blank và tập alignment; joint scoring và candidate union; sequence-risk; CER/WER và độ bất định. Phân biệt CTC training, forced alignment, CTC beam và rescoring.

### Chương 3. Dữ liệu và phương pháp đề xuất

Mô tả nguồn VNOnDB, conversion, split, vocabulary và preprocessing; kiến trúc với tensor shapes; refinement và contextual CTC; loss, sampler và inference. Cầu nối47 chỉ được trình bày theo đúng trạng thái thực nghiệm, không tự coi là cải tiến đã thành công.

### Chương 4. Thiết kế thực nghiệm

Nêu môi trường, phả hệ checkpoint, ngân sách, seed, A/B, các tiêu chí chấp nhận, metrics và bootstrap. Tách development/confirmation, repeated validation và test lịch sử. Ghi rõ khác biệt ngân sách hoặc nguồn khởi tạo khi so sánh.

### Chương 5. Kết quả và thảo luận

Tập trung vào các câu hỏi: mở rộng pool ứng viên có giúp không? Sequence-risk có đồng thời giảm CER/WER không? Lợi ích contextual CTC có lặp lại không? Vì sao không chọn KL0,20? Còn những lỗi nào ở attention, CTC, chữ số và dòng dài? Nếu47 chưa hoàn tất, ghi là nghiên cứu đang thực hiện, không tạo bảng giả.

### Chương 6. Kết luận và hướng phát triển

Tóm tắt đóng góp theo bằng chứng. Nêu hạn chế do validation tái sử dụng, thiếu holdout mới, Exact Match còn thấp, ảnh raster khác ảnh scan, ngân sách GPU và số seed ít. Hướng phát triển gồm kiểm chứng47, lặp seed và đánh giá writer mới khi có điều kiện.

## 17. Bảng và hình nên chuẩn bị

| Đề xuất | Nguồn hoặc cách làm | Lưu ý |
|---|---|---|
| Bảng dữ liệu ba split | Mục2 và báo cáo prepare/audit | Ghi rõ Writer_ID metadata và chênh lệch200/201 |
| Hình InkML → ảnh → tensor | Mẫu thật và đúng pipeline | Không dùng vài ảnh đẹp để suy ra accuracy |
| Sơ đồ DenseNet–Transformer–CTC | Mục4 và source | Vẽ riêng nhánh CTC và nhánh memory |
| Bảng tensor shapes/hyperparameters | Mục4–5 | Phân biệt256frame CTC với256memory tokens |
| Bảng ablation34–46 | Mục8 | Không trộn decoder, split và checkpoint |
| Biểu đồ paired ΔCER/ΔWER qua ba seed | Mục9 | Mean±sample SD; không gọi SD là CI |
| Bảng S/D/I và chữ số | Mục9–10, proof JSON | Nêu denominator và định nghĩa alignment |
| Bảng test lịch sử riêng | Mục8.3 | Không đưa A46 validation vào cột test |
| Ảnh, nhãn và dự đoán | CSV preview có ID/seed | Có cả mẫu đúng/sai, nêu quy tắc chọn mẫu |
| Phân tích lỗi dấu, chữ số, dòng dài | Prediction JSONL và ảnh | Kết luận đúng mức bằng chứng định tính |
| Bảng notebook47 | Chỉ sau full training/validation | Không điền số giả hoặc số smoke thay kết quả |

Nếu vẽ đồ thị diễn tiến nhiều notebook, chú thích rằng các điểm thuộc nhiều stage và nguồn khởi tạo khác nhau, không gọi đó là learning curve của một lần train.

## 18. Tài liệu tham khảo khởi đầu

Các nguồn sau hỗ trợ phần lý thuyết và nghiên cứu liên quan; **không dùng kết quả của họ làm kết quả dự án**. Cần đối chiếu metadata theo chuẩn trích dẫn của trường trước khi xuất BibTeX cuối, không tự bịa DOI hoặc số trang.

1. Huang và cộng sự. *Densely Connected Convolutional Networks*. CVPR2017. [arXiv:1608.06993](https://arxiv.org/abs/1608.06993). Dùng cho nguyên lý DenseNet; backbone dự án là cấu hình tùy chỉnh.
2. Vaswani và cộng sự. *Attention Is All You Need*. 2017. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762). Dùng cho Transformer và attention; dự án kết hợp CNN với Transformer Decoder.
3. Graves, Fernández, Gomez, Schmidhuber. *Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks*. ICML2006. [PDF tác giả](https://www.cs.toronto.edu/~graves/icml_2006.pdf).
4. Kim, Hori, Watanabe. *Joint CTC-Attention based End-to-End Speech Recognition using Multi-task Learning*. 2016/2017. [arXiv:1609.06773](https://arxiv.org/abs/1609.06773). Nghiên cứu ASR, không phải kết quả HTR tiếng Việt của dự án.
5. Prabhavalkar và cộng sự. *Minimum Word Error Rate Training for Attention-based Sequence-to-Sequence Models*. Bản arXiv2017. [arXiv:1712.01818](https://arxiv.org/abs/1712.01818). Dự án thích nghi ý tưởng expected risk cho CER và support hữu hạn.
6. Puigcerver. *Are Multidimensional Recurrent Layers Really Necessary for Handwritten Text Recognition?* ICDAR2017. [PDF tác giả](https://jpuigcerver.net/pubs/jpuigcerver_icdar2017.pdf). Cơ sở nghiên cứu CNN và recurrent layers một chiều, không trực tiếp chứng minh cầu nối47.
7. Bouthillier và cộng sự. *Accounting for Variance in Machine Learning Benchmarks*. MLSys2021. [Proceedings](https://proceedings.mlsys.org/paper_files/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html). Cơ sở về biến thiên thí nghiệm; ba seed và các gate cụ thể là lựa chọn của dự án.
8. Ban tổ chức VOHTR2018. [Database & Tools](https://sites.google.com/view/icfhr2018-vohtr-vnondb/database-tools). Nguồn chính thức về HANDS-VNOnDB và InkML.
9. *A database of unconstrained Vietnamese online handwriting and recognition experiments by recurrent neural networks*. 2018. [Trang nhà xuất bản](https://www.sciencedirect.com/science/article/pii/S0031320318300141). Kiểm lại tác giả, volume và trang từ bản gốc trước khi hoàn thiện reference.

Không khẳng định đã xác định chính xác bản phát hành dataset địa phương chỉ từ sự trùng tổng số dòng. Khi viết phần dataset chi tiết, đối chiếu nguồn tải xuống và split notes của người dùng.

## 19. Thông tin người dùng còn cần cung cấp khi viết luận

- Tên trường, khoa, chuyên ngành; tên sinh viên, mã sinh viên; giảng viên hướng dẫn và năm học.
- Tên đề tài chính thức; template Word/LaTeX; số chương, số trang và quy định hình/bảng.
- Chuẩn trích dẫn và danh mục tài liệu trường yêu cầu.
- Phạm vi kết quả chốt để nộp: đến47 hay chờ thí nghiệm tiếp theo; thời điểm khóa kết quả.
- Nguồn phát hành VNOnDB địa phương; giải thích chênh lệch Writer_ID nếu đã có.
- Có cần phần ứng dụng/demo/deployment và ảnh giao diện thật không. Hiện chưa có bằng chứng một webapp hoặc dashboard hoàn thiện; không bịa giao diện.

Hỏi những thông tin này khi viết phần phụ thuộc, nhưng vẫn có thể triển khai dàn ý, lý thuyết và phương pháp từ bối cảnh đã có. Không bắt người dùng kể lại toàn bộ lịch sử nghiên cứu.

## 20. Prompt sẵn dùng cho chatbot tiếp nhận

Người dùng có thể gửi kèm file này và nội dung sau:

> Bạn là trợ lý học thuật hỗ trợ tôi viết báo cáo khóa luận tốt nghiệp bằng tiếng Việt. Hãy đọc toàn bộ file tổng hợp đính kèm và coi đây là bối cảnh dự án cùng các kết quả đã kiểm chứng theo phạm vi ghi trong file.
>
> Đề tài giữ DenseNet và Transformer Decoder là cốt lõi; dữ liệu chính là ảnh dòng raster hóa từ VNOnDB InkML. Nghiên cứu đã hoàn thành đến notebook50: tăng CTC loss0,3 không đạt gate tổng thể dù WER có tín hiệu giảm. Đã tạo notebook51 factorial support×CTC weight từ cùng A50; chưa có kết quả fullvalidation, probe trước không chứng minh kết hợp giúp accuracy. Không bịa số liệu, nguồn trích dẫn, kiến trúc, ứng dụng đã triển khai hoặc kết luận của thí nghiệm chưa hoàn tất.
>
> Trước hết, hãy xác nhận ngắn gọn bạn hiểu bài toán, dữ liệu, kiến trúc, các kết quả nổi bật và giới hạn đánh giá. Sau đó đề xuất dàn ý khóa luận phù hợp, hỏi những thông tin về biểu mẫu/trường còn thiếu khi cần, rồi hỗ trợ tôi viết từng chương theo yêu cầu.
>
> Khi viết, phải ghi đúng CER/WER/corpus aggregation, WER tách theo khoảng trắng, validation lịch sử so với test lịch sử, khác biệt checkpoint/ngân sách và ý nghĩa A/B. Không gọi CER15,3509% là test mới hoặc suy ra accuracy bằng100−CER. Các kết quả không đạt gate vẫn cần được phân tích trung thực.
>
> Nếu bạn không đọc được đường dẫn cục bộ trong tài liệu, hãy dùng nội dung tự chứa đã cung cấp; chỉ yêu cầu tôi gửi đúng báo cáo/JSON/source cần thiết khi cần thêm bằng chứng. Không giả vờ đã đọc file hoặc chạy mô hình. Notebook50 đã có fulltraining/validation; không nới gate sau khi xem kết quả hoặc dùng số đo train32/uniontrain8 như độ chính xác validation. Không tính tương tác bằng cách trừ các thí nghiệm khác checkpoint khởi tạo.

---

**Trạng thái chốt19/11:** đã có kết quả50 không đạt gate; đã có diagnostic và notebook51 factorial từ A50, chưa có kết quả fullvalidation factorial. Mục21–28 ghi lịch sử, mục29 ghi triển khai51. File này chỉ tổng hợp, không thay đổi code, checkpoint, cache hoặc tiến trình training đang chạy.

## 21. Cập nhật triển khai notebook48 — 15/11/2026

Đã tạo `notebooks/48_Contextual_CTC_Train_Support_Refresh_AB.ipynb` để kiểm tra hướng cache nêu trên. Các trạng thái trong mục21 dưới đây ghi tại ngày15/11, trước fullrun; kết quả hoàn tất16/11 được cập nhật ở mục22.

- Cùng khởi tạo A47 control; A dùng support A39 cũ, B dùng support A47 sinh một lần trước training. Context CTC bật, memory bridge đóng băng0/bypass ở cả hai; giữ loss, KL0,05, seed, optimizer và ngân sách.
- Ba bước: `RUN_CACHE=True` tạo đủ4.433 support; sau đó chỉ bật `RUN_TRAINING=True`; cuối cùng chỉ bật `RUN_VALIDATION=True`. Mỗi bước có tiến trình/ETA/resume; có ảnh và câu dự đoán A/B cùng CSV sau đánh giá.
- 32 support diagnostic đã kiểm tra được tái sử dụng, còn4.401 ảnh cần sinh mới. Chỉ cho training chính khi cache đủ và qua khóa hash.
- Run chính `runs/contextual_candidate_refresh_ab_20261115` bắt đầu từ0 cập nhật. Smoke QA nằm riêng, không phải20 cập nhật đầu của run chính.
- Báo cáo triển khai: `reports/Contextual_Candidate_Refresh_AB_Implementation_20261115.md`. Không dùng số đo train32 hoặc smoke kỹ thuật như bằng chứng cải thiện validation/test.

QA kernel thật đã hoàn tất: defaults/cache/resume21 trên bản sao qua; A model/optimizer khớp dung sai FP32 (max6,3534e−8), RNG chính xác; greedy/union2 ảnh mỗi nhánh và resume qua. Proof: `runs/notebook48_validation_20261115/validation.json`. Main vẫn0 cập nhật, cache32/4.433, không đọc test, không thay run lịch sử. Chỉ kết luận thí nghiệm cải thiện sau khi có fullrun.

## 22. Kết quả notebook48 và hướng tiếp — 16/11/2026

Đã hoàn thành cache4.433 mục và hai epoch/2.218update mỗi nhánh; full union validation1.229 dòng. A support A39, B support A47; cùng khởi tạo A47, context bật/bridge bypass, KL0,05. Kết quả primary:

| Chỉ số | A48 | B48 |
|---|---:|---:|
| CER (%) | 14,427368 | 14,411856 |
| WER (%) | 39,558961 | 39,051662 |
| S / D / I | 7.442 / 3.634 / 1.015 | 7.579 / 3.407 / 1.092 |
| D_end | 1.428 | 1.325 |
| Digit edits | 365 | 360 |
| Câu đúng hoàn toàn | 31 | 36 |

ΔWER−0,507299 điểm%, CI95 dòng[−0,810777;−0,214671], WriterID[−0,713696;−0,291497]. Đạt toàn bộ9guard ở seed42. ΔCER−0,015512 điểm%, CI95 WriterID[−0,207612;+0,220304] chứa0. D giảm227 nhưng S+I tăng214, nên chỉ giảm ròng13 lỗi ký tự; không khẳng định CER cải thiện đáng tin cậy. WER tốt hơn26/35 WriterID, CER24/35; đây là cùng35 người viết validation lịch sử đã tái sử dụng.

Lưu ý bộ giải mã B48: attention greedy CER43,8704%/WER67,5898%; CTC greedy CER14,9679%/WER42,5406%; full union14,4119%/39,0517%. Không dùng từ “greedy” chung chung hay gán metric union cho attention-only. Mean encode+union khoảng5,6443giây/ảnh, không phải tốc độ web production. Chưa đo riêng latency CTC-only.

B48 SHA256 `829972725dfdd90f10af5f4d3dfec05e45b6c5e15225b77be585116648b5843d`. Đối soát nguồn/code/data/images/hai cache/alignment/checkpoints/metrics/selector/bootstrap/logs qua; run gốc không đổi, không đọc test hoặc tự promote. Proof `runs/contextual_candidate_refresh_review_20261116/verified_results.json`; kết quả chi tiết `reports/Contextual_Candidate_Refresh_AB_Results_20261116.md`.

Ưu tiên là replication hai seed sampler/dropout1337/1438 và2026/2127, dùng seed42 có sẵn làm tham chiếu, cùng khởi tạo **A47**, không train tiếp từ B48, không sinh lại cache. Giữ mọi yếu tố khác và đánh giá epoch2/union cố định; báo paired delta mean/sampleSD, không chọn bestseed hoặc gộp thành105 writer độc lập. Protocol `reports/Contextual_Candidate_Refresh_Replication_Plan_20261116.md`; spec `runs/contextual_candidate_refresh_replication_research_20261116/next_experiment_spec.json`. Tại lượt nghiên cứu này mới lập kế hoạch; lượt triển khai tiếp được ghi ở mục23.

## 23. Triển khai notebook49 — 16/11/2026

Đã tạo `notebooks/49_Contextual_CTC_Cache_Refresh_Paired_Replication.ipynb`, run chính `runs/contextual_candidate_refresh_replication_20261116`. Hai seed1337/2026 có A/B, tổng bốn nhánh mới, mỗi nhánh2epoch/2.218 cập nhật. Dùng nguyên A47 và hai cache4.433 mục đã hoàn thành ở48. Không huấn luyện tiếp từ B48, không sinh cache mới hoặc đổi loss/decoder.

Giữ `QA_MODE=False`, `RUN_SEEDS=(1337,2026)` và đường dẫn mặc định. Bật `RUN_TRAINING=True`, `MAX_NEW_UPDATES=0`, Run All; khi cả bốn nhánh hoàn thành thì tắt training và bật `RUN_VALIDATION=True`, Run All. Có progress/ETA/resume, bảng từng seed/mean/sampleSD và ảnh/nhãn/dự đoán A/B/CSV. Checkpoint khóa thêm phiên bản thí nghiệm49 và seed/dropout để chặn nạp nhầm.

Mỗi seed phải đạt đủ chín guard48, cả ba seed phải đạt và mean paired ΔWER≤−0,5điểm%. Cùng35 WriterID validation được tái sử dụng, không phải105 người viết độc lập. Không tự promote hoặc đọc lại test. Các cập nhật QA nằm riêng; mọi nhánh main bắt đầu từ0. Chưa có kết quả fulltraining/validation49.

Chi tiết triển khai: `reports/Contextual_Candidate_Refresh_Replication_Implementation_20261116.md`. Protocol/spec nghiên cứu trước đó giữ nguyên hash và ghi trạng thái lịch sử lúc chưa triển khai; không hiểu các cờ `notebook_created=False` ở spec lịch sử là trạng thái hiện tại sau mục23.

QA cuối ngày16/11 đã qua: năm unit test; GPU smoke; kernel thật defaults/verify/resume cả ba seed trên bản sao (42:20→21,1337/2026:1→2 mỗi nhánh); model/optimizer parity với updater48 max3,2815e−8/RNGexact;20 training log đầu A/B khớp48 trong dung sai; greedy/union2 ảnh mỗi nhánh và resume qua. Chốt seed/version/bridge/primary/summary thiếu seed hoạt động. Tại thời điểm QA main0, run44–48 và hai cache không đổi. Proof `runs/notebook49_validation_20261116_verified/validation.json`. Bộ QA đã tách tiến trình nhẹ/torch nối tiếp sau lần đầu gặp giới hạn commit Windows; không thay lịch học hoặc protocol. Kết quả fullrun49 cập nhật ở mục24.

## 24. Kết quả notebook49 — 18/11/2026

Đã đối soát fullrun bốn nhánh mới1337/2026 và tham chiếu42 từ48, mỗi nhánh2epoch/2.218update, union cố định trên1.229ảnh/35WriterID validation lịch sử.

| Seed | A CER (%) | B CER (%) | ΔCER điểm% | A WER (%) | B WER (%) | ΔWER điểm% |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 14,427368 | 14,411856 | −0,015512 | 39,558961 | 39,051662 | −0,507299 |
| 1337 | 14,250770 | 14,126674 | −0,124096 | 39,372606 | 39,046485 | −0,326121 |
| 2026 | 13,965587 | 13,976326 | +0,010739 | 38,601304 | 38,311419 | −0,289885 |

Mean paired ΔCER−0,042956 điểm%, sampleSD0,071484; mean ΔWER−0,374435, sampleSD0,116481. **Không đạt gate replication**: hai seed mới chưa giảm WER0,5điểm%, seed2026 CER tăng9 lỗi và CI95 dòng ΔWER[−0,586118;+0,015421] chứa0. WriterCI ΔWER âm ở cả ba seed; D/D_end/digit edits giảm cả ba, nhưng S/I tăng cả ba. Không kết luận hoàn toàn không có tín hiệu, không nới guard hoặc gọi là cải thiện toàn diện đã xác nhận.

CTC greedy CER của B lần lượt14,9679/14,8211/14,5503%, attention greedy43,8704/43,4241/44,0995%; kết quả tốt ở bảng là union, không được gán cho attention-only. Oracle CER trên candidate đã sinh13,1077/12,9895/12,6829% chỉ là phân tích dùng reference.

Đã tính lại metrics/CI/selector/logs và kiểm version/seed/source/code/images/hai cache/alignment/2.218updates/bridge0/contextgradient; snapshot run48/49 nguyên vẹn. Không đọc test hoặc auto-promote. Proof `runs/contextual_cache_replication_review_20261118/verified_results.json`; báo cáo `reports/Contextual_Cache_Replication_Results_20261118.md`.

Nguồn tiếp **A48 control seed42**, SHA256 `101e91b25e0591cd2b2d0e001a3117006c1fbcf010e01a9e028b6498639e7237`; không lấy checkpoint seed2026 vì điểm thấp nhất hoặc fresh treatment. Đây là nguồn nghiên cứu, legacy inference không thay.

## 25. Diagnostic mới: supervised CTC weight0,1/0,3 — 18/11/2026

Đã cố định can thiệp trước probe: chỉ tăng supervised CTC loss0,1→0,3, giữ0,75CE+0,25suffixCE+0,05alignmentKL+CER-risk lambda0,4259608348078165, support A39/teacher A35, context active/bridge bypass, LR/kiến trúc/decoder. Không đổi weight0,5 trong union decoding.

Train32 từ32WriterID,2.216ký tự/507đơn vị khoảng trắng;8 mẫu đo gradient projection cuối backbone, eval mode. Mean norm0,75CE7,413949;0,1CTC0,376796;0,3CTC theo scale tuyến tính1,130388. Cosine mean+0,048524,6/8 không âm, hai mẫu âm nhẹ. Chỉ một nhóm tham số, không phải fullgradient sau clip hoặc chứng minh các mục tiêu hoàn toàn tương thích.

Sau8update/nhánh trên chính32ảnh này: CTC greedy nguồn CER10,0632%/WER32,5444%; A0,1 CER8,8448%/WER28,9941%; B0,3 CER8,7545%/WER28,5996%. B chỉ ít hơn A2 lỗi ký tự; attention greedy của cả hai kém source. Không gọi đây là cải thiện validation hoặc dùng probe chọn weight.

Technical gate qua: ba unit test, full loss hữu hạn/contextgradient/bridge0, control parity với updater48 max6,5952e−7 vàRNGexact, peak461.561.344byte. Có17 optimizer steps chỉ trong probe (8 mỗi nhánh+1 reference), trọng số bỏ sau chạy; main chưa bắt đầu. Metrics/gradient summaries và hash được verifier CPU tính lại; run48/49 không đổi, không inference validation/test mới.

Mã mới `scripts/contextual_ctc_weight_training.py`, `scripts/controlled_contextual_ctc_weight.py`, `scripts/diagnose_contextual_ctc_weight.py`; proof `runs/contextual_ctc_weight_diagnostic_20261118/verification.json`; spec `next_experiment_spec.json` cùng thư mục. Báo cáo `reports/Contextual_CTC_Weight_Diagnostic_And_Plan_20261118.md`.

Đề xuất notebook50: A0,1/B0,3 cùng A48, support cũ chung;2epoch/2.218update mỗi nhánh, sampler42/dropout143, decoder/gate như trước, nếu đạt mới lặp seed. Cần runner/metadata/QA parity-resume-GPU-Jupyter riêng, progress/ETA và ảnh/nhãn/câuA/B/CSV. **Chưa có notebook50 hoặc fulltraining/validation của can thiệp này.**

## 26. Triển khai notebook50 — 18/11/2026

Sau lượt diagnostic ở mục25, đã tạo `notebooks/50_Contextual_Supervised_CTC_Weight_AB.ipynb`. Run chính `runs/contextual_ctc_weight_ab_20261118`; A supervised CTC loss0,1, B0,3. Cả hai từ A48 control seed42, cùng support A39/teacher A35/context active/bridge bypass/KL0,05/CE/suffix/risk/LR/ảnh/memory/decoder. Không đổi weight0,5 trong decoder union hoặc sinh cache mới.

Giữ `QA_MODE=False`, `MAX_NEW_UPDATES=0`, đường dẫn mặc định. Bật `RUN_TRAINING=True`, Run All; khi cả hai nhánh hoàn thành thì tắt training, bật `RUN_VALIDATION=True`, Run All. Hai epoch/2.218update mỗi nhánh, main bắt đầu từ0; QA riêng không tính vào main. Có progress/ETA/resume, metrics/CI/gate và preview ảnh/nhãn/predictionA/B/CSV.

Sáu unit test qua về hệ số/checkpoint/support/version và chốt QA/main/cache thiếu/primary. Checkpoint mới khóa CTC weight; runner/evaluator mới không sửa source/module/protocol đãhash. Tiêu chí primary giữ nguyên WER≥0,5điểm%/CI âm/CER-D-D_end-digits không tăng/latency≤2×A/peak<3GiB, nếu đạt mới lặp seed. Bộ QA dùng driver Jupyter nhẹ rồi torch postcheck nối tiếp.

Chi tiết `reports/Contextual_CTC_Weight_AB_Implementation_20261118.md`. Tại thời điểm triển khai18/11 chưa có fulltraining/validation50; kết quả hoàn tất19/11 ở mục27. Các cờ chưa tạo notebook trong spec diagnostic là trạng thái lịch sử trước triển khai; spec giữ nguyên hash.

QA50 đã hoàn tất: sáu unit test, GPU20update/nhánh đúng fullsampler42 và kernel thật defaults/verify/chặn validation sớm/resume20→21 trên bản sao. A21 model/optimizer khớp updater48 trong dung sai FP32 max7,3691e−8, RNGexact; sai CTC weight/support/version/bridge bị từ chối. Greedy/union2 ảnh mỗi nhánh và resume qua. Main0, notebook/old cache/run44–49 không đổi, không đọc test. Proof `runs/notebook50_validation_20261118/validation.json`. Đây chỉ technical QA, chưa có accuracy fullrun50.

## 27. Kết quả notebook50 — 19/11/2026

Đã hoàn thành2epoch/2.218update mỗi nhánh, primary union epoch2 trên1.229ảnh/35WriterID validation lịch sử. Cùng source A48, cache A39, context active/bridge bypass0, KL0,05 và các yếu tố khác; chỉ CTC loss khác.

| Chỉ số | A CTC0,1 | B CTC0,3 |
|---|---:|---:|
| CER (%) | 14,197074 | 14,173210 |
| WER (%) | 38,968837 | 38,704835 |
| S / D / I | 7.364 /3.457 /1.077 | 7.352 /3.510 /1.016 |
| D_end | 1.356 | 1.386 |
| Digit edits | 348 | 351 |

ΔCER−0,023865điểm%, CI95 WriterID[−0,112896;+0,080980] chứa0; ΔWER−0,264002điểm%, CI dòng[−0,503969;−0,010205], WriterID[−0,461578;−0,069173] âm. **Không đạt gate**: WER chưa giảm0,5điểm%, D+53/D_end+30/digit edits+3. Chỉ5/9guard qua. WER tốt hơn23/35WriterID, CER20/35. Không bỏ guard deletion/chữ số để gọi B đạt.

Attention greedy CER A42,8418%/B42,7619%; CTC greedy14,7090/14,6505%; metric tốt trong bảng là full union. Oracle candidate CER12,9597/12,8762% chỉ phân tích với GT. Cả A/B tiếp tục thấp lỗi hơn A48 sau thêm2epoch, không gán toàn bộ giảm source→B cho CTC0,3.

Đã tính lại metrics/CI/selector, kiểm checkpoint/source/code/images/cache/alignment/logs/2.218updates/bridge0/contextgradient; run gốc không đổi, không inference mới/test hoặc promote. Proof `runs/contextual_ctc_weight_review_20261119/verified_results.json`; báo cáo `reports/Contextual_CTC_Weight_AB_Results_20261119.md`.

Nguồn nghiên cứu giữ **A50 control seed42**, SHA256 `e7f419944553655d41a9e4370a9656b09375b5fe6147de24f66c54315a852d2d`; không chọn B50 vì WER thấp hơn hoặc bestseed của49. Legacy inference giữ nguyên.

## 28. Diagnostic factorial2×2 — 19/11/2026

Giả thuyết: fresh support ở49 giảm D/tăngS-I, CTC0,3 ở50 giảmS-I/tăngD, có thể tương tác nhưng **không được suy ra kết hợp sẽ tốt**. Hai thí nghiệm49/50 khác source nên không lấy các ô cũ tính tương tác. Probe mới từ cùng A50: A oldA39/0,1; B frozenA47/0,1; C oldA39/0,3; D frozenA47/0,3. Giữ context/bridge/loss khác/LR/seed/decoder và hai cache đã có, không sinh cache mới từA50.

32ảnh/32WriterID train,8update mỗi nhánh và1reference update, tổng33optimizer steps chỉ trong probe, trọng số bỏ. CTC greedy train32 A/B/C/D CER8,3484/8,3484/8,2130/8,0776%; nguồn trước cập nhật9,4765%. Các ảnh này đã học; attention greedy mọi nhánh kém nguồn. Không chọn D theo CTC32 thấp nhất.

Union trên8 ảnh cố định đã học (472ký tự/108đơn vị khoảng trắng/27digits): A/B/C CER12,0763%/WER32,4074%, D12,5000%/33,3333%; D−A+2char errors/+1word error, D_end mọi nhánh6, digit editsA/C10,B/D11. **Không có bằng chứng accuracy/synergy tích cực từ probe union8.** CTC32 và union8 khác số ảnh, không dùng hai bảng để kết luận nguyên nhân selector.

Technical gate qua: ba unit test mapping/checkpoint/effects, full-loss hữu hạn/gradientcontext/bridge0/peak<3GiB; control parity với updater48 max3,8213e−7/optimizer gần/RNGexact; RNG cuối8update bốn nhánh khớp. Source/run48–50/input hash nguyên vẹn, không inference validation/test mới. Mã `scripts/diagnose_contextual_support_ctc_factorial.py`, helper `scripts/controlled_contextual_support_ctc_factorial.py`, contrast `scripts/contextual_factorial_effects.py`.

Proof/spec ở `runs/contextual_support_ctc_factorial_diagnostic_20261119/`; báo cáo `reports/Contextual_Support_CTC_Factorial_Diagnostic_And_Plan_20261119.md`. Verifier CPU tính lại greedy32/union8/selector/contrasts và hash, không optimizer update/inference.

Nếu kiểm định đầy đủ ở notebook51, phải chạy đủ bốn nhánh từ A50, mỗi nhánh2epoch/2.218update, primary D−A chốt trước với các guard như50; báo mọi ablation/interaction D−C−B+A và CI dòng/WriterID. Không chọn bestarm sau khi nhìn kết quả, không promote D từ probe và không xem đây là nâng cấp bảo đảm. Chỉ nếu primary đạt mới lặp seed. **Chưa tạo notebook51 hoặc có fullvalidation factorial.**

## 29. Triển khai notebook51 — 19/11/2026

Sau lượt diagnostic mục28 đã tạo `notebooks/51_Contextual_Support_CTC_Factorial.ipynb`. Cùng A50 control seed42, ma trận A oldA39/CTC0,1; B frozenA47/0,1; C oldA39/0,3; D frozenA47/0,3. Giữ context active/bridge bypass/KL0,05/teacherA35/CER-risk/CE/suffix/LR/ảnh/memory/decoder. Không sinh cache mới hoặc coi49/50 khác source là bốn ô factorial.

Giữ `QA_MODE=False`, `MAX_NEW_UPDATES=0`, `RUN_DIR` mặc định. Bật `RUN_TRAINING=True`, Run All cho bốn nhánh tuần tự; khi cả bốn done tắt training, bật `RUN_VALIDATION=True`, Run All. Mỗi nhánh2epoch/2.218update; số dương giới hạn update mới mỗi nhánh trong lượt. Có tiến trình/ETA/resume, metrics/contrasts/CI và ảnh/nhãn/predictionA/B/C/D cùngCSV.

Main `runs/contextual_support_ctc_factorial_20261119`, bắt đầu0/nhánh, QA riêng. Primary cố định D−A với guard50; B/C ablation bắt buộc, không chọn bestarm. Bootstrap2.000 lần seed42 theo dòng/WriterID, contrast error counts trước resampling để giữ interaction0 chính xác0; CI điều kiện trên training seed, không chứng minh generalization hoặc synergy qua nhiều pretraining. Nếu primary đạt mới lặp seed, không tự promote hoặc đọc test.

Tám unit test qua: mapping2×2/checkpoint/support/CTC weight, CI D−A khớp bootstrap cũ, interaction0, ghép cặp/cache thiếu/QA/main/primary và CSV bốn dự đoán. Source/metadata cũ giữ nguyên. Chi tiết `reports/Contextual_Support_CTC_Factorial_Implementation_20261119.md`. Chưa có fulltraining/validation51; cờ chưa tạo notebook trong spec diagnostic ghi trạng thái trước triển khai và vẫn giữ hash.

QA cuối51 đã qua: GPU20update/nhánh đúng sampler42, kernel thật defaults/verify/validation guard/resume20→21 cả bốn trên bản sao; A21 model/optimizer khớp updater48 max8,1869e−8/RNGexact, RNG giữa bốn nhánh cũng chính xác. Sai CTC weight/support/version/bridge bị từ chối, main/QA chưa đầy đủ không tạo primary; greedy/union2 ảnh mỗi nhánh và resume qua. Main0, notebook/hai cache/run44–50 không đổi, không đọc test. Proof `runs/notebook51_validation_20261119/validation.json`. Chỉ technical QA, chưa có accuracy/synergy fullrun51.

## 30. Kết quả51 và nghiên cứu sâu ngày20/11/2026

Mục29 mô tả trạng thái triển khai19/11. Hiện người dùng đã chạy full51:8codecell có execution count, không error đã lưu, bốn nhánh2epoch/2.218update, đủ1.229dòng validation. Audit tính lại metrics, selector, tám contrast và CI, kiểmhashsource/code/data/cache/alignment/checkpoint/logs; run51 không đổi.

| Nhánh | Support | CTC weight | CER% | WER% |
|---|---|---:|---:|---:|
| A | A39 | 0,1 | 14,0813 | 38,5910 |
| B | A47 khóa | 0,1 | 14,1267 | 38,1147 |
| C | A39 | 0,3 | 14,0885 | 38,4822 |
| D | A47 khóa | 0,3 | 14,1410 | 38,2286 |

Primary D−A: CER+0,0597pp/50lỗi, WER−0,3624pp/70lỗi, D_end+33, digit edits+7; không đạt gate. B có WER quan sát tốt hơn nhưng không được đổi primary hoặc tự promote sau khi xem điểm. Hiệu ứng trung bình tăng CTC là CER+0,0107pp/WER+0,0026pp, không có bằng chứng tương tác tốt. Giữ nguồn nghiên cứu A51 control:

`runs/contextual_support_ctc_factorial_20261119/A/epoch_02.pt`, SHA256 `7b787ee9bcc422d50a23f19cb4aea689e84f9efa20c5cbc8998efef393a85a34`.

Oracle finite-candidate A51 CER12,9060%, selector gap1,1753pp, chỉ51dòng có một candidate hoàn toàn đúng. Attention greedyCER42,4862%; CTC greedy14,6839%; union14,0813%, Exact33/1.229. Còn10.816lỗi dù oracle chọn trong pool; ưu tiên chất lượng đọc/proposal hơn tinh chỉnh reranking đơn thuần. Phần lớn deletion bên trong câu, không phải trailing EOS.

Phát hiện độ phủ: bảy giai đoạn thực sự nối tới A51 đều reset cùngseed42/epoch0–1. Mỗi hai epoch8.866draw nhưng chỉ4.150ảnh khác nhau; cùng283ảnh nhóm61–90 bị bỏ qua trong7giai đoạn/14epoch đã kiểm tra. Không có nghĩa chưa từng học chúng ở các giai đoạn trước. Toàntrain CTC greedyCER10,0911%/WER30,7540%; cùng nhóm61–90, ảnh bị bỏ quaCER12,4570% so ảnh được lấy10,1772%. Chỉ là tương quan, chưa chứng minh sampler gây plateau.

`scripts/coverage_balanced_sampler.py` giữ chính xác4.433draw/epoch và quota[694,841,2285,613], phủ đủ4.433ảnh trong mỗi cặp epoch cùng kỳ, deterministic resume, không đổi globalRNG. **Ưu tiên A/B sampler mới vs cũ**, mọi yếu tố khác giữ nguyên A51, ảnh64×1.024, contextCTC bật/bridge bypass, supportA39, CTC0,1/KL0,05/risk0,4259608348. Primary mới CER giảm≥0,5pp với CI95 dòng/writer âm, WER/D/D_end/digit edits không tăng và guard thời gian/bộ nhớ. Đây là spec mới trước can thiệp, không sửa gate51 hồi tố.

Đã thử hai hướng phụ trên train: dựng lại InkML128giữgrid làm zero-shotCTC xấu mạnh; poolingchiềudọcCTC260tham số giữlogitnguồnexact, nhưng full-loss8updateA/B chỉ khác1lỗi ký tự/1lỗiwhitespace trên32ảnhmonitor train khácwriter, cảhai xấu hơn nguồn. Không coi chúng là cải thiện validation và chưa ưu tiên training dài. Không thêm pooling vào thí nghiệm sampler.

Đã qua17unittest và verifier độc lập tính lại4.433metricstrain, sampler, hash và notebook51. Không đọc test, không thay nguồn hoặc modeldemo. Có20updatepool-only và17updatefullmodelsmoke riêng, không ghi thành chưatrainingbấtkỳbướcnào. Chưa tạo trainer/notebook52 và chưa có fullvalidation của sampler mới.

Báo cáo chính: `reports/Deep_Model_Improvement_Research_20261120.md`. Proof: `runs/deep_research_verification_20261120/verification.json`. Spec: `runs/coverage_followup_spec_20261120/next_experiment_spec.json`. Audit: `runs/contextual_factorial_deep_review_20261120/verified_results.json`, `runs/repeated_sampler_coverage_audit_20261120/diagnostic.json`. Báo cáo có đối chiếu tài liệu gốc Retsinas/DAS2022, HTR-VT và Kang/Transformer HTR; kết quả từ các paper khác không phải cam kết cho VNOnDB.

## 31. Triển khai notebook52 —20/11/2026

Đã tạo `notebooks/52_Contextual_Coverage_Balanced_AB.ipynb`, runner `scripts/train_contextual_coverage_ab.py`, main `runs/contextual_coverage_ab_20261120`. Cả A/B cùng A51 control SHA256 ở mục30, ảnh64×1.024, context CTC bật/bridge bypass, CTC0,1/KL0,05/risk0,4259608348/supportA39 và optimizer cũ. Chỉ đổi sampler ở B: quota [694,841,2285,613] và4.433draw/epoch giữ nguyên, hai epoch phủ đủ4.433ảnh so A4.150ảnh. Mỗi nhánh2epoch/2.218update, không thêm pooling hoặc dùng trọng số probe.

Notebook mặc định tắt các cờ. Bật `RUN_TRAINING=True`, giữ `QA_MODE=False`, `MAX_NEW_UPDATES=0`, Run All. Khi A/Bdone, tắt training và bật `RUN_VALIDATION=True`, Run All. Có progress/ETA, resume checkpoint mỗi20update/cuối epoch, log index thực tế, audit toàn bộ trace trước primary validation, bảng metrics/CI và ví dụ ảnh/nhãn/dự đoán A/B/CSV. Peak bộ nhớ giữ maximum qua các lần resume.

Primary CER B−A giảm≥0,5pp, CI95 dòng/writer có cận trên<0; WER/D/D_end/digit edits không tăng, latency≤2×A và training peak<3GiB. Fixed epoch2 union0,5/alpha0,8 trên1.229dòng validation lịch sử. Không chọn best epoch/seed/decoder hoặc tự promote.

QA preflight20update/arm đã chạy riêng; Apeak472.587.264/B465.184.768bytes. QA rút81draw/epoch gồm80index đầu vàsingleton cuối thật để kiểm20→22 qua epoch, không tạo update giả. Kernel thật qua defaults/verify/guard/training-resume/greedy+union2ảnh mỗi nhánh/cache resume/ảnh vàCSV. Parent notebook QA không importtorch.

10unittest qua. Control một update model/optimizer gần updater cũ, maxmodeldelta6,4599e−7/RNGexact. Resume từ cùng checkpoint20 khớp model/optimizer trong rtol1e−5/atol1e−6, maxdelta9,5367e−7/RNGexact mỗi nhánh. Hai lượt22 độc lập có nhiễu GPU max6,1176e−6/4,7954e−6, không gọi làbit-identical. Main52 vẫn0update, nguồn/run50–51 nguyên vẹn, không đọc test. Chưa có accuracy improvement52.

Proof: `runs/notebook52_validation_20261120/validation.json`; báo cáo `reports/Contextual_Coverage_AB_Implementation_20261120.md`. Các thông tin “chưa tạo notebook52” trong mục30 là trạng thái nghiên cứu trước triển khai, đã được mục31 này cập nhật.

## 32. Kết quả52 và hướng protected dense readout —20/11/2026

Người dùng đã chạy xong52. Main A/B đều2epoch/2.218update, đủ1.229validation, actual8.866draw/nhánh; A4.150ảnh khác nhau/B4.433. Mục31 mô tả trạng thái trước fullrun, không còn là tình trạng hiện tại.

| Chỉ số | A52 | B52 |
|---|---:|---:|
| CER% | 14,1040 | 13,7842 |
| WER% | 38,6479 | 37,8404 |
| S/D/I | 7340/3306/1174 | 7085/3393/1074 |
| D_end | 1302 | 1369 |
| Digit edits | 351 | 361 |
| Exact | 33 | 42 |

ΔCER−0,3198pp/−268lỗi, ΔWER−0,8075pp/−156lỗi. CI95writer CER[−0,5113;−0,1577], WER[−1,1238;−0,4835]; CER tốt hơn30/35writer, WER26/35. Lợi ích đo được trong một pairedseed, nhưng chưa đạt minimumCER0,5pp và D/D_end/digitsguards; không sửa gate hồi tố. D tăng87 gồm whitespace+60/numbers+28/otherletters+35/markedletters−27/punctuation−9 theo alignmenttie-break. Latency B/A0,9956, memorypass.

B52 là tốt nhất quan sát vềCER/WER tới hiện tại, không phải model đã được promote: `runs/contextual_coverage_ab_20261120/B/epoch_02.pt`, SHA256 `e7fbbde0142a62fe2ea37f9b16a02a84b31efe2942c7241fa56ac5f2d5275a39`. Nguồn nghiên cứu giữA52control: `runs/contextual_coverage_ab_20261120/A/epoch_02.pt`, SHA256 `bc535361fa4e9aa37e3b2c457fef00696c2b9c7a207742a73725bb05ffc8fe4f`.

Attentiongreedy A/B CER41,8801/41,5734%; CTCgreedy14,7495/14,4572%; union14,1040/13,7842%. BfinitepooloracleCER12,7008%, selectorgap1,0835pp, chỉ58dòng có exactcandidate. Khoảng97/3393deletion làtrailing,3296bên trong; không chỉ chỉnhEOS hoặc reranking.

Diagnostic sourceA52 trên64ảnh/64writerTRAIN: TFnexttokenaccuracy84,80%/CE0,5409, tráoảnh còn28,95%/CE5,9870; attentionfreeCER27,2330%, CTC9,0930%. Có dùng ảnh nhưng tự sinh còn yếu. TFaccuracy và freeCER không cùngthướcđo, không lấy hiệu làm phần lỗi do exposurebias. Khoảng50,99%naiveindex-target trên rollout không thuộc optimaleditcontinuation set.

Đã thử OCD-inspired sau khi đọc paperSabour/Chan/Norouzi ICLR2019 (speech, không phải bằng chứng choVNOnDB). Frozenrollout8update B trênmonitor32TRAIN CER28,9474% so cleansuffix28,6184%. Onlinegreedy8update so cleanfull cùngwindow: CER32,8477% so29,6523%, D169so213 nhưngI233so136. Chưa đủ lý do chạy full notebookOCD; không gọi greedy/frozenbiếnthể là tái lập thuậttoán stochasticOCD nguyênbản. Oracle qua vétcạnchuỗingắn/gradient/cleanprefixequivalence.

**Hướng ưu tiên:** protected dense readout, chỉ fine-tune decoder và4gate, CNN/visualrefinement/CTCcontext/head/BN giữ nguyên vàeval. CảhaiA/B cùngcoverage từA52. A đọc4×64 cũ; B giữ đường cũ và thêm4×128 từcùngfeatureCNN4×256, dùng chung MHAweights; output low+tanh(g)*(dense−low), gate0sourceidentity. Highpathdropout fork_rng giữluồngRNG cũ. Ảnh64×1024, CTC256frame, vocab/union decoder giữ nguyên, KLcũ chỉ áp lênlowattention64.

Khác34: không thaymemorycũ hoặc jointupdateCTC; có residualidentity. Khác47: không broadcastCTCresidual vàoimagefeatures. Không phóngPNG nhưresolutionprobe đãxấu. Prototype `scripts/protected_dense_readout.py` qua source-logitexact32ảnh; sau1update thử frozenstate/CTClogitsexact,4gatecógradient, peak243.450.368bytes. **Chỉ technicalfeasibility, chưa cải thiệnaccuracy hoặc fullA/B.**

Spec `runs/protected_dense_readout_plan_20261120/next_experiment_spec.json` chốt primaryCER≥0,5ppgain/CInegative, WER/D/D_end/digit edits không tăng, frozenstate/CTC bất biến, latency≤2×, memory<3GiB. Chưa tạo trainer/notebook53; cần20updatebenchmark, frozencontrolparity, resume, union/metadata/kernelQA trước khi giao. NewA/B có commonfrozenstage+coverage, không so B53vớiA52rồi gọi đó là hiệuứngresolution riêng.

Audit52 `runs/contextual_coverage_review_20261120/verified_results.json`; proof `runs/coverage_followup_research_verification_20261120/verification.json`,13tests qua, run52/source bấtbiến. Các probe hômnay34update bỏ (17frozenrollout+16online/cleanfull+1protected), chỉtrain, khôngvalidation/testinference mới hoặcpromote. Báo cáo đầyđủ `reports/Contextual_Coverage_Results_And_Protected_Readout_Plan_20261120.md`; cóCSVcác ca digitdeletion tăng đểchẩnđoán, khôngphảimẫuaccuracyđạidiện.

## 33. Triển khai notebook53 và QA —20/11/2026

Notebook `notebooks/53_Protected_Dense_Readout_AB.ipynb`, runner `scripts/train_protected_readout_ab.py`, controller `scripts/controlled_protected_readout.py`, main `runs/protected_dense_readout_ab_20261120`. Source cảhai A52control/SHA256bc535361fa4e9aa37e3b2c457fef00696c2b9c7a207742a73725bb05ffc8fe4f. Mục32 ghi trạng thái nghiên cứu trước triển khai, nay đã có notebook53.

CNN/visualrefinement/CTCcontext/head/visualPE/BN frozen/eval và toàn bộnondecoderstate phải exactsource; chỉdecoder vàBgates được tối ưu. A4×64, Bgiữlow4×64 và thêm4×128 quaMHAweightsdùngchung với4tanhgate0. Cảhai coveragequota694/841/2285/613,4.433draw/epoch,2epoch/2.218update; seed42/dropout143/accumulation4/FP32/clip1. AdamWwd0, decoderLR1e−5/gateLR2e−4. Ảnh64×1024,CTC256frame,vocab278,CE/suffix/KL/risk/supportA39/union0,5alpha0,8 giữ nguyên. CTC loss làconstant theo nhómtrainable; không dùngOCD.

Runtime từ chối sai schema/branch/readout/frozenmetadata hoặc frozenstate/BN thay đổi; kiểm nongradnondecoder vàevalmode. Checkpoint mỗi20update/cuối epoch, logindices thực tế, resumeRNG/optimizer/cursor, peakmaximum qua các lượt. Fullvalidation kiểm tracecoverage4433cảhai và CTCgreedypredictionso với sourceA52 trên toàn1229ảnh.

Đã chạy QA20/22update mỗi nhánh riêng. ParentkernelQA không importtorch; qua defaults/verify/untrainedfixtureguard/resume20→22/greedy+union2ảnh/cache/ảnh/CSV.14tests qua. Nativefrozen-control mộtupdate model/optimizerclose/maxdelta2,7384e−7/RNGexact. Resume cùngprefix20: A/Bmaxdelta1,5664e−7/1,7913e−7/optimizerclose/RNGexact (rtol1e−5/atol1e−6); lowpathRNG haiarmkhớp. Independent22run có nhiễu FP32max8,2388e−6/7,7901e−6, không bit-identical. RawCTC32ảnh và frozencheckpointstate exact. Peak20updateA228.717.568/B294.712.320bytes.

**Main53 đã bắt đầu bên ngoài QA trong lúc đang triển khai**, nên assertion main bấtbiến banđầu dừng sau khi QA computations hoàn tất. Receipt xácminh lại bởi `scripts/reconcile_protected_preflight.py`, khóa protocol/cachelock và run51/52; không yêu cầu các filemaintraining ngừng thay đổi. QA không ghi đè notebook/checkpoint main, dùng copycờ antoàn. Không khẳng định main53 còn0update. Khi bàn giao lần này nhánhA đangtrain, chưa fullvalidation.

Giữ nguyên lượt đang chạy; khi A/Bdone, tắt `RUN_TRAINING`, bật `RUN_VALIDATION`, RunAll; `QA_MODE=False`, `MAX_NEW_UPDATES=0`. Không tạo trainingworker thứhai vào cùngRUN_DIR. Có progress/ETA/actualtrace audit/metricsCI/previewảnh vàCSV. Primary B−A vẫnCER giảm≥0,5pp/CInegative, WER/D/D_end/digitsno-worse/frozenCTCinvariant/latency≤2×/peak<3GiB. Không chọn bestepoch/seed, không đọc test hoặc promote. Loadercheckpoint53 cần đúngProtectedDenseReadout vàbranchmetadata, không bỏgates bằngstrictFalse.

Proof `runs/notebook53_validation_20261120/validation.json`; báo cáo `reports/Protected_Dense_Readout_AB_Implementation_20261120.md`. Đây làtechnicalQA, chưa có CER/WERfull53 hoặc bằngchứngmemorymới cải thiệnaccuracy.

## 34. Kết quả53, ngân sách lỗi và hướng strictCER dưới 10% — 21/11/2026

Người dùng đã chạy xong toàn bộ53 và đặt mục tiêu CER<10%. Audit độc lập đã tính lại metrics/CI, kiểm hash code/data/cache/checkpoints, trạng thái frozenCTC và coverage thực tế; run53 giữ nguyên, notebook không lưu output lỗi. Cả A/B đạt epoch2,2.218update/nhánh,8.866lượt/4.433ảnh duy nhất.

| Endpoint | CER (%) | WER (%) | S / D / I | Exact |
|---|---:|---:|---|---:|
| A53 | 13,8916068 | 37,9335335 | 7288 / 3095 / 1259 | 44 |
| B53 | 13,8414911 | 37,9024744 | 7312 / 3055 / 1233 | 42 |
| B52 tốt nhất quan sát | 13,7842159 | 37,8403561 | 7085 / 3393 / 1074 | 42 |

B53−A53 CER−0,0501157pp, WER−0,0310591pp; CI95% CER theo dòng[−0,1538820;+0,0470783], theo writer[−0,1711901;+0,0461880], đều chứa0. B chậm hơn39,43% (5,169→7,207giây/ảnh), lỗi chữ số339→343. Gate53 không đạt; không promote. CTC frozen giống nguồnA52: CER14,7495%; attentiongreedy A/B42,0149%/41,6748%. Oracle cố định trong poolA/B12,7747%/12,7175%, nên reranking trong chính pool đó không thể đạt10%.

StrictCER ở đây giữ NFC, chữ hoa, dấu, khoảng trắng và dấu câu. Trên83.806refchars, dưới10% đòi hỏi≤8.380lỗi. B52 có11.552lỗi, cần giảm thêm3.172lỗi, tức27,4584% số lỗi hiện tại. Đây vẫn là validation lịch sử đã dùng nhiều lần, không phải kết quả test độc lập.

Trong7.085substitutions B52,5.349 khác chữ gốc/ký hiệu,1.360 chỉ khác dấu,375 chỉ khác hoa thường,1khác cả hai.83.581/83.806ký tự tham chiếu thuộc lớp xuất hiện≥100lần trongtrain; chỉ1ký tựÝ chưa có trongtrain. Vì vậy chỉ xử lý dấu hoặc lớp hiếm không đủ. Các phép bỏ dấu/lowercase chỉ là chẩn đoán, không thay endpoint.

Probe gradient trên32ảnh train/32writers, evalmode và detachedCNNfeatures: thành phầnCTC có tỷ trọng trung bình8,69% tổng norm các thành phần; cosine CTC/total trung bình0,1035,0/32âm. Không có bằng chứng gradientconflict ở probe này và không suy ra risk vô hiệu; không optimizerupdate hoặc val/testinference mới trong probe.

Quota cũ cố ý cân bằng độ dài: nhóm61–90ký tự chiếm83,08% ký tự validation nhưng51,55% lượt train53. Đây không phải lỗi sampler. Recipe mới dự kiến uniformshuffle để mỗi ảnh xuất hiện đúng một lần/epoch và chuẩn hóa CTC NLL theo tổng ký tự trong accumulationgroup; hiệu quả cần kiểm nghiệm.

**Hướng ưu tiên mới:** giữ DenseNet–Transformer, tách hai giai đoạn.

1. Học lại DenseNet/CTC bằng supervisedCTC, khóa decoder/visualrefinement, BNrunningstats ởeval nhưng affine học được; bỏ legacyriskA39/alignmentA35 trong giai đoạn này. FP32,AdamWwd1e−4,accum4,clip1; LRmax encoder/head1e−4,context2e−4; warmup200update và cosine toàn8epoch.8epoch=8.872update/nhánh, globalepoch0…7, không reset sampler/lịch sau2epoch.
2. A/B chỉ khác augmentation: Aidentity với pixelparity; Bp0,5 horizontalstretch0,9–1,1 và shear−0,12…0,12, nềntrắng/khôngcắtnét. Không globalrotate mạnh, blur/erase trong bước đầu. Tất cả thay đổi recipe còn lại là điều kiện chung. So với model cũ là so cảrecipe, không suy ra nhân quả một thành phần.
3. Theo dõi CTCgreedy tại epoch1/2/4/8, endpoint chính cố định8, không chọn bestepoch. Mốc nghiên cứu≤12% ở4 và khoảng10–10,5% ở8, chưa là kết quả/cam kết. Nếu vẫn>13% ở8 hoặc overfit rõ, xem lại dữ liệu/pretraining/baseline thay vì nối thêm vô hạn. A tiến bộ và Baugmentation thành công là hai kết luận riêng.
4. Sau khi CTC tiến bộ đủ, khóa CNN/CTC và thích nghi Transformer/visualrefinement; nếu dùngalignment thì tạo lại từCTC mới trêntrain. Cuối cùng đo strictCER pipelineunion trên đủ1.229dòng, báo riêng CTC/attention/hybrid và WER/S/D/I/digits/latency. CTC<10% không tự động có nghĩa Transformerunion<10%.

Nguồn dự kiến là **A53 control** `runs/protected_dense_readout_ab_20261120/A/epoch_02.pt`, SHA256 `536290a0f0a4c8a9c284d7c68393b46ef2b2fbfd02c715ee73fc946b5ec4786f`. Chỉ chuyển về nativeContextualMemoryBridge sau kiểm metadataA/signature/bốn gate đều0, bỏ đúng4gatekeys và strictload/parity. Không strip gate đã học của B53. Nguồn này là lựa chọn đối chứng; B52 vẫn là điểm CER/WER tốt nhất quan sát.

Chưa tạo notebook54 hoặc chạy fulltraining recipe mới; cần preflight memory/LR/resume/augmentationQC, khóa hash và guard định lượng trước. Notebook mới phải có tqdm.auto train/validation/ETA/resume, ảnh/reference/A-Bpredictions/CSV. Không đọc test, không thay modeldemo. Wordtrain66.991mẫu cùngnguồnLineTrain không phải dữ liệu người viết mới; chỉ xem xét reuse sau rawwriter/label/OOVaudit và đối chiếu lịch sửWord/segment.

Báo cáo chi tiết: `reports/Protected_Readout_Results_And_Sub10_Roadmap_20261121.md`.
Audit53: `runs/protected_readout_review_20261121/verified_results.json`.
Errorbudget: `runs/sub10_error_budget_20261121/diagnostic.json`.
Gradient: `runs/ctc_learning_signal_20261121/diagnostic.json`.
Exposure: `runs/corpus_exposure_diagnostic_20261121/diagnostic.json`.
Proof đã qua: `runs/sub10_research_verification_20261121/verification.json`.
Spec đã pin report/source/datahashes: `runs/sub10_visual_relearning_plan_20261121/next_experiment_spec.json`.

## 35. Triển khai notebook54 — 21/11/2026

Sau phân tích mục34, người dùng yêu cầu thực hiện bước tiếp. Đã tạo `notebooks/54_CTC_Visual_Relearning_AB.ipynb`, chưa fulltraining/validation. Trạng thái “chưa tạo54” ở mục34 là thời điểm trước triển khai.

NativeContextualMemoryBridge từ A53 control đã kiểm metadata/signature/vocab/4gate0 và strictload sau bỏ đúng4gatekeys. ContextCTCactive/bridgeinactive. Chỉ mở DenseNet/context/head; khóa decoder/refinement/positional/bridgegate, BNstats ởeval/affine học. SupervisedCTC sumNLL/sumchars mỗi accumulation4, FP32/clip1/AdamWwd1e−4; LRmax backbone/head1e−4/context2e−4, warmup200/cosinefloor0,05. Uniformshuffle4.433ảnh đúng một lần mỗi epoch,8epoch/8.872update/nhánh. Hai nhánh chỉ khác augmentationBp0,5stretch0,9–1,1/shear−0,12…0,12; seedstateless không làm lệch dropout A/B. Không dùng legacyriskA39/alignmentA35/optimizer nguồn/test.

Validation sau cảhai done đánh giá sourceCTC và fixedsnapshot1/2/4/8, đủ1.229dòng cùngtrain32writers. Endpoint chính8, khôngbestepoch. GateB: CERgiảm≥0,5pp/CI dòng+writernegative/WER,D,digitsno-worse/latency≤1,2×/peak<3GiB. Nguồn nghiên cứuA53 không phải checkpoint có CER tốt nhất; điểm quan sát tốt nhất vẫn B52. CTC<10% chưa có nghĩa unionTransformer<10%; giai đoạn2 phải thích nghi decoder/refinement vàđo riêng.

QA4tests qua; sourceconversionfeatures/memory/CTC exact, decodermaxdelta7,6294e−6. PeakLRtechnicalstep hữu hạn; QA2epoch×9ảnh, chunk4/4/1; resume4→6 vàliêntục6 model/optimizerclose rtol1e−5/atol1e−6,maxmodeldelta5,9605e−8, Torch/CUDARNGexact. Frozen decoder vàBN exact nguồn; backbone/context/head đều cập nhật. Peakallocated288.899.072bytes (~0,269GiB). QAvalidation2/train2/cache/CSV qua; không dùng sốQA làm bằng chứng accuracy.

Hai bản sao notebook train vàvalidation đã chạy khôngoutputlỗi, cóprogress/bảng/biểuđồ/ảnh/reference/predictions/CSV. ParentQAkhôngtorch, kernelsđóng trướccheckerGPU cuối. Proof: `runs/notebook54_preflight_20261121/preflight.json`, `runs/notebook54_validation_20261121/validation.json`, `runs/notebook54_validation_20261121/delivery_verification.json`. Main `runs/ctc_visual_relearning_ab_20261121` chỉđăngký/verifyprotocol, khôngchủđộngchạyfulltraining. Notebook53/run53 giữ nguyên, khôngpromote.

Cáchchạy54: giữQA_MODE=False/MAX_NEW_UPDATES=0/RUN_DIRmặcđịnh; bậtRUN_TRAINING, tắtRUN_VALIDATION, RunAll. CảA/Bdone thìđổihaicờ vàRunAll. MặcđịnhcảhaicờFalse; córesume checkpoint20update/cuốiepoch, progress/ETA vàfixedfirstexamples/CSV. Đóngkernelcũ, khôngworkerthứhai cùngrun. Báocáo `reports/CTC_Visual_Relearning_AB_Implementation_20261121.md`.

Sửa sau khi người dùng chạy54: bướcverify báo drift giả vì keyabsolute `__file__` ghi `D:` còn kernel chạy từ `d:`. Runner chuyển manifest sang project-relative POSIX paths, giữ kiểm hash và bổ sung thông báo key drift. Main lúc sửa chỉ cóprotocol/worker.lock, chưa checkpoint; migration lưu backup, kiểm mọi input không đổi, giữ recipe và cập nhật riêng hash runner/cách ghi đường dẫn. Không sửa protocol/checkpoint QA lịch sử. Notebook còn gõ `RUN_TRAINING = Trues`, đã sửaTrue, giữvalidationFalse và xóaoutputlỗi khỏi bản hiện tại sau lưubackup. Proof mới `runs/notebook54_path_repair_20261121/repair.json` và `validation.json`;5tests qua, thêmhồi quyD:/d:/slash. Mởlạifile/restartkernel đểnhậnbảnsửa; proofdeliverytrước đó ứngvớiruntimecũ.

## 36. Notebook54 hoàn tất: CTC dưới10%, cần thích nghi Transformer

Cập nhật22/11/2026; các artifact giữ mã chuỗi đăng ký20261121. A/Bdone8epoch/8.872update; audit đã xác minh toàn bộcode/data/images,checkpoint/signature/frozenBN/decoder, sampletrace4.433ảnh đúngmộtlần/epoch vàcùngA/B, metrics/CI từpredictions. Run54 không đổi, không đọctest.

| CTCgreedy | A CER% / WER% | B CER% / WER% |
|---|---|---|
| SourceA53 | 14,7495 / 41,7383 | 14,7495 / 41,7383 |
| Epoch1 | 13,9775 / 39,9472 | 13,4346 / 38,6479 |
| Epoch2 | 12,3917 / 36,1218 | 11,9514 / 34,9519 |
| Epoch4 | 10,8811 / 32,0582 | 10,5386 / 31,3386 |
| Epoch8 cố định | 10,4682 / 30,5466 | **9,5769 / 28,3777** |

B8−A8 CER−0,8913443pp,WER−2,1689616pp; CERCI95line[−1,0281871;−0,7573221],writer[−1,1416123;−0,6675363].34/35writers cải thiện. Mọi gate đãđặt trước đềuqua. Nguồn→B8 CTCgiảm5,1727pp/4.335lỗi/35,07%lỗi, làhiệuquảcảrecipe; chỉA/Bmới địnhlượngaugmentation.

B8 S/D/I5243/1741/1042,8.026lỗi/83.806chars,worderrors5482/19318,digits226,exact76(6,18%),latency47,51ms/ảnh. StrictCER<10% cho≤8.380lỗi nênbiêncòn354lỗi. Đãđạt<10%choCTC, **chưa có số hybrid/Transformerunion mới**. Không gọi B54greedy làhybrid<10%; B52hybrid13,7842/37,8404 vẫn là sốhybridtốt nhất đãđo.

Checkpointnghiêncứu tiếp `runs/ctc_visual_relearning_ab_20261121/B/epoch_08.pt`, SHA256 `990cf21f65f20c2c49a1b55a23feb1864fbe6e2652ea6096641199861b66a612`. Nạp nativeContextualMemoryBridge/contextactive/bridgeinactive/modelkindCTCVisualRelearning-v1/vocab278, khôngloaderProtectedDenseReadout53/khôngstripgate. Khôngtựthaymodeldemo.

Điểmyếu:5.243substitution=3.816khácchữgốc/kýhiệu+1.109chỉdấu+315case+3cảhai. n↔m/u↔n/hoa-thường haynhầm; khoảngtrắngxóa239/chèn126.145dòngCER>20%gây35,06%lỗi;5writersnhiềulỗinhất42,26%;id_0114CER25,13%/id_0141CER23,54%. Khôngloạihọkhỏival hoặcđưavàotrain. Dòng≤30charsCER17,06%nhưngchỉ232lỗi,61–90chars9,41%vẫnchiếmphầnlớncorpus. WER28,38%vàexactthấp nênchưanhậnđúngtoàncâuổnđịnh.

Train32 B8CER1,9856/NLL0,0988 so val9,5769/NLL0,4529; A8train32CER0,7671/NLL0,0498 nhưngval10,4682/NLL0,5447. A valNLLtăng4→8, Bgiảm. Dấuhiệu regularizationB tốt hơnA, nhưng32ảnhkhôngđạidiệntoàntrain.

Probeđọcthuần32train/8greedy: sourceTFcharaccuracy90,1625%→B54frozendecoder79,1968%,CE0,3590→0,8233; attentiongreedytrain8CER29,8729→62,0763% dùCTCtrain32tốt8,8899→1,9856%. Đây làtrain-onlydiagnostic, **khôngphải attentionvalidation62%**. Decoderđượckhóacó chủđíchở54 vàcầnthíchnghiencodermới.

Ưutiênphase2: khóaDenseNet/CTCcontext/head+BNstats bảo vệCTC9,58%; mởdecoder/refinement; supervisedcleanCE/EOSweight, khôngriskA39/alignmentA35. A/BdựkiếnAcleanCE, BcùngCE+.05freshCTCalignmenttừB54trêntrain.4epoch/4.436update/arm,primary4,monitor1/2/4; LR/schedule/guards cầnpreflighttrain-only rồi khóa trướcrun. ĐánhgiáriêngCTCgreedy/attentiongreedy/fixedunion.5alpha.8, luôncóCTCgreedytrongpool, thêmoracle/rankinggap. SothybridvớiCTCB54 chứkhôngchỉhybridcũ. Khôngreference-per-line/fusionsweeponval/bestepochselection. MụctiêuhybridstrictCER<10%vàWERkhôngxấuhơnCTC28,3777%; chưacamkết.

Báocáo `reports/Visual_Relearning_Results_And_Decoder_Adaptation_20261121.md`; audit `runs/visual_relearning_review_20261121/verified_analysis.json`; train-onlyprobe `runs/visual_decoder_transfer_20261121/diagnostic.json`; specprospective `runs/decoder_adaptation_plan_20261121/next_experiment_spec.json`. Chưatạo55/chưaadaptationtraining/chưapromote. Validationdùnglạinhiềulần, testcũđãdùng, chưacówriterngoàimới; khôngbảođảmngoàiphânphối.

## 37. Triển khai notebook55 — 22/11/2026

Sau yêu cầu tiếp tục, đã tạo `notebooks/55_Frozen_CTC_Decoder_Adaptation_AB.ipynb`.
Chưa chạy full training/validation55. Các câu “chưa tạo55” ở mục36 là trạng thái trước triển khai.

Nguồn cố định B54epoch8, SHA256 `990cf21f65f20c2c49a1b55a23feb1864fbe6e2652ea6096641199861b66a612`.
Khóa DenseNet/CTCcontext/head, positional encoding, memorybridge và BNstats; chỉ mở decoder/visualrefinement.
Native ContextualMemoryBridge, contextactive/bridgeinactive, vocab278; không có dense gates53.
A cleanCE EOSweight3; B cùngCE+0,05KL từ B54CTC trên train. Hai nhánh cùng capture cross-attention để giữ arithmetic/dropout.
Không augmentation, legacyriskA39 hoặc alignmentA35. Fresh occurrence posterior256→64 được kiểm logP vớiTorchCTC,
cache gắn index/signature và complete markerhash được lưu trong checkpoint.

4epoch/4.436update/nhánh, uniformshuffle mỗi ảnh một lần/epoch, permutation offset8,
AdamWwd1e−4/FP32/accum4/clip1, LRdecoder5e−5/refinement1e−4, warmup100/cosinefloor0,05.
Giám sát CE theo tổng trọng số của accumulation group, KL theo số ký tự, không EOS trong KL.
Mốc1/2 đo attentiongreedy; primary4 đo fixedunion.5/alpha.8, báo riêng CTC/attention/oracle/rankinggap.
CTC phải giữ nguyên dự đoán so vớiB54 trên mọi ảnh đánh giá; luôn có CTCgreedy trong pool.
Không dùng reference để chọn đầu ra, không sweep fusion/bestepoch. Validation hybrid lâu hơn CTC nhưng có cache từng ảnh.

Gate BvsA: CERgiảm≥0,3pp, CIline/writernegative, WER/D/digitsno-worse, latency≤1,2× và peaktrainallocated<3GiB.
Mục tiêu tuyệt đối báo riêng: hybridCER<10% và WER≤28,3777%; qua gate A/B chưa tự đồng nghĩa đạt mục tiêu.

15tests qua. QA2epoch×9ảnh/chunk4/4/1, run4→resume2 so liên tục6:
Torch/CUDA RNG exact, optimizerclose rtol1e−5/atol1e−6, modelclose rtol1e−5/atol2e−6;
maxdeltaA1,2772e−6/B8,7160e−7. Checkmodelatol1e−6 ban đầu trượt ở một biasA;
đã lưu `resume_inspection.json`, không gọi model bit-exact và không nới CTC frozencheck.
FrozenCTC/BNstate exact, decoder/refinement có cập nhật. Peaktrainallocated~143MB.
PeakLRstep loss hữu hạn0,9824, gradientnorm12,6064. QAunion/cache/CTCparity/CSV qua.

Hai bản sao notebook train/validation chạy không lỗi, có progress/metrics/biểu đồ/ảnh/CTC-A-Bpredictions;
QA có ổ d: viết thường để kiểm hồi quy đường dẫn. Parent khôngtorch, kernel đóng trước checker GPU cuối.
ProofGPU `runs/notebook55_preflight_20261122/preflight.json`, proofkernel `runs/notebook55_validation_20261122/validation.json`,
deliverycheck `runs/notebook55_validation_20261122/delivery_verification.json`.
Không sửa source/run54, không test hoặc promote. Main `runs/visual_decoder_adaptation_ab_20261122` chỉ verifyprotocol.

Cách chạy: đóng kernel cũ; giữQA_MODE=False/MAX_NEW_UPDATES=0/RUN_DIRmặcđịnh.
BậtRUN_TRAINING, tắtRUN_VALIDATION, RunAll. Cảhai done thì đổi hai cờ và RunAll lần nữa.
Mặc định hai cờFalse. Báo cáo `reports/Frozen_CTC_Decoder_Adaptation_Implementation_20261122.md`.

## 38. Kết quả notebook55 và hướng CTC proposal/reranking — 22/11/2026

Người dùng đã hoàn tất cả training và validation55. Cả A/Bdone4epoch/4.436update,
actualtrace4.433ảnh đúng một lần mỗi epoch/cùng order, freshalignment4.433targets có hash/signature;
audit xác minh code/data/images/checkpoints/frozenCTC/metrics/bootstrapCI. Notebook không lưu output lỗi.

| Phương pháp validation | CER% | WER% | Lỗi ký tự | Exact |
|---|---:|---:|---:|---:|
| B54 CTCgreedy | 9,5769 | 28,3777 | 8026 | 76 |
| A55epoch4 fullhybrid | 9,1163 | 25,9706 | 7640 | 106 |
| B55epoch4 fullhybrid | 9,1044 | 26,0275 | 7630 | 104 |

**Đã đạt strictCER<10% cho pipeline hybrid**, không còn chỉ làCTC. Vẫn là validation lịch sử đã dùng nhiều lần,
không test độc lập mới. A55−CTC ΔCER−0,4606pp, ΔWER−2,4071pp, cả CIline/writer đều âm.
B55−A55 CER−0,0119pp/10lỗi nhưng WER+0,0569pp/11lỗi, D+6/digits+2, CI chứa0, trượt gatealignment.
Không gọi alignment thắng hoặc tựpromote B vì CER thấp hơn rất nhỏ.

Nguồn tiếp ưu tiên **A55control** `runs/visual_decoder_adaptation_ab_20261122/A/epoch_04.pt`,
SHA256 `f805deb6917c18c5813059f82af5f106cf47e2834c9d7e1eb981bd120c0eb732`.
ModelkindFrozenCTCDecoderAdaptation-v1/nativeContextualMemoryBridge/contextactive/bridgeinactive/vocab278,
decoder/refinement đã thích nghi, CNN/CTC vẫnB54. B55checkpointSHA `ea21aa41e9458d5b110ced30dd0fd827ef21195204313595cb0ff58a237a324b`.
Không tự thay modeldemo. Số B52hybrid13,78% ở lịch sử không còn là tốt nhất sau55.

Attentiongreedy A1/2/4 CER48,5860/45,1304/42,3633%, train32epoch4CER28,5199% soCTCtrain32 1,9856%.
Probe A55train32 teacher-forcedcharaccuracy88,9440%,CE/token0,3813; không quy hết lỗi cho exposurebias.
TrainingmeanCE A0,6909→0,5016; B giảmKL1,1199 soA1,1683 tại4 nhưng hybrid không cải thiện đáng kể.

Các ablation cố định từ candidate đã lưu (không fusion sweep):

| Policy cùngA55 | CER% | WER% |
|---|---:|---:|
| CTCgreedy | 9,5769 | 28,3777 |
| CTCpool exactCTC ML (khôngLP) | 9,3812 | 27,8911 |
| Fullpool exactCTC ML | 9,3812 | 27,8911 |
| CTCpool + Transformer.5/.8 | 8,9695 | 26,1311 |
| Fullpool + Transformer.5/.8 | 9,1163 | 25,9706 |

Transformer có ích khi chấm điểm cùngCTCpool; lợi ích hybrid soCTCgreedy còn bao gồm lợi ích beam, không quy hết choTransformer.
1146/1229 winnerA55 có originCTC.83winner ngoàiCTCpool; loại chúng giảm123charerrors nhưng tăng31worderrors vàexact106→103.
Lite−full ΔCER CIline[−0,2343;−0,0705],writer[−0,2906;−0,0327]; ΔWER CIline[+0,0260;+0,2926],writer[0;+0,3200].
VìWERguardtrượt, chưapromote lite dùCERthấp hơn. Đây là posthoc offlinepolicy, chưa fullinferencevalidation mới.

Oraclefullpool8,0352%,CTCpool8,1020% (candidateattention/joint chỉ bổ sung56lỗi oracle).
FullA55 còn906lỗi rankinggap trên604dòng; lite còn727lỗi gap. Oracle dùngreference chỉphântích, khôngdecode/khôngbảođảmđạtđược.
A55fullsoCTCgreedy tốt hơn549dòng/xấu hơn209/còn471ngang; sửa726lỗi nhưng tạo340lỗi, ròng386.
Fullhybridlatency5,6345s/ảnh trongrunval; probe train8paired/alternating/skipfirst2 full4,2345s/lite0,5838s,
~7,25×,8/8litepred khớp restrictedpool trongfull. Không gọi pilot làdeploymentbenchmark hoặc fullvalaccuracy.

ĐiểmyếuA55: S/D/I5146/1623/871; substitutions3788khácgốc/kýhiệu+1061chỉdấu+295case+2cảhai.
Exact8,62%;133dòngCER>20%gây35,73%lỗi. id_0141CER23,54%/1397lỗi,id_0114CER25,38%/825lỗi, cùng29,08%tổnglỗi.
Khôngđưa nhãn/ảnhvalcủahọvàotrain hoặc loại khỏi sốliệu. Dòngngắn≤30CER15,59%nhưngchỉ212lỗi;61–90charschiếm6244lỗi.

Hướng tiếp: (1) replaythật CTCbeam16/nbest8/topk32+greedy/Transformerrescoring.5/.8, sourceA55khóatoànweights,
đo đủ1229ảnh/predictionparity/latency/metrics và giữcảnhbáoWERtradeoff; khôngsweeppolicytrênval.
(2) freshA55liteN-best trêntrain, CEcontrol soCE+pairwiserankingtheoParetoCER/WER,
ưu tiêncandidatekhôngxấuhơncảhai vàtốtít nhấtmột, bỏcặpconflict; không dùngriskA39.
KhóaCNN/CTC, budgetdựkiến2epoch/2218update/arm, lossweight/margin/LR cầnpreflighttrain-only trước khikhóaprotocol.
SoA/Bcùngpool vàsoA55full9,1163/25,9706; mongCERgiảm/WERkhôngtăng/digits,D/latency, khôngbảođảm.
Nếu ranking khôngđủgain hoặc candidateoracle khôngđủ, chuyển hướng thị giác/augmentationtrain-only/dữliệutrainđãaudit,
không mining danh tínhwriter khóvalidation vàkhông coi pooloracle8,04%làmcamkết.

Báocáo `reports/Decoder_Adaptation_Results_And_Reranking_Roadmap_20261122.md`.
Audit `runs/decoder_adaptation_review_20261122/verified_analysis.json`;
tradeoff `runs/decoder_pool_tradeoff_20261122/diagnostic.json`;
train-onlyprobe `runs/decoder_reranking_probe_20261122/diagnostic.json`;
specprospective `runs/ctc_proposal_reranking_plan_20261122/next_experiment_spec.json`.
Chưatạo56/chưafulllitevalidation/chưarankingtraining/khôngtest/khôngpromote. Run55 giữnguyên.

## 39. Triển khai notebook56 — 22/11/2026

Sau yêu cầu tiếp tục, đã tạo `notebooks/56_CTC_Proposal_Transformer_Rescoring.ipynb`.
Đây là bước inference-only trước freshN-best ranking; các câu “chưa tạo56” ở mục38 là lịch sử trước triển khai.
Checkpoint vẫn A55control epoch4 SHA256 `f805deb6917c18c5813059f82af5f106cf47e2834c9d7e1eb981bd120c0eb732`.
Không có optimizer hoặc cập nhật weights; nạp nativeContextualMemoryBridge, eval, requires_gradFalse cho toàn bộ model.

Decode cố định CTCprefixbeam16/nbest8/token_topk32+greedy/dedup, Transformer teacher-scoring batch4,
exactCTCscore, selector.5/alpha.8. Không attention/joint generation. Không reference trong decode/selection;
nhãn chỉ tính metric/oracle sau generation. Source55/protocol/vocab/metadata/hash được kiểm.

Mục đích: replay thật đủ1.229validation, so với CTC pool trong fullcacheA55 để kiểm paths/CTCgreedy,
predictioncacheparity và numeric score delta≤1e−3. Sai khác được báo, không ép đầu ra về cached text.
Guard CER<10%, WER/D/digits không xấu hơnA55full, parity/numeric/CTC; CER gain không ghi đè WER guard.
Không tựpromote vì ablation cũ đã có CER tốt hơn nhưng WER xấu hơn. Validation-informed policy, không test mới.

Có `comparison.json`, `prediction_comparison.csv`, metrics lite/fullA55/CTCgreedy/CIline-writer/oracle/rankinggap.
Timing lite đo mới, đồng bộGPU/exclude đọcảnh, tách encode/proposal/scoring. Fulltimingcũ chỉ là historical,
không lấy tỷ lệ fullcũ/litemới làm benchmark ghép cặp. Stagebenchmark dùng16ảnh train cân bằngwriter,
full/lite cùngảnh/alternatingorder, warmuptrain2 mỗi subprocess và bỏ2ảnhđầu khỏi trungbình.
Đây là pilot nhỏ trêntrain, không benchmarkweb/multiuser. Benchmark không dùng để tune quality.

Resume sau từngảnh, phục hồi đuôiJSONLghi dở, kiểm cache/protocol/completeSHA;
filelock ngănworkertrùng. ManifestrelativePOSIX tránhD:/d:. EnvironmentGPU/Python/Torch/Numpy gắnrun.
4tests qua: proposal+greedy/dedup/referencefree/immutability, frozenmode/policy, CER-WERguard, drivecase.
GPUQAvalidation1→2 kèm partialtailrepair, benchmark2→4 và reruncompletedcache giữ JSONL;
weights/buffers exact, no gradients, CTC/cachedpolicy khớp. PeakallocatedQA79.561.216bytes (~0,074GiB).
Không dùng sốQA làm evidenceaccuracy/speed chofullvalidation.

Hai bản sao notebook validation vàbenchmark đã execute không lỗi, có progress/bảng/biểuđồ/ảnh/reference/CTC/full/lite/CSV;
QAparentkhôngtorch, lowercase-drive regression qua, kernelsđóng trước checkerGPUđộclập.
Proof `runs/notebook56_preflight_20261122/preflight.json`, `runs/notebook56_validation_20261122/validation.json`,
`runs/notebook56_validation_20261122/delivery_verification.json`.
Main `runs/ctc_proposal_rescoring_20261122` chỉverifyprotocol, chưa chủđộngfullvalidation/benchmark chính.
Giữ nguyên55/sourceA55, khôngtraining/test/promote.

Cách chạy56: đóngkernelcũ; giữQA_MODE=False/MAX_NEW_IMAGES=0/RUN_DIRmặcđịnh;
bậtRUN_VALIDATION=True và nếu muốn bậtRUN_BENCHMARK=True, RunAll. Không cóRUN_TRAINING.
Các cờ mặcđịnhFalse. Saufullreplay mới triểnkhai trainN-best/Paretoranking nhưspec đã có.
Báo cáo `reports/CTC_Proposal_Rescoring_Implementation_20261122.md`.

## 40. Notebook56 hoàn tất — 22/11/2026

Cả validation1229/1229 và benchmark16/16done; audit đã kiểm protocol/code/data/images/cache,
metrics/CI/parity/timing/CSV, notebook khôngoutputlỗi, run56 giữ nguyên. Khôngmodeltraining/inference mới trong lần audit.
Weights vẫn A55epoch4 SHA256 `f805deb6917c18c5813059f82af5f106cf47e2834c9d7e1eb981bd120c0eb732`;
full/lite là hai cách decode cùngcheckpoint, không gọi đây là model56 được train mới.

| Policy | CER% | WER% | S/D/I | Exact | Digits |
|---|---:|---:|---|---:|---:|
| FullA55 | 9,1163 | 25,9706 | 5146/1623/871 | 106 | 205 |
| Lite56 | 8,9695 | 26,1311 | 5066/1616/835 | 103 | 202 |

Lite giảm123charerrors nhưng tăng31worderrors; ΔCER−0,1468pp/ΔWER+0,1605pp.
CIlineCER[−0,2343;−0,0705],writer[−0,2906;−0,0327]; WERline[+0,0260;+0,2926],writer[0;+0,3200].
WERguardFalse/allguardFalse, không phải runtimefailure. 1229/1229predkhớp cachedlitepolicy,
CTCpaths/greedyexact, maxattnscoreΔ7,6294e−5/CTCscoreΔ0.

Freshlitevalidation0,7121257s/ảnh = encode0,0648094(9,10%)+proposal0,5866341(82,38%)+scoring0,0606822(8,52%).
Decode1229ảnh~875,2giây, chưaIO/verify/tổnghợp. Fulltiming lịch sử5,6345s/ảnh không dùng làm pairedratio.
Benchmarktrain16/skipfirst2→14ảnh: full6,8620262s/lite0,6286389s,speedup10,9156881×,
16/16parity. Đây là pilotnhỏtrain, khônglatencyweb/multiuser. Prefixbeam là bottleneckmới.

83dòng thayoutput:15charbetter-wordbetter,24charbetter-wordequal,6charbetter-wordworse,
6charequal-wordworse,24cảhaixấuhơn,5charworse-wordequal,2cảhaibằng,1charequal-wordbetter.
Tổng36WERworse/16better/31equal; fullcorrect→litewrong5, ngượclại2. Khôngcódòngđổi chỉwhitespace,
khôngquyWERtăngđơnthuầndodấucách. CSV83examplesđãxuất.

Coverageprobe36WERregressions:11cócandidategiảmworderrorskhôngtăngcharerrorssoLite;
8cócandidatekhôngxấuhơnfullởcảhai;8cócandidateđạtfullWERvàgiữliteCER.
Referencechỉdùngphântích, khôngdecoding/trainingval. Đây làgiớihạnđểkhônghứarankingđơnthuầnsửamọicâu;
khôngchứngminhglobalWERkhôngthểgiảmbằngrankingởcâukhác. Pooloracle8,1020%,gap727lỗi chưađảmbảođạt.

GiữfullA55làmmốcWER, lite56làbaseline nhanhđãreplaythật. TrướcRanking57dựkiến,
tiềnkiểmtrain-onlycân bằngwriter: P0CTCbeam16/nbest8/topk32soP1beam32/nbest16/topk32,
đocoverageCER/WERoracle/diversity/preferencepairs/timing/memory vàgiữCTCgreedy.
Khóacấuhìnhtrướcmọifullvalidation mới, khôngsweeppolicytrênval. NếuđủhữuíchmớisinhfreshA55trainN-best,
CEcontrolsoCE+ranking, giữCNN/CTC/BN,2epoch/2218updates/arm, preflightweight/margin/LRtrain-only.
GatephảisođồngthờicùngpoolcontrolvàfullA55, WER≤25,9706% cùngCERgiảm/D/digits/latency.
NếuthiếucặpPareto, nghiêncứujointriskhoặcfallbackfullsearchtheobấtđịnhtừlitevớirulehọctrêntrain,
khôngreferencevalđểroute. Tốitiếnprefixbeamimplementationlàhướngspeedriêng, cầnpath/score/predparity.

Báocáo `reports/CTC_Proposal_Results_And_Candidate_Coverage_20261122.md`.
Audit `runs/ctc_proposal_review_20261122/verified_analysis.json`;
cases `runs/ctc_proposal_review_20261122/tradeoff_examples.csv`;
coverage `runs/lite_word_coverage_20261122/diagnostic.json`;
specprospective `runs/candidate_coverage_ranking_plan_20261122/next_experiment_spec.json`.
Chưatạo57/chưarankingtraining/khôngtest/khôngpromote. Đây vẫn là validation lịch sử đã dùng nhiều lần.

## 41. Tiền kiểm train64 và triển khai notebook57 — 22/11/2026

Đã thực hiện train-only coverage study64ảnh/64writers từ sourceA55, không gradient/update/validationinference.
P0=beam16/nbest8/topk32+greedy, P1=beam32/nbest16/topk32+greedy, selector.5/.8.
P0/P1 selectedCER1,9797/1,9567%,WER6,0423/6,1430%; đây là sốtrain64, khôngvalidation.
Marginal oracleCER1,4963→1,3582%,oracleWER4,1289→3,7261%,exactreferenceinpool49→50/64.
Paretopairs trungbình15,9063→68,9688, cả64ảnh cópair; selected bịdominated18→20ảnh.
Decode0,5933→1,1833s/ảnh (~1,995×), mộtP0pathkhôngcótrongP1 doapproximatebeam, không giảđịnhnested.

Quyết định trước fullrun: P1 dùng cache huấn luyện để tăng supervision, P0 dùng inference của cảhai nhánh để giữ tốc độ56.
Đã tạo `notebooks/57_Pareto_Candidate_Ranking_AB.ipynb`. Source vẫnA55epoch4 SHA256
`f805deb6917c18c5813059f82af5f106cf47e2834c9d7e1eb981bd120c0eb732`, nativeContextualMemoryBridge/contextactive/bridgeinactive/vocab278.
KhóaCNN/CTC/BN/positionencoding/bridgegate; chỉ mởdecoder/refinement.

A:cleanCE EOSweight3. B:cùngCE+0,1meanpair softplus(margin0,05−scoregood+scorebad).
Score matchinginference.5attn+.5CTC/lengthpenaltyalpha.8; CTCscore constantsource.
Good khôngxấuhơn cảcharerrors vàwhitespace-uniterrors, strictít nhấtmột; bỏcặpconflict.
Khôngreference tronggeneration, không chènGTcandidate; reference chỉ tạo trainlabels sau generation.
FreshP1cache toàn4.433train, gắn source/index/reference/signature vàerror/pair counts;
completeSHA gắnvàocheckpoint. KhôngriskA39/alignmentA35.
CE train-dropout, differentiablecandidate scorer eval-mode nhưngautograd, cảA/Bđềucompute để giữarithmetic/RNG; Aweight0.

2epoch/2.218updates/arm, uniform mỗiảnhmộtlần/epoch, globaloffset12/dropoutseed143,
microbatch1/accum4/FP32/clip1/AdamWwd1e−4, LRmaxdecoder2e−5/refinement5e−5,
warmup100/cosinefloor.05. Primaryepoch2 khôngbestepoch.
EvaluationP0A/B phảiCTCpredictions/paths/logps khớpsource56; so cảsourceLite8,9695/26,1311 vàfullA55 9,1163/25,9706.
GateBvsA: CERgiảm≥0,2pp/CIline+writernegative, WER/D/digitsno-worse,latency≤1,2×,peaktrainallocated<3GiB.
Mụctiêu tuyệtđối báo riêng: CERtốt hơnlitesource vàWER≤fullA55. AcontinueCEcũngcóthểtiếnbộ dùBtrượtgate.

5testsqua choParetopairs/gradientdirection/zero-pairs/invalidindices, scorergradientkhớpinference,
frozenfeatures vàmode-restoration. GPUprobe dòngtrain dài nhất158chars/index1489:
scoremaxdelta1,7881e−6; CEgradnorm38,567/weightedrank0,2377,ratio0,00616, chỉ làlocaldiagnostickhôngsuyratoàntrain.
UpdateLRđỉnh finite loss3,1887/CE3,1329/rankingraw0,5575,gradnormtrướcclip41,3273;
peak293.190.656bytes longline. QA2epoch×9ảnh/chunk4/4/1,
resume4→6 soliêntục6 modelrtol1e−5/atol2e−6,optimizeratol1e−6,
maxdeltaA3,2064e−7/B4,4238e−7. Torch/CUDARNG exact cảresume vàA/B, frozenCNN/CTC/BN exact.
PeaktrainallocatedQA403.213.824bytes (~0,376GiB), khônghứapeakmọiảnh. QAvalidation/P0parity/cache/CSVqua.

Hai bảnsaonotebook train/validationđãexecute khônglỗi, cóprogress/ETA/loss/metrics/ảnh/reference/CTC/sourceLite/sourceFull/A-B/CSV;
parentkhôngtorch, drivecaseregressionqua, kernelsđóngtrướccheckerGPUđộclập.
Checker tínhlại traincandidatelabels/pairs, metrics/selector, táilậpP0pred vàgiữsource55/56 bấtbiến.
Proof `runs/candidate_coverage_preflight_20261122/diagnostic.json`,
`runs/notebook57_preflight_20261122/preflight.json`, `runs/notebook57_validation_20261122/validation.json`,
`runs/notebook57_validation_20261122/delivery_verification.json`.
Main `runs/pareto_candidate_ranking_ab_20261122` chỉverifyprotocol, chưa fullcache/train/validation57.
Khôngtest/promote, khôngsửa source/lịch sử55/56. SốaccuracyQA không phải evidence gain.

Cáchchạy57: đóngkernelcũ, giữQA_MODE=False/MAX_NEW_UPDATES=0/RUN_DIRmặcđịnh;
bậttrain/tắtvalidation RunAll, tựtạocache P1trước(cóthểlâu vìCPUbeam), checkpoint20update/cuốiepoch.
A/Bdone thìtắttrain/bậtvalidation RunAll. CờmặcđịnhFalse. Budgetdương chỉgiới hạntrainingupdates,
khôngbỏqua cache chung đầyđủ. Báocáo `reports/Pareto_Candidate_Ranking_Implementation_20261122.md`.

## 42. Notebook57 hoàn tất và chẩn đoán hiệu quả ranking — 23/11/2026

Cả A/Bdone2epoch/2.218update, fullvalidation1.229dòng. Audit xác minh code/protocol/data/images,
source/frozenCNN-CTC-BN, sampletrace4.433ảnh mỗi epoch và cùngA/B/RNG,
cache4.433ảnh/4.432ảnhcópair/tổng305.822pairs, errors/preference labels,
loss=CE+branchweight×ranking, checkpoint/metrics/bootstrapCI. Notebook khôngoutputlỗi.
Không thấy lỗi thiếu cache hoặc bỏloss; kết quả âm đối với recipe đã thử, không quy kết cơ chế thất bại khi chưa đủ bằng chứng.

| Endpoint | CER% | WER% | Charerrors | Worderrors | Exact |
|---|---:|---:|---:|---:|---:|
| Source lite56 | 8,9695 | 26,1311 | 7517 | 5048 | 103 |
| A57 CE | 8,9659 | 26,0845 | 7514 | 5039 | 103 |
| B57 Pareto | 8,9671 | 26,0845 | 7515 | 5039 | 103 |
| Full A55 | 9,1163 | 25,9706 | 7640 | 5017 | 106 |

B−A ΔCER+0,0011932pp/1lỗi, ΔWER0; CI95CERline[−0,0106813;+0,0119629],writer[−0,0076270;+0,0085676],
WERline[−0,0307630;+0,0260214],writer[−0,0259180;+0,0267614], chứa0.
B S/D/I5063/1614/838, A5065/1611/838; digitsB203/A202.
GateCER.2pp/CInegative/D/digits khôngqua, WERno-worse/latency/memory qua. Không tuyên bố ranking có lợi.
A/B tốt hơn sourceCER chỉ3/2lỗi, cùng bớt9worderrors; còn22worderrors cao hơnfullA55, khôngđạtmục tiêuWER.
Source→A đổi54câu,26charbetter/21worse; source→B đổi59,28better/24worse;
A→B đổi11,5better/6worse. Các thay đổi nhỏ triệt tiêu, không chọn57 làm modelmới chỉ vì điểmCER thấp hơn rất ít.
CTCgreedy vẫn9,5769/28,3777%, paths/logps/predictions exact; oracleP0 vẫn8,1020%, gapA0,8639/B0,8651pp.

Checkpoint A57 `runs/pareto_candidate_ranking_ab_20261122/A/epoch_02.pt`,
SHA256 `c89cff141b46da9e93da9a1c5dd6d8225a5df24cf3a6c51121747bcd1e621d71`;
B57 SHA `e5c843338e2198ed6a19acc1a7a5d877333d7bc6f153efa53f4b6b3bcac21e9b`.
Đây là điểm quan sát, không auto-promoted. Nguồn nghiên cứu ổn định vẫnA55epoch4,
SHA `f805deb6917c18c5813059f82af5f106cf47e2834c9d7e1eb981bd120c0eb732`, với full/lite làhai policyđãbiếttradeoff.

Mean trainingCE A0,501635→0,487620; B0,501853→0,487796.
Rawrankingloss A0,585875→0,585401, B0,584304→0,581708. Không so totalA/B trực tiếp vìB cóthêmrankterm.

Train64-only rescore P0/P1 (cùng64ảnh study nguồn, khôngprefixgenerationhoặcvalidationinference mới):
TFcharaccuracy source88,8352→A89,2035/B89,1805%; CE/token0,38933→0,37080/0,37063.
P1 meanrankingloss0,59874→A0,59811/B0,59371;
fractionpairscorrectmeanimage72,3175→A72,4057/B72,5367%; selected-dominatedimages20→A20/B21.
P0 trainCER1,9797→A2,0028/B2,0258%,WER6,0423→A6,1430/B6,3444%.
P1 trainCER1,9567→A2,0028/B2,0258%,WER6,1430→A6,3444/B6,5458%.
Mẫu nhỏ in-sample; cho thấy score/loss chỉ thay đổi nhẹ và không sửa top1 rõ rệt, không phải bằng chứng chỉ overfit/khônggeneralize.
Không suy ra ranking gradient “chết” hoặc CE luôn xung đột chỉ từnorm của một dòng dài ởQA.

Ưu tiên trước lượt train mới: chẩn đoán hardpairs trêntrain, tập trung các Paretopairs bịxếpsai/topscorehoặcchưathỏamargin,
đo active-pair coverage, CE-vs-rank gradient trên nhiều ảnh thông thường, và khả năng sửa top1 trong shortfit riêng.
Có thể táisửdụngcacheP1 sourceA55của57 read-only sau kiểm source/policy/signature, không sửa cachecũ.
Không mặc định nối thêmepoch/tăngweight đểfulltraining; hiệu chỉnh quy mô chỉ dựa tiềnkiểmtrain rồi khóatrướcval.
Nếu thiếucandidateđúng thì ranking không tự tạo được; nhánhcoverage/fallback theo uncertainty học từtrain vẫn là phươngán riêng.
GiữCNN/CTC vàinferenceP0 cốđịnh, khôngvalpolicy sweep/ref-per-line routing/test/promote.

Evidence: `runs/pareto_training_review_20261123/verified_analysis.json`,
`runs/pareto_transfer_probe_20261123/diagnostic.json`.
Specprospective `runs/focused_ranking_diagnostic_plan_20261123/next_experiment_spec.json`.
Không trainingupdate trong lần kiểm toán/probe, không sửa run57/source. Chưatạo58/chưafulltrainingmới.
Mọi sốvalidation vẫn là validation lịch sử dùng nhiều lần; chưa có independent-writer evaluation mới.

## 43. Notebook58 — Hard-word ranking ưu tiên WER (23/11/2026)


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

## 44. Notebook58–59 — Audit WER và cải tiến ngôn ngữ (23/11/2026)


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

## 45. Notebook60 — Candidate từ vốn từ train (23/11/2026)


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

## 46. Notebook61 — Tìm kiếm hai bước (23/11/2026)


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

## 47. Notebook62 — LM phân biệt hoa/thường (24/11/2026)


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

## 48. Notebook63 — Nghiên cứu mục tiêu WER dưới15% (24/11/2026)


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

## 49. Notebook64 — Confidence và segment CTC A/B (24/11/2026)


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

## 50. Notebook64 — Hoàn tất, không cải thiện (24/11/2026)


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

## 51. Notebook65 — Joint line alignment A/B (24/11/2026)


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

# Sau notebook53: lộ trình hướng tới CER dưới10%

Ngày21/11/2026. Mục tiêu được hiểu là **corpus CER dưới10% trên cùng validation1.229dòng**, NFC, giữ dấu/hoa-thường/khoảng trắng/dấu câu. Đây vẫn là validation lịch sử, không phải test độc lập mới.

## 1. Kết quả53: chưa có lý do tiếp tục mở rộng đường decoder này

| Validation, fixed epoch2 union | A53 | B53 |
|---|---:|---:|
| CER% | 13,8916 | 13,8415 |
| WER% | 37,9335 | 37,9025 |
| S/D/I | 7288/3095/1259 | 7312/3055/1233 |
| D_end | 1243 | 1239 |
| Digit edits | 339 | 343 |
| Exact | 44 | 42 |
| Inference giây/ảnh | 5,169 | 7,207 |

B−A chỉ giảm42lỗi ký tự, CER−0,0501pp/WER−0,0311pp. CI95writer ΔCER[−0,1712;+0,0462] và ΔWER[−0,1903;+0,1251] đều chứa0. Tốc độ chậm hơn39,43%, chữ số thêm4edit. **Không đạt gate; không chạy thêm nhiều seed hoặc thêm decoder gate trên cơ sở kết quả này.**

Cảhai đủ2epoch/2.218update,8.866draw và4.433ảnh train khác nhau. Frozenstate/BN exact; CTCgreedy giống source trên toàn1.229ảnh. Các ràng buộc kỹ thuật đã đúng nhưng không mang lại lợi ích chất lượng đủ lớn.

Attentiongreedy A/B vẫn CER42,0149/41,6748%; I tăng tới9675/9841. CTCgreedy giữ nguyên khoảng14,7495% vì encoder/CTC đã bị khóa theo thiết kế. Không gọi CERunion13,84% là CERattention.

## 2. Khoảng cách đến mục tiêu cần giải quyết bằng lỗi thực tế

Checkpoint có CER/WER quan sát tốt nhất trên chuỗi validation này vẫn là **B52: CER13,7842%, WER37,8404%**,11.552lỗi/83.806ký tự:
`runs/contextual_coverage_ab_20261120/B/epoch_02.pt`.
Model này chưa qua mọi guard deletion/chữ số và chưa được tự promote.

Với83.806ký tự, strictCER<10% yêu cầu **tối đa8.380lỗi**. Cần giảm thêm **ít nhất3.172lỗi**, tương đương **27,46% số lỗi hiện tại**. Vì vậy vài thay đổi0,05–0,3pp không đủ.

Oracle chọn candidate ít lỗi nhất bằng nhãn đúng của A53/B53 vẫn CER12,7747/12,7175%. B53selector gap1,1240pp. Ngay cả chọn hoàn hảo trong pool hiện tại vẫn chưa tới10%; cần cải thiện khả năng đọc/sinh candidate. Oracle không phải giới hạn của mọi decoder hoặc của cả bài toán.

## 3. Lỗi không chỉ nằm ở dấu hoặc lớp ký tự hiếm

Phân loại7.085substitution của B52 theo alignment đang dùng:

| Loại | Số lỗi |
|---|---:|
| Khác chữ gốc hoặc ký hiệu | 5.349 |
| Chỉ khác combining marks/dấu | 1.360 |
| Chỉ khác hoa-thường | 375 |
| Kết hợp dấu và hoa-thường | 1 |

Còn3.393deletion và1.074insertion. Phần thay thế chữ gốc/ký hiệu và bỏ sót lớn hơn phần chỉ sai dấu. Do đó một head sửa dấu hoặc post-correction ngôn ngữ không đủ cơ sở để hứa giảm toàn bộ3.172lỗi.

Có159ký tự thực sự xuất hiện trong train,144trong validation; vocabulary hiện có278token gồm4special và274ký tự.115ký tự trong vocabulary không xuất hiện train, nhưng **không có output B52 dùng ký tự ngoài alphabettrain**, và validation chỉ có một ký tự reference chưa thấy trongtrain. Xóa lớp thừa khó giải thích hoặc giải quyết plateau.

83.581/83.806ký tự reference thuộc lớp xuất hiện≥100lần trongtrain. Chỉ225ký tự thuộc lớp ít hơn100lần hoặc chưa thấy. Các lỗiS/D ở nhóm hiếm không đủ ngân sách để giải quyết3.172lỗi. Không ưu tiên classweight/rareclass như can thiệp chính.

Điểm chẩn đoán nếu bỏ hoa-thường/dấu cho cả reference vàprediction: CERcasefold13,2890%; bỏdấu11,8941%; bỏcảhai11,3978%. Đây là phép thử để phân loại khó khăn, **không phải CER mới, không thay đổi endpoint hoặc mục tiêu**. Ngay cả phép thử đã bỏ nhiều phân biệt ngôn ngữ cũng chưa dưới10%.

## 4. Kiểm tra learning signal, không gán nguyên nhân thiếu bằng chứng

Trên32ảnh/32writerTRAIN, tại featureCNN đã tách khỏi backbone, sourceA53 ởeval:

- Trung bình tỷ lệ `||0.1 g_CTC|| / (||g_TF+KL|| + ||0.1 g_CTC|| + ||0.426 g_risk||)` là8,69%.
- CosineCTC vớiTF/KL trung bình0,0029; với tổnggradient0,1035.
- Không có ảnh nào trong32ảnh có cosineCTC/tổng âm.
- Posteriorcandidate lớn nhất trung bình0,6463; entropy0,8100. Không kết luận risk đã hoàn toàn mất gradient.

Đây là feature-spacegradient ởeval, không phải gradienttham số/Adamstep trong training có dropout. Không chứng minh các loss cũ chống lại CTC hoặc gây plateau. Tuy nhiên53 không thể cải thiện CTC khi cố định nó; giai đoạn tiếp theo cần cho phần nhận dạng ảnh được học trực tiếp, thay vì tiếp tục chỉ chỉnh phần đã bị giới hạn bởi candidatepool.

## 5. Hướng ưu tiên: CTC-first visual relearning, sau đó thích nghi Transformer

Audit phân bổ ngân sách cũng cho thấy nhóm61–90ký tự chiếm83,08%ký tự validation nhưng chỉ nhận51,55%draw ở53; nhóm≤30chiếm1,62%ký tự nhưng15,66%draw. Đây là lengthbalancing có chủ đích, không phải bug. Với mục tiêu corpusCER, recipe mới sẽ dùng uniformshuffle và lossCTC chuẩn hóa theo tổng ký tự trong minibatch, để thử một baseline giám sát sạch trước khi thêm module.

**Giữ DenseNet–Transformer làm kiến trúc chính.** Thay cách tổ chức training thành hai giai đoạn, không chuyển sang gọi một model khác là kết quả của đề tài.

### Giai đoạn1: học lại CNN và CTC bằng giám sát sạch

- Nguồn dự kiến cố định A53control, SHA256 `536290a0f0a4c8a9c284d7c68393b46ef2b2fbfd02c715ee73fc946b5ec4786f`. Đây là nguồn nghiên cứu đối chứng, không phải claim tốt nhất vềCER. CNN/CTC của nó giống A52, decoder đã qua adaptation53.
- A53 có bốn gate khóa0: chỉ được chuyển về native4×64 sau khi kiểm metadataA, gate0 và statekeys. Không bỏ trainedgates của B53 bằngstrictFalse.
- Khóa decoder/visualrefinement; mở DenseNet, CTCcontext vàCTChead. Giữ BNrunningstatistics ởeval trong fine-tuning microbatch1, nhưng cho phép BNaffine học.
- Dùng **supervisedCTC làm loss tối ưu chính**, không dùng legacyN-best risk và pseudoalignmentA35 trong giai đoạn này. Đây khác notebook50 chỉ tăngCTC0,1→0,3 trong cùng compoundobjective.
- CTCobjective là `sum_i NLL_CTC_i / sum_i target_chars_i` trong mỗi nhóm accumulation4, không lấy trung bình các loss đã chia riêng theo độ dài từng ảnh. Đây là surrogate log-likelihood phù hợp đơn vị ký tự, không phải tối ưuCER trực tiếp hoặc bằng chứng chắc chắn tốt hơn.
- AdamW, FP32, accumulation4, clip1; warm-up vàcosine theo globalupdate, không khởi động lại lịch mỗi hai epoch. ProposedLRmax encoder1e−4/context2e−4/head1e−4, weightdecay1e−4, warmup200update, floor0,05×max. Các giá trị này cần technical preflight, chưa là kết quả tốt đã xác nhận.
- Uniformshuffle ở cảhai nhánh: mỗi epoch cả4.433ảnh đúng một lần, globalepoch0…7, thay permutation theo epoch.8epoch/8.872update mỗi nhánh. Endpoint cố địnhepoch8, điểm theo dõi1/2/4; không chọn epoch có điểm đẹp sau khi xem. Giữ độ phủ đầy đủ, nhưng không giữ quotaα0,45 cũ.
- **A/B mới chỉ kiểm augmentation:** Aảnh chuẩn, Bthêm scale/slant nhẹ ởtrain. CTC-only/schedule/budget/BN/uniformsampling/token-normalization là điều kiện chung của recipe mới. So với model cũ là tiến bộ kỹ thuật của cảrecipe, không chứng minh riêng một thành phần gây toàn bộ gain.

Augmentation dự kiến probability0,5: horizontalstretch0,9–1,1 và horizontalshear−0,12…0,12, fit-to-canvas với nền trắng và không cắt nét. Không globalrotate vài độ trên dòngrất dài, vì fit-height có thể thu nhỏ chữ mạnh. Không blur/erase nét hoặc xóa dấu ở bước đầu. Aidentity phải khớp pixel loader cũ; validation luôn ảnh chuẩn. Cần QC hình và tính tái lập trêntrain trước khi khóa protocol54.

CTCgreedy validation nhanh hơn nhiều so với chạy union toàn bộ ở mỗi mốc. Mốc nghiên cứu: CTC tiến về≤12% tại4epoch, rồi khoảng10–10,5% ở8epoch. **Đây là mốc kiểm tra hướng đi, không phải cam kết hoặc mục tiêu cuối đã đạt.** Nếu vẫn trên13% hoặc train/val phân kỳ ở8epoch, không nối thêm hàng chục epoch mặc định.

### Giai đoạn2: thích nghi lại Transformer với encoder đã tốt hơn

Sau khi có checkpointCTC đủ tiến bộ, khóa encoder/CTC và thích nghi decoder/visualrefinement. Nếu dùng alignment, tạo target từ **CTC mới trên train**, không mặc nhiên kéo theo teacherA35 cũ; giai đoạn đầu không cần risk trên cacheA39 đã lệch xa mô hình.

Sau đó đánh giá **pipeline DenseNet–Transformer union cuối cùng** trên đủ1.229dòng, giữ định nghĩaCER gốc. CTCgreedy<10% không tự động đồng nghĩa union<10%; decoder có thể xếp hạng xấu hơn. Phải báo CTC-only/attention/hybrid riêng và làm ablation cùngcandidatepool nếu muốn định lượng đóng gópTransformer.

Mục tiêu cuối là strictCER<10% đồng thời báoWER/S/D/I/chữ số/Exact/latency. Lợi ích tuyệt đối của recipe và kết luận A/Baugmentation là hai câu hỏi khác nhau: nếu A đạt mốc tốt nhưngB không vượt gate, vẫn ghi nhận tiến bộ A và không tuyên bố augmentation có lợi. Không đổi các gate hồi tố để gọi B thành công.

## 6. Cơ sở nghiên cứu và phương án dự phòng

[Retsinas et al., Best Practices, DAS2022](https://arxiv.org/html/2404.11339v1) nghiên cứu tiền xử lý, pooling vàCTCshortcut; hỗ trợ việc xem lại cách huấn luyện phần thị giác thay vì chỉ decoder. Không có bảo đảm recipe mới sẽ vượt10% trên dữ liệu địa phương.

[HTR-ConvText](https://arxiv.org/html/2512.05021v1) công bố HANDS-VNOnDB với cùng sốsplit4433/1229/1634, báoCERtest3,45%. Tác giả dùngencoder65,9M, ảnh512×64, augmentation, warmup/cosine/weightdecay/EMA vàGPUA100/H100 với batch64. Chưa đối chiếu chính xác raster/normalization/charset với bản địa phương; sốpaper **không phải** sốcủadựán. Nó cho thấy10% không phải giới hạn cố hữu của tên dataset, nhưng không thể chép nguyên cấu hìnhbatch64/LR1e−3 lênGTX1650.

Nếu giai đoạnCTC-first không đủ tiến bộ, bước sau là đối chiếu một baseline công khai trên **cùngPNG và metric**, hoặc nghiên cứu pretrainedDenseNet/feature-distillation phù hợp4GiB. Các baseline ngoàiDenseNet chỉ làm đối chứng, không thay đề tài.

LocalWordtrain có66.991mẫu/153source, không có basename nào ngoài whitelistLineTrain. Có thể xem xét Word/segmentCTCviews để tăng giám sát nét sau khi kiểm rawwriter/label/OOV. Đây không phải66.991mẫu handwriting độc lập mới hoặc người viết mới; lịch sử đã cóWord/segment, nên không gọi việc này là ý tưởng chưa từng thử. Không đọcWordvalidation/test trong inventory lần này.

## 7. Artifact và trạng thái

- Audit53: `runs/protected_readout_review_20261121/verified_results.json`, tính lại metrics/CI, code/data/cache/source/frozenstate vàactualcoverage; source/run53 không đổi.
- Ngân sách lỗi: `runs/sub10_error_budget_20261121/diagnostic.json`.
- Gradient: `runs/ctc_learning_signal_20261121/diagnostic.json`, chỉtrain,0optimizerupdate.
- Spec tiếp theo: `runs/sub10_visual_relearning_plan_20261121/next_experiment_spec.json`.
- Verifier: `runs/sub10_research_verification_20261121/verification.json`.

Chưa tạo notebook54, chưa có fulltraining/validation củarecipe mới, không đọc test, không promote checkpoint hoặc đổi metric. Không cam kết chắc chắn sẽ xuống10%; mốc đo và điều kiện đổi hướng được chốt trước để tránh tiếp tục nhiều thí nghiệm nhỏ không đủ ngân sách lỗi.

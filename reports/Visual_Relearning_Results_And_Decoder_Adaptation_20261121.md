# Kết quả notebook54 và bước thích nghi Transformer

Ngày21/11/2026. Cả A/B đã hoàn tất8epoch/8.872update; validation đầy đủ1.229dòng,83.806ký tự.
Notebook lưu không có output lỗi. Đây là **validation lịch sử**, đã dùng nhiều lần cho nghiên cứu; không phải test độc lập.

## 1. Kết quả chính: CTC đã xuống dưới10%

| Endpoint CTC greedy | A CER% | B CER% | A WER% | B WER% |
|---|---:|---:|---:|---:|
| Nguồn A53 | 14,7495 | 14,7495 | 41,7383 | 41,7383 |
| Epoch1 | 13,9775 | 13,4346 | 39,9472 | 38,6479 |
| Epoch2 | 12,3917 | 11,9514 | 36,1218 | 34,9519 |
| Epoch4 | 10,8811 | 10,5386 | 32,0582 | 31,3386 |
| **Epoch8 — endpoint định trước** | **10,4682** | **9,5769** | **30,5466** | **28,3777** |

Nguồn→B8 giảm5,1727điểm phần trăm CER/4.335lỗi, tương đương35,07% số lỗi CTC nguồn.
So nguồn là hiệu quả của **cả recipe mới**, không quy toàn bộ cho augmentation hoặc CTC-only.

So A8, B8 giảm0,8913ppCER và2,1690ppWER; CI95% ΔCER theo dòng[−1,0282;−0,7573], writer[−1,1416;−0,6675].
34/35writers có CER B tốt hơn A. S/D/I của A8=5802/1789/1182, B8=5243/1741/1042.
Digits230→226, exact64→76, latency46,97→47,51ms/ảnh.
Tất cả gate định trước ở epoch8 đều qua: CER≥0,5pp, CInegative, WER/D/digitsno-worse, latency≤1,2×,peak<3GiB.
Không chọn checkpoint epoch8 vì thấy điểm đẹp: đây là endpoint đã khóa trước training.

**Checkpoint CTC nghiên cứu ưu tiên:** `runs/ctc_visual_relearning_ab_20261121/B/epoch_08.pt`.
SHA256 `990cf21f65f20c2c49a1b55a23feb1864fbe6e2652ea6096641199861b66a612`.
Model native ContextualMemoryBridge, contextactive/bridgeinactive, vocab278; không dùng loaderProtectedDenseReadout53.
Không tự thay checkpoint demo.

B8 có8.026lỗi, trong khi strictCER<10% trên83.806ký tự cho phép tối đa8.380lỗi.
Biên hiện tại chỉ354lỗi: cần bảo vệ kết quả này khi thích nghi decoder.
**Đã đạt mục tiêu số học dưới10% cho CTC greedy; chưa có số hybrid/Transformerunion mới dưới10%.**
B52 hybrid13,7842%/37,8404% vẫn là kết quả hybrid đã đo trước đó; không đồng nhất hai chế độ decode.

## 2. Điểm yếu còn lại

### Khác biệt phong cách người viết và khái quát hóa

B8train32 CER1,9856%/NLL0,0988, validationCER9,5769%/NLL0,4529.
A8train32 CER0,7671%/NLL0,0498 nhưng validationCER10,4682%/NLL0,5447.
AvalidationNLL tăng từ0,5178 tại epoch4 lên0,5447 tại8, dù CER còn giảm nhẹ; B tiếp tục giảmNLL0,4759→0,4529.
Đây là dấu hiệu A dễ ghi nhớ hơn, B có regularization tốt hơn; **train32 là mẫu nhỏ, không phải ước lượng toàn train**.
Không kết luận B đã overfit chỉ từ độ chênh này hoặc mặc định thêm hàng chục epoch.

Năm writer đóng góp nhiều lỗi nhất chiếm42,26% tổng lỗi B8. Hai writer id_0114/id_0141 có CER25,13%/23,54%,
gây2.214lỗi (27,59%).145dòng có CER>20% gây35,06% tổng lỗi.
Đây là các nhóm mô tả khó khăn, **không loại chúng khỏi validation hoặc đem ảnh của họ vào train**.

### Nhầm nét chữ, dấu và ranh giới

8.026lỗi gồm5.243thay thế (65,33%),1.741xóa,1.042chèn.
Thay thế gồm3.816khác chữ gốc/ký hiệu,1.109chỉ khác dấu,315chỉ khác hoa/thường,3khác cảhai.
Các cặp phổ biến: n→m114, m→n72, u→n68, C→c49, n→u46, b→h38.
Cần cải thiện khả năng phân biệt nét và ngữ cảnh, không chỉ xử lý dấu hậu kỳ.
Khoảng trắng bị xóa239/chèn126; đây là một phần liên quanWER, không được gán toàn bộWER cho riêng khoảng trắng.

CER theo độ dài:≤30ký tự17,06% (79dòng),31–60:9,05%,61–90:9,41%,>90:10,77%.
Dòng ngắn cóCERcao nhưng chỉ232/8.026lỗi; không chuyển toàn bộ sampling sang dòng ngắn chỉ để sửa nhóm nhỏ.
Exact chỉ76/1.229=6,18% dù corpusCER<10%; WER vẫn28,38%.
Do đó kết quả chưa tương đương nhận đúng trọn câu hoặc sẵn sàng cho mọi ảnh thực tế.

## 3. Decoder cần thích nghi với encoder mới

Probe read-only dùng32ảnh train cân bằng writer, greedy trên8ảnh đầu của chính tập này:

| Diagnostic train-only | A53 nguồn | B54 encoder mới, decoder giữ nguyên |
|---|---:|---:|
| CTC CER train32 | 8,8899% | 1,9856% |
| Teacher-forced char accuracy | 90,1625% | 79,1968% |
| Teacher-forced CE/token | 0,3590 | 0,8233 |
| Attention greedy CER train8 | 29,8729% | 62,0763% |

Đây là bằng chứng chẩn đoán sự không tương thích giữa decoder cũ và đặc trưng ảnh mới,
không phải CERattentionvalidation62%. Khóa decoder ở54 là thiết kế giai đoạn1, không phải lỗi checkpoint.
Không dùng decoder cũ để rescore mù quáng rồi coi hybrid chắc chắn giữ được9,58%.

## 4. Ưu tiên tiếp theo: thích nghi decoder, bảo vệ CTC

**Bước tiền kiểm:** nạpB54native đúng metadata/signature/vocab; khóa DenseNet/CTCcontext/head và toàn bộBNstats.
Xác minh CTC đầu ra/greedy giống source trước và sau adaptation.
Không tiếp tục unfreeze CNN trong bước này vì đang có baselineCTCđạt mục tiêu cần giữ.

**Giai đoạn2 dự kiến:** mở Transformerdecoder vàvisualrefinement, giám sát bằng nhãn train thật.
Không mang theo riskA39 hoặc pseudoalignmentA35 vì encoder hiện tại đã thay đổi đáng kể.
Ưu tiên khôi phục decoder bằng cleanCE cóEOSweight trước; nếu làm A/B,
A=cleanCE, B=cùngCE+alignmentKL0,05 từ **B54CTC trên train**.
Chỉ alignment là treatment, cùng sampling/budget/source/RNG. Targetalignment phải gắn hashcheckpointB54,
đúng frame/memorymap, không đọc validation/test để tạo target.

Thiết kế ban đầu4epoch/4.436update mỗi nhánh, monitor1/2/4, endpoint cố định4.
LR/optimizer/schedule/guard cụ thể cần technical preflight rồi khóa protocol trước fullrun;
không chọn theo validation và không chạy một lượt training mới trong lần phân tích này.

**Đánh giá:** báo riêng CTCgreedy, attentiongreedy và fixedunion cũ0,5/alpha0,8 trên cùng1.229dòng;
CTCgreedy luôn có trong candidatepool. So hybrid với chínhCTCbaselineB54, không chỉ với modelhybridcũ13,78%.
Đo thêmoraclepool vàrankinggap để biết cần cải thiện candidate generation hay scoring.
Không dò trọng số fusion trên validation để giữ ngưỡng10%, không chọn kết quả từng dòng bằng reference.
Nếu hybrid tệ hơnCTC thì giữCTC làm baseline/dự phòng được công bố đúng tên, không promotehybrid.

Mục tiêu bước sau là **hybridstrictCER<10% vàWERkhông xấu hơnCTC28,3777%**, đồng thời theo dõiS/D/I/digits/latency.
Transformer có thể không đạt ngay hoặc không vượtCTC; cần ablation cùngpool để xác định đóng góp thực tế.

Sau khi decoder ổn định mới ưu tiên nâng độ bền phong cách người viết: augmentation có kiểm soát,
train-writer-balanced/hardness train-only hoặc dữ liệu train bổ sung đã audit.
Không dùng ranking writer khó của validation để thiết kế sampler theo danh tính của họ.
Chưa có người viết độc lập mới và test cũ đã từng dùng; không gọi validation dưới10% là bảo đảm trên ảnh ngoài phân phối.

## 5. Kiểm toán và trạng thái

`scripts/review_visual_relearning_results.py` kiểm hash code/data/images, source, signature,
metrics từpredictions, bootstrapCI, actualsampletrace, đúng4.433ảnh/epoch/cùngA-B,
checkpoint/frozenstate/BNbuffer từngmốc. Không sửa run54.
Proof: `runs/visual_relearning_review_20261121/verified_analysis.json`.
Probe: `runs/visual_decoder_transfer_20261121/diagnostic.json` — train-only,0optimizerupdate,khôngval/testinference.
Specprospective: `runs/decoder_adaptation_plan_20261121/next_experiment_spec.json`.
Chưa tạo notebook55, chưa huấn luyện decoder hoặc promote model.

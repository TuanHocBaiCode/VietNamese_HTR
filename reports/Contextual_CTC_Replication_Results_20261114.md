# Notebook45: contextual CTC cải thiện lặp lại ở ba seed

Ngày14/11/2026. Run mới: `runs/contextual_ctc_replication_20261113`.
Reference seed42: `runs/contextual_ctc_ab_20261113`.
Proof đối soát: `runs/contextual_ctc_replication_review_20261114/verified_results.json`.
Script: `scripts/review_contextual_ctc_replication_results.py`.

## Kết quả chính

Contextual CTC đạt gate đã chốt ở cả ba seed sampling/dropout. Hai seed mới bắt đầu từ cùng A43,
không train tiếp từ B44; context init42 và các thành phần khác giữ nguyên. Mỗi nhánh đủ2epoch/2.218updates,
đánh giá epoch2 bằng union selector0,5/0,8 cố định, trên cùng1.229ảnh/35writer validation.

| Seed sampler | A CER (%) | B CER (%) | ΔCER, điểm % | A WER (%) | B WER (%) | ΔWER, điểm % |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 23,9517 | 17,0751 | −6,8766 | 53,7685 | 46,3713 | −7,3972 |
| 1337 | 22,5712 | 17,0382 | −5,5330 | 53,5925 | 46,7026 | −6,8899 |
| 2026 | 23,3468 | 16,7327 | −6,6141 | 53,4010 | 45,7190 | −7,6820 |

Mean paired ΔCER = **−6,3412điểm %**, sampleSD **0,7121**.
Mean paired ΔWER = **−7,3230điểm %**, sampleSD **0,4012**.
Không chuyển số này thành khoảng tin cậy tổng quát từ ba seed.

Khác notebook41 trước đây, lần này WER cải thiện ở cả ba seed và cả các guard lỗi chữ số đều đạt.
Đây là bằng chứng ổn định hơn cho can thiệp contextual CTC trong cấu hình đang dùng.

## Lỗi mất ký tự, chữ số và bất định theo writer

| Seed | D A→B | D ở một phần ba cuối reference A→B | Edit chữ số A→B | CI95 ΔWER theo writer, điểm % | Latency B/A |
|---|---:|---:|---:|---:|---:|
| 42 | 8.752→4.684 | 3.578→1.769 | 881→605 | [−8,5424; −6,2532] | 1,05545× |
| 1337 | 7.449→4.323 | 3.218→1.647 | 915→586 | [−7,7453; −5,9684] | 1,02499× |
| 2026 | 8.003→4.279 | 3.443→1.682 | 879→544 | [−8,6498; −6,7383] | 1,00033× |

Mỗi seed đều đạt WER giảm≥0,5điểm %, CI95 ΔWER theo dòng và writer có cận trên<0;
CER/D/D_end/digit edits không tăng, mean union latency≤2×. Mean paired ΔWER cũng đạt ngưỡng.
Timing bỏ2warmup/nhánh, còn1.227ảnh; chạy tuần tự trên cùng máy nên chịu ảnh hưởng tải nền.
Không diễn giải chênh lệch timing giữa seed là tác động nhân quả của seed.

Trong từng seed, cả35/35writer cải thiện cảCER lẫnWER. Đây là cùng35writer lặp lại,
không phải105writer khác nhau. Gate context cuối: +0,2213/−0,2279/−0,2250;
gate âm hợp lệ với tanh residual, không phải lỗi huấn luyện.

| Đường giải mã B | Seed42 CER/WER (%) | Seed1337 CER/WER (%) | Seed2026 CER/WER (%) |
|---|---:|---:|---:|
| Attention greedy | 45,9263 / 70,1781 | 46,2401 / 70,5922 | 46,8248 / 71,2651 |
| CTC greedy | 17,8460 / 50,6885 | 18,0333 / 51,0715 | 17,5572 / 50,2847 |
| Union primary | 17,0751 / 46,3713 | 17,0382 / 46,7026 | 16,7327 / 45,7190 |

Điểm nghẽn attention lặp lại ở cảba seed. Union vẫn tốt hơn CTC greedy;
không bỏ Transformer chỉ từ kết quả greedy. Finite-pool oracle CER15,6325/15,7232/15,3354%,
gap selector chỉ1,4426/1,3149/1,3973điểm CER: dò selector đơn thuần không xử lý phần lớn lỗi còn lại.

Chữ số vẫn còn544–605edit trên1.137reference digits; số dòng khớp toàn bộ của B chỉ17–22/1.229.
Mô hình chưa đủ chính xác để tự động coi mọi bản chép là đúng.

## Kiểm chứng và giới hạn

Đối soát đọc lại predictions của cảsáu nhánh, tính lại metrics/selector/CER-WER bootstrap/digit edits,
so sánh summary với bảng đã lưu. Kiểm code/data/image/cache hashes, toàn bộ4.433train supports,
4.433teacher targets, version/branch/checkpoint signatures,2218updates/logfinite/context gate/gradient vàmemory.
Run44/45 được snapshot trước/sau để bảo đảm không đổi trong lượt đối soát; không optimizer update, không đọc test.

Ba seed thay sampler/dropout từ cùng checkpoint và context initialization. Validation lịch sử đã được dùng nhiều lần;
không có thêm writer độc lập hoặc pretraining độc lập. Không gộp35writer×3seed thành105writer,
không chọn bestseed, không gọi đây là test độc lập mới hoặc tự thay inference đã khóa.

## Quyết định cho bước tiếp theo

Giữ **B44 seed42** làm nguồn nghiên cứu tiếp, đúng candidate đã xác định trước replication.
Không chọn B seed2026 chỉ vì có CER/WER điểm ước lượng thấp nhất.
Nguồn: `runs/contextual_ctc_ab_20261113/B/epoch_02.pt`.
SHA256: `ade52f087a03f849e28bcef330b8c49f3024e497e7bfaa132cd43e35ee5e00d5`.
Model kind vẫn `DenseNetTransformerContextualCTCControlled-v1`, context active.

Ưu tiên đo nút thắt Transformer và tương thích teacher cũ với CTC mới trên train:
`scripts/diagnose_contextual_teacher_alignment.py`. Probe dùng32writer train và8gradient probes,
không optimizer step, không dò decoder trên validation. Đo teacher-forced/free-running gap,
old/fresh posterior target disagreement và cosine gradient KL với CE tại in-projection cross-attention cuối.
Posterior điều kiện theo reference là pseudo-alignment, không phải vị trí ký tự thật;
gradient thuận hơn hoặc entropy thấp hơn chưa chứng minh target mới tốt hơn.

Kết quả và hướng can thiệp sau diagnostic: `reports/Contextual_Teacher_Alignment_Diagnostic_And_Plan_20261114.md`.

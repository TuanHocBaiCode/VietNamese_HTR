# Kết quả notebook 44: residual context cho CTC

Ngày đối soát: 13/11/2026. Run: `runs/contextual_ctc_ab_20261113`.
Chứng cứ máy đọc: `runs/contextual_ctc_review_20261113/verified_results.json`.
Công cụ đối soát: `scripts/review_contextual_ctc_results.py`.

## Kết luận và phạm vi

Nhánh B có residual BiGRU context cho CTC đạt toàn bộ tiêu chí đã định trước, cải thiện lớn cả CER và WER so với A bypass context. Cả hai nhánh hoàn thành đúng 2.218 update, cùng nguồn A43, dữ liệu, cache, loss và ngân sách optimizer. Kết quả chính dùng epoch 2 và bộ chọn union cố định; không chọn best epoch hay dò trọng số decoder.

Đây là **một paired seed trên validation lịch sử đã dùng nhiều lần**, chưa chứng minh khả năng tổng quát trên người viết mới. Chưa tự thay inference đã khóa và không đọc lại test. B44 được lưu làm candidate nghiên cứu có phiên bản riêng.

## Kết quả chính

Trên 1.229 ảnh, 35 người viết, 83.806 ký tự và 19.318 từ tham chiếu:

| Chỉ số | A: CTC cũ, bypass context | B: context trainable | B − A |
|---|---:|---:|---:|
| CER (%) | 23,9517 | **17,0751** | **−6,8766 điểm %** |
| WER (%) | 53,7685 | **46,3713** | **−7,3972 điểm %** |
| Tổng lỗi ký tự | 20.073 | 14.310 | −5.763 |
| Tổng lỗi từ | 10.387 | 8.958 | −1.429 |
| Thay ký tự S | 9.866 | 8.544 | −1.322 |
| Mất ký tự D | 8.752 | 4.684 | −4.068 |
| Thêm ký tự I | 1.455 | 1.082 | −373 |
| D ở một phần ba cuối reference | 3.578 | 1.769 | −1.809 |
| Edit nhóm chữ số | 881 | 605 | −276 |
| Dòng khớp hoàn toàn | 13 | 18 | +5 |

CER giảm tương đối khoảng 28,71%; WER giảm tương đối khoảng 13,76%. Không diễn giải WER thành tỷ lệ từ đúng đơn giản. Edit chữ số tính bằng alignment ký tự với 1.137 reference digits, không phải số dòng chứa số bị sai.

Cả **35/35 người viết** cải thiện CER và WER. Paired bootstrap 95% cho chênh lệch B − A:

| Đơn vị resampling | ΔCER, điểm % | ΔWER, điểm % |
|---|---:|---:|
| Dòng | [−7,2223; −6,5353] | [−8,0021; −6,8231] |
| Người viết | [−7,6912; −6,1151] | [−8,5424; −6,2532] |

Các khoảng này mô tả bất định theo mẫu của hai model đã train, **không bao gồm biến thiên do seed training**, và không xóa ảnh hưởng của việc nghiên cứu lặp lại trên cùng validation.

## Cải thiện đến từ đâu?

CTC được thêm LayerNorm → BiGRU hai chiều → projection, qua scalar tanh gate, giữ nguyên cấu trúc DenseNet và Transformer. Các shared weights vẫn được fine-tune ở cả hai nhánh. Vì vậy A/B đánh giá toàn bộ cách huấn luyện có context; không thể quy mọi thay đổi cho riêng GRU với backbone cố định.

Gate A giữ đúng 0, gradient context bằng 0. Gate B kết thúc ở 0,221295, tanh gain khoảng 0,217752; GRU có gradient và trọng số context thay đổi. Mức giảm D khoảng 46,48%, D ở vùng cuối khoảng 50,56%, đồng thời S và I đều giảm. Đây là bằng chứng phù hợp với giả thuyết context giúp đường CTC khôi phục chuỗi tốt hơn, chưa phải chứng minh cơ chế duy nhất.

Chẩn đoán từ candidate đã sinh, không train hoặc tìm selector mới:

| Đường giải mã, epoch 2 | A CER / WER (%) | B CER / WER (%) |
|---|---:|---:|
| Transformer attention greedy | 45,7807 / 69,8882 | 45,9263 / 70,1781 |
| Joint beam candidate gốc | 32,3020 / 57,3248 | 29,8248 / 55,1455 |
| CTC greedy | 24,0233 / 64,4891 | **17,8460 / 50,6885** |
| Union selector cố định, primary | 23,9517 / 53,7685 | **17,0751 / 46,3713** |

Greedy ở bảng này là hai đường riêng: file `greedy_epoch_02.jsonl` chứa attention greedy; CTC greedy được lấy từ cache sinh union. Không dùng lẫn hai loại để kết luận mô hình suy giảm.

CTC greedy của B đã tốt hơn union của A ở cả CER và WER. Attention greedy không cải thiện; đây là điểm nghẽn tiếp theo cần nghiên cứu sau khi lặp seed. Không coi union hiện tại là dư thừa: so với CTC greedy B, union vẫn giảm khoảng 0,7708 điểm CER và 4,3172 điểm WER.

Oracle CER hữu hạn trong union giảm 20,1525% → 15,6325%; khoảng cách giữa selector và oracle giảm 3,7993 → 1,4426 điểm %. Oracle dùng nhãn để phân tích, không dùng để dự đoán hay đặt mục tiêu đảm bảo. Ngay cả khi chọn hoàn hảo trong pool hiện tại, phần lớn lỗi vẫn còn: chỉ 32/1.229 dòng có candidate khớp hoàn toàn, selector chọn đúng hoàn toàn 18 dòng. Chỉ chỉnh selector sẽ không xử lý phần lớn lỗi còn lại.

## Tài nguyên và kiểm chứng

Mean encode + union search sau bỏ 2 ảnh warmup ở mỗi nhánh, còn 1.227 ảnh timed:

| Thời gian suy luận | A | B |
|---|---:|---:|
| Giây / ảnh | 5,4566 | 5,7591 |
| Tỷ lệ B/A | — | 1,05545× |

B tăng khoảng 5,54%, đạt gate ≤2×. Timing là mô tả trên cùng hệ thống với các nhánh chạy tuần tự; không phải benchmark latency đã kiểm soát toàn bộ tải nền. Training B tốn hơn: phần 2.198 update còn lại và validation/IO ghi nhận khoảng 7.707 giây so A 4.404 giây; không suy ra hệ số training chỉ từ timing inference. Cả hai dưới giới hạn peak allocated 3 GiB.

Đối soát độc lập đã:

- Kiểm hash source, ảnh/dữ liệu, toàn bộ 4.433 train supports, 4.433 teacher targets và checkpoint.
- Kiểm model version, branch, context config/active flag, đủ update và log hữu hạn.
- Tính lại metrics từng dòng, bốn greedy outputs và hai union outputs; kiểm selector cố định từ candidates.
- Tính lại CER/WER bootstrap theo dòng và người viết, digit edits, latency và toàn bộ gate.
- Xác nhận run gốc không đổi sau kiểm tra; không optimizer update, không đọc test trong lượt đối soát.

Checkpoint B44: `runs/contextual_ctc_ab_20261113/B/epoch_02.pt`.
SHA256: `ade52f087a03f849e28bcef330b8c49f3024e497e7bfaa132cd43e35ee5e00d5`.
Model kind: `DenseNetTransformerContextualCTCControlled-v1`.
Không nạp checkpoint này bằng class legacy thiếu context; cần loader kiểm model version và `context_active=True`.

## Bước nghiên cứu tiếp theo

Ưu tiên lặp paired A/B với seed sampler 1337 và 2026 từ **cùng A43**, giữ toàn bộ cấu hình notebook 44. Không tiếp tục train từ B44 hoặc chọn seed tốt nhất. Chi tiết và gate chốt trước: `reports/Contextual_CTC_Replication_Plan_20261113.md`.

Sau khi xác nhận độ ổn định, ưu tiên diagnostic train-only cho sự phối hợp giữa CTC mạnh hơn và Transformer còn yếu: xem alignment/teacher targets cũ và gradient contributions trước khi thử thay loss hoặc decoder. Chưa thay đồng thời cache, teacher, loss và kiến trúc; chưa có bằng chứng các thay đổi đó sẽ cải thiện validation.

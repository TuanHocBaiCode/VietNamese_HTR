# Kết quả notebook 55 và hướng cải thiện tiếp

Ngày 22/11/2026. Phân tích trên validation lịch sử 1.229 dòng, 83.806 ký tự và 19.318 đơn vị tách bởi khoảng trắng. Tập này đã dùng nhiều lần trong nghiên cứu; không phải test độc lập mới.

## 1. Pipeline hybrid đã đạt CER dưới 10%

| Phương pháp | CER (%) | WER (%) | Lỗi ký tự | Dòng đúng hoàn toàn |
|---|---:|---:|---:|---:|
| B54 CTC greedy | 9,5769 | 28,3777 | 8.026 | 76 |
| A55 epoch 4 — hybrid đầy đủ | **9,1163** | **25,9706** | 7.640 | 106 |
| B55 epoch 4 — hybrid + alignment | 9,1044 | 26,0275 | 7.630 | 104 |

Cả hai endpoint cố định đều đạt mục tiêu hybrid CER<10%, WER không xấu hơn baseline CTC. A55 so CTC giảm 0,4606 điểm phần trăm CER và 2,4071 điểm phần trăm WER. CI95% ΔCER theo dòng [−0,5655;−0,3496], theo writer [−0,5914;−0,3353]; WER cũng có CI âm.

B55 so A55 chỉ bớt 10 lỗi ký tự (−0,0119pp), thêm 11 lỗi đơn vị khoảng trắng (+0,0569pp WER), tăng deletion 6 và digit edits 2. CI chứa 0; không qua gate alignment. Không nên chạy tiếp nhiều seed cho alignment chỉ dựa vào khác biệt rất nhỏ này.

**Nguồn nghiên cứu tiếp ưu tiên A55 control**: `runs/visual_decoder_adaptation_ab_20261122/A/epoch_04.pt`.
SHA256 `f805deb6917c18c5813059f82af5f106cf47e2834c9d7e1eb981bd120c0eb732`.
B55 có CER full-hybrid quan sát thấp hơn một chút, nhưng không phải lựa chọn đã thắng kiểm định A/B. Không tự thay model demo.

## 2. Decoder đóng góp qua rescoring, nhưng sinh câu còn yếu

Attention greedy validation A55 giảm 48,5860→45,1304→42,3633% tại epoch 1/2/4. Đây là cùng một phương pháp; không ghép 48,6% ở mốc đầu với hybrid 9,1% ở mốc cuối thành một đường cong cải thiện.

Trên train32, attention greedy epoch 4 vẫn CER28,5199%, trong khi CTC của cùng ảnh chỉ1,9856%. Probe riêng A55 trên đúng train32 cho teacher-forced character accuracy88,9440%, CE/token0,3813. Như vậy cả dự đoán từng bước và độ bền khi tự sinh tiền tố đều còn hạn chế. Đây chưa phải bằng chứng đủ để quy toàn bộ vấn đề cho exposure bias; không mặc định quay lại các thử nghiệm online/OCD từng thất bại.

Clean CE trung bình mỗi update A giảm0,6909→0,5016 trong4epoch. B giảm alignment KL cuối từ mức đối chứng1,1683 xuống1,1199 nhưng hiệu quả hybrid hầu như không đổi. Tối ưu pseudoalignment tốt hơn chưa đồng nghĩa giảm CER/WER.

## 3. Tách vai trò CTC beam và Transformer bằng cùng candidate đã lưu

Không quét trọng số fusion. Các ablation dùng nguyên checkpoint A55, cùng scores đã lưu; ML là tối đa exact CTC log-probability, không length penalty.

| Chính sách cố định | CER (%) | WER (%) |
|---|---:|---:|
| CTC greedy | 9,5769 | 28,3777 |
| CTC proposal pool, chọn bằng CTC ML | 9,3812 | 27,8911 |
| Full pool, chọn bằng CTC ML | 9,3812 | 27,8911 |
| CTC proposal pool + Transformer rescoring .5/.8 | **8,9695** | 26,1311 |
| Full pool + Transformer rescoring .5/.8 | 9,1163 | **25,9706** |

Transformer có ích trong rescoring: cùng CTC pool, CER giảm từ9,3812 xuống8,9695%, WER27,8911 xuống26,1311%. Phần lợi ích của hybrid so greedy cũng gồm lợi ích CTC beam; không quy toàn bộ cho Transformer.

Trong full-hybrid A55,1.146/1.229 đầu ra được chọn có nguồn CTC.83 dòng chọn ngoài CTC pool. Candidate attention/joint bổ sung chỉ cải thiện oracle thêm56 lỗi ký tự (8,1020→8,0352%), nhưng cách xếp hạng hiện tại không khai thác ổn định.

Khi chỉ giữ CTC pool,83 đầu ra thay đổi: tổng lỗi ký tự giảm123, nhưng lỗi đơn vị khoảng trắng tăng31 và exact106→103. ΔCER lite−full CI95% line[−0,2343;−0,0705], writer[−0,2906;−0,0327]; ΔWER line[+0,0260;+0,2926], writer[0;+0,3200]. **Đây là đánh đổi thật, không phải thắng mọi tiêu chí.** Chưa promote chính sách lite hoặc gọi đây là kết quả full-run của model mới.

Full-hybrid so CTC greedy sửa tốt hơn trên549 dòng nhưng xấu hơn trên209 dòng; sửa726 lỗi và gây thêm340 lỗi, lợi ích ròng386. Reranker vẫn có thể phá câu CTC đã đọc đúng hơn.

Oracle full pool8,0352%, khoảng cách xếp hạng1,0811pp/906lỗi trên604 dòng. CTC pool oracle8,1020%; chính sách lite còn727 lỗi khoảng cách đến oracle. Đây là headroom có sử dụng reference trong phân tích, **không phải mức có thể bảo đảm khi suy luận**. Muốn CER thấp hơn khoảng8% một cách rõ rệt sẽ cần candidate tốt hơn, không chỉ đổi selector trên pool hiện tại.

## 4. Các lỗi còn lại của A55

- S/D/I=5.146/1.623/871. Trong substitutions:3.788 khác chữ gốc/ký hiệu,1.061 chỉ khác dấu,295 chỉ khác hoa/thường,2 khác cả hai. Chỉ hậu xử lý dấu không đủ.
- Exact106/1.229=8,62%; CER dưới10% không có nghĩa phần lớn câu đã đúng trọn vẹn.
- 133 dòng có CER>20% gây35,73% tổng lỗi. Writer id_0141 cóCER23,54%/1.397lỗi, id_0114 có25,38%/825lỗi; cùng gây29,08% tổng lỗi. Không đưa ảnh/nhãn validation của họ vào train hoặc loại khỏi báo cáo.
- Dòng≤30ký tự CER15,59% nhưng chỉ212 lỗi; nhóm61–90ký tự chiếm6.244lỗi. Không đổi toàn bộ sampler chỉ để tối ưu nhóm ngắn nhỏ.
- Full-hybrid mất trung bình5,63giây/ảnh trong lượt validation đã lưu, khá nặng cho demo nhiều dòng.

## 5. Hướng ưu tiên: proposal CTC gọn, học xếp hạng tốt hơn

### Bước 1 — Xác minh pipeline gọn với đúng checkpoint A55

Giữ toàn bộ weights, chuẩn ảnh/vocab và selector.5/.8. Chỉ dùng CTC beam16/nbest8/topk32 cùng greedy để đề xuất; Transformer chấm điểm theo teacher forcing. Bỏ generation attention/joint beam ở nhánh lite. CTC vẫn bất biến, DenseNet–Transformer vẫn là kiến trúc nhận dạng và rescoring được công bố đúng vai trò.

Probe train8, luân phiên thứ tự full/lite, bỏ2ảnh đầu khi tính thời gian: full4,2345s, lite0,5838s, khoảng7,25×. Cả8 đầu ra lite khớp chính sách restricted-pool trong full search. **Đây là pilot train nhỏ, không phải latency triển khai hoặc accuracy validation mới.** Cần replay thật đủ1.229 ảnh để kiểm numerical parity, thời gian và cache; so với full baseline đã khóa, không dò thêm fusion weight.

Lite hiện vi phạm WER-no-worse so A55full. Vì vậy bước này là xác lập baseline hiệu quả tính toán và kiểm chứng đánh đổi, chưa thay bản chính.

### Bước 2 — Fresh N-best ranking trên train

Sinh cache candidate mới bằng A55/lite trêntrain, không dùng riskA39 hoặc cache sinh từ model cũ. Reference chỉ dùng sau generation để tính nhãn huấn luyện. Khóa CNN/CTC để giữ baseline9,5769% và khả năng quay về CTC.

Đối chứng A: tiếp tục cleanCE. B: cùngCE + loss xếp hạng candidate. Ưu tiên cặp Pareto: candidate tốt phải không xấu hơn cả số lỗi ký tự lẫn số lỗi đơn vị khoảng trắng, và tốt hơn ít nhất một tiêu chí; không ép thứ tự các cặp đánh đổi. Cách này xử lý trực tiếp vấn đề “CER tốt hơn nhưng WER xấu hơn” thấy ở ablation. Loss/weight/margin cần technical preflight trêntrain rồi khóa trước fullrun; không có bảo đảm WER validation sẽ không tăng.

Budget dự kiến2epoch/2.218update mỗi nhánh, cùng source/order/RNG/cache và endpoint cố định. So A/B trên cùng CTC proposal pool, đồng thời so với A55full9,1163/25,9706. Mục tiêu nghiên cứu: CER tiếp tục giảm, WER≤25,9706%, digits/deletion không xấu và latency được đo thực tế. Không chọn seed/epoch đẹp hoặc thay guard hồi tố.

Nếu candidate training không đủ cặp hữu ích hoặc ranking không cải thiện rõ, không nối thêm nhiều lượt tương tự. Khi đó ưu tiên học thị giác/augmentation theo độ khó trêntrain hoặc dữ liệu train đã audit; các writer khó ở validation chỉ dùng mô tả lỗi. Không giả định có dữ liệu người viết mới vì hiện chưa có.

## 6. Bằng chứng và trạng thái

Audit `runs/decoder_adaptation_review_20261122/verified_analysis.json`: code/data/images/checkpoint/fresh alignment cache, frozenCTC, actualtrace4.433ảnh×4epoch, metrics và bootstrapCI; run55 không đổi, notebook không có output lỗi.

Tradeoff: `runs/decoder_pool_tradeoff_20261122/diagnostic.json`.
Train-only TF/timing: `runs/decoder_reranking_probe_20261122/diagnostic.json`.
Spec tiếp theo: `runs/ctc_proposal_reranking_plan_20261122/next_experiment_spec.json`.

Chưa tạo notebook56, chưa chạy fullvalidation lite hoặc huấn luyện ranking mới. Không đọc test hoặc tự promote model. Kết quả dưới10% hiện được xác lập trên validation lịch sử của full-hybrid55.

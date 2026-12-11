# Phân tích sâu sau notebook51 và hướng cải tiến tiếp theo

Ngày 20/11/2026. Đã đọc notebook51: đủ 8 code cell có execution count, không có error output đã lưu. Cả bốn nhánh đủ 2 epoch/2.218 update và 1.229 dòng validation. Đây vẫn là validation lịch sử dùng nhiều lần, không phải test độc lập mới.

## 1. Kết quả thực tế: có tiến bộ nhỏ, chưa có bước cải thiện rõ

| Nhánh51 | Support train | Hệ số CTC | CER% | WER% | Lỗi ký tự | Lỗi đơn vị whitespace |
|---|---|---:|---:|---:|---:|---:|
| A | A39 cũ | 0,1 | 14,0813 | 38,5910 | 11.801 | 7.455 |
| B | A47 mới, đã khóa | 0,1 | 14,1267 | 38,1147 | 11.839 | 7.363 |
| C | A39 cũ | 0,3 | 14,0885 | 38,4822 | 11.807 | 7.434 |
| D | A47 mới, đã khóa | 0,3 | 14,1410 | 38,2286 | 11.851 | 7.385 |

Primary đã đăng ký là D−A. WER giảm 0,3624 điểm phần trăm, dưới mức yêu cầu 0,5; CER tăng 0,0597 điểm phần trăm, tức thêm 50 lỗi ký tự. D_end tăng 33 và edit chữ số tăng 7. Vì vậy **không đạt gate**. Khoảng tin cậy WER âm không bù được các điều kiện còn lại đã thất bại.

B có WER quan sát thấp nhất trong bốn nhánh, nhưng CER tăng 38 lỗi và WER chỉ giảm 0,4762 điểm phần trăm. Không thay primary thành B−A sau khi nhìn kết quả. Không tự promote B/D.

Hiệu ứng trung bình của tăng CTC0,1→0,3 là **CER +0,0107pp / WER +0,0026pp**. Hiệu ứng tương tác WER là +0,2226pp, CI95 theo dòng [−0,0881; +0,5330], theo writer [−0,1117; +0,5588]. Không có bằng chứng về tương tác có lợi. Tiếp tục chỉnh cùng hai yếu tố này có mức ưu tiên thấp.

Audit đã tính lại metrics từ prediction, kiểm fixed selector0,5/0,8, cả tám contrast và bootstrap, hash nguồn/code/dữ liệu/cả hai cache/alignment, checkpoint, log update và trạng thái hoàn tất. Artifact run51 không đổi.

Nguồn cố định cho nghiên cứu tiếp theo: `runs/contextual_support_ctc_factorial_20261119/A/epoch_02.pt`, SHA256 `7b787ee9bcc422d50a23f19cb4aea689e84f9efa20c5cbc8998efef393a85a34`. Đây là đối chứng được giữ theo thiết kế, không phải chọn model triển khai tốt nhất theo mọi chỉ số.

## 2. Nút thắt lớn nằm trước bước xếp hạng câu

Với A51:

- Union thực tế: CER14,0813%, WER38,5910%, đúng nguyên câu33/1.229, khoảng2,69%.
- CTC greedy: CER14,6839%, WER41,7176%.
- Attention greedy: CER42,4862%, WER65,8298%; attention vẫn còn yếu khi tự sinh cả câu.
- Chọn ứng viên có CER thấp nhất bằng nhãn đúng cho từng dòng cho oracle CER12,9060%.
- Khoảng cách selector chỉ **1,1753pp**, tương ứng985/11.801 lỗi. Dù chọn hoàn hảo trong pool hiện có, vẫn còn10.816 lỗi ký tự và chỉ51/1.229 dòng có một ứng viên hoàn toàn đúng.

Oracle này chỉ là giới hạn của **pool cố định hiện tại**, không phải giới hạn của cả mô hình hoặc của mọi beam search. Nó dùng nhãn để chẩn đoán nên không phải decoder triển khai. Các nguồn ứng viên CTC xuất hiện trong hơn90% câu được union chọn. Điều này ưu tiên cải thiện đặc trưng/proposal CTC và khả năng đọc ảnh, thay vì dành toàn bộ ngân sách cho reranking.

Substitution chiếm7.350/11.801 lỗi, khoảng62,3%; deletion3.311 và insertion1.140. Chỉ93/3.311 deletion là phần đuôi sau match/substitution cuối cùng;3.218 deletion nằm bên trong câu. Chỉnh EOS đơn thuần khó giải quyết phần lớn lỗi hiện tại.

| Nhóm ký tự reference A51 | S | D | I | S/reference |
|---|---:|---:|---:|---:|
| Chữ có combining mark sau tách NFD | 2.705 | 679 | 211 | 16,49% |
| Chữ còn lại | 3.862 | 1.856 | 648 | 8,54% |
| Dấu câu | 345 | 318 | 117 | 11,78% |
| Chữ số | 208 | 112 | 25 | 18,29% |

Phân nhóm và alignment có tie-break; đây là mô tả lỗi, chưa chứng minh dấu mảnh hoặc thiếu dữ liệu là nguyên nhân. Các dòng ngắn≤30 ký tự cũng có CER21,84%, cao hơn nhóm31–60 CER12,48%. Không thể quy mọi lỗi cho câu dài.

## 3. Một vấn đề cụ thể trong chuỗi fine-tuning: lặp lại đúng tập ảnh bị bỏ qua

`epoch_order` cân bằng bốn nhóm độ dài bằng alpha0,45, giữ4.433 draw/epoch. Nó chỉ lấy một phần nhóm61–90 mỗi epoch, đồng thời lặp các nhóm nhỏ. Đây là lựa chọn sampling hợp lệ; tuy nhiên mỗi giai đoạn tiếp tục lại reset seed42 và epoch0/1.

Đã lần theo **bảy giai đoạn liên tiếp thực sự nằm trên đường nguồn checkpoint A51**, từ A43/B44/A46/A47/A48/A50 đến A51; đối chiếu protocol, runner và hash của từng giai đoạn. Các lượt replication khác không mặc nhiên nằm trên đường nguồn này.

Trong mỗi giai đoạn hai epoch:

- 8.866 draw nhưng chỉ **4.150 ảnh khác nhau**.
- **283/4.433 ảnh, khoảng6,38%, bị bỏ qua**; tất cả nằm trong nhóm61–90 ký tự.
- Cùng283 ảnh này tiếp tục bị bỏ qua ở cả bảy giai đoạn, tương đương14 epoch trên đường nguồn đã kiểm tra.
- Có191 ảnh được lấy6lần/giai đoạn, trong khi283 ảnh được lấy0lần.

Điều này **không có nghĩa283 ảnh chưa từng được học trong toàn bộ lịch sử**. Nó cũng không làm mất tính hợp lệ của các A/B đã dùng cùng sampler. Nhưng việc reset lặp lại tạo hạn chế độ phủ đáng xử lý trước khi thêm module/loss tiếp.

Đã viết sampler mới `scripts/coverage_balanced_sampler.py`: giữ chính xác số draw/epoch và quota của bốn nhóm [694,841,2285,613], nhưng tiêu thụ hết một permutation trong từng nhóm trước khi lặp. Hai epoch cùng kỳ phủ đủ **4.433/4.433 ảnh**, thay vì4.150. Không dùng validation, không chọn seed có điểm tốt hơn, không thay đổi torch/global numpy RNG.

Đã chạy CTC trên **toàn bộ4.433 ảnh train**, không chỉ sample nhỏ. CER10,0911%/WER30,7540%; so đúng phương pháp CTC greedy với validation là CER14,6839%/WER41,7176%. Vẫn có khoảng cách train/validation, nên không thể chỉ tăng khả năng khớp train rồi mặc định sẽ tổng quát tốt hơn.

| Nhóm train cùng độ dài61–90 | Số ảnh | CER CTC% | WER CTC% |
|---|---:|---:|---:|
| Bị bỏ qua trong chu kỳ lặp đã kiểm tra | 283 | 12,4570 | 37,0103 |
| Có được lấy trong chu kỳ đó | 2.964 | 10,1772 | 30,9576 |

Đây là tín hiệu bổ sung để ưu tiên thử độ phủ, **không chứng minh nhân quả**: còn bị nhiễu bởi writer, độ khó và lịch sử học. Không suy ra sửa sampler sẽ đưa CER xuống dưới10%. Chi tiết và toàn bộ prediction: `runs/repeated_sampler_coverage_audit_20261120/diagnostic.json`, `train_ctc_predictions.jsonl`.

## 4. Đã kiểm tra thêm hai hướng kiến trúc/ảnh, chưa đủ lý do ưu tiên full training

### 4.1. Tăng độ phân giải từ nét InkML gốc

Đã đọc header toàn bộ4.433 ảnh train và1.229 ảnh validation: tất cả native height64. Có811 ảnh train và235 ảnh validation rộng hơn1.024; chỉ32 ảnh train và1 ảnh validation sau fit có height<48. Không có validation height<32. Trên A51, nhóm width≤1.024 CER15,1091%, nhóm rộng hơn CER10,5514%. Do đó dữ liệu hiện tại **không ủng hộ kết luận ảnh bị nén ngang là nút thắt chính**; đây vẫn là quan sát có nhiễu.

Thử32 ảnh train/32 writer, cùng checkpoint A51, không optimizer step. Dựng lại legacy PNG từ raw InkML khớp pixel toàn bộ32 ảnh, kiểm nhãn NFC/group index. So sánh:

| Ảnh đưa vào | CTC greedy CER train32 | Mean CTC loss |
|---|---:|---:|
| PNG hiện tại64×1.024 | 8,9350% | 0,3826 |
| PNG phóng to128×2.048 | 78,1137% | 6,4061 |
| Dựng lại nét gốc128×2.048 | 72,6534% | 5,2224 |
| Dựng lại anti-alias về64×1.024 | 10,5596% | 0,4275 |

Hai nhánh128 pool đặc trưng8×512 về4×256 trước cả CTC/Transformer, nên downstream grids được giữ nguyên; vẫn thay đổi receptive field theo kích thước chữ và phân phối đặc trưng. Gradient hữu hạn, base backward peak<0,76GB, nhưng kết quả zero-shot xấu rõ. Không đổi trực tiếp preprocessing của demo. Điều này bác bỏ phương án thay nóng ở checkpoint hiện tại, không bác bỏ mọi cách huấn luyện ở độ phân giải cao.

Proof: `runs/vector_resolution_diagnostic_20261120/diagnostic.json`; có ảnh đối chiếu bốn cách render. Đây không phải kết quả validation hoặc benchmark full risk training.

### 4.2. Gom đặc trưng chiều dọc có học cho CTC

CTC hiện lấy mean đều bốn hàng. Prototype `scripts/contextual_ctc_vertical_pool.py` học softmax theo chiều dọc từng cột, thêm260 tham số, khởi tạo đúng mean. Giữ nguyên Transformer memory4×64; khác các HeightGate/HeightFusion cũ chủ yếu thay đường memory Transformer.

Đã xác nhận CTC logits ban đầu khớp chính xác nguồn trên64 ảnh train. Fit riêng260 tham số20update, mạng cũ/BN cố định; monitor32 ảnh từ32 writer train khác: CER giữ9,6805%, WER32,5103→31,6872%, nhưng D73→77. Không đạt điều kiện không tăng bỏ sót.

Thử tiếp full loss A/B8update trêntrain32, monitor cùngtrain32 writer tách biệt: A214 lỗi ký tự/163 lỗi whitespace; B213/162. **Chênh một lỗi quá nhỏ để gọi là cải thiện đáng tin.** Cả hai còn xấu hơn nguồn206/158 trên monitor này. Control một update khớp model nguồn với sai khác FP32 tối đa4,9919e−7, torch RNG khớp; hai arm RNG khớp, full base+risk backward hữu hạn, peak khoảng0,462GB.

Đây là prototype khả thi về kỹ thuật nhưng **chưa đủ bằng chứng để ưu tiên một lượt training dài**. Không đưa260 tham số thử này vào thí nghiệm sampler tiếp theo.

## 5. Đối chiếu nghiên cứu và thứ tự ưu tiên

1. [Retsinas et al., Best Practices for a Handwritten Text Recognition System, DAS2022; arXiv2024](https://arxiv.org/html/2404.11339v1): nghiên cứu nhấn mạnh tiền xử lý giữ tỷ lệ, cách gom đặc trưng theo chiều dọc và nhánh CTC phụ. Paper dùng max pooling so với concatenation, không chứng minh pooling prototype của dự án tốt hơn mean. Kích thước ảnh hoặc CER trên IAM/RIMES không thể áp trực tiếp cho VNOnDB này.
2. [Li et al., HTR-VT](https://arxiv.org/html/2409.08573v1): báo cáo CNN extractor, span feature masking và SAM trong thiết kế ViT của tác giả. Đây là cơ sở xem xét regularization/optimization sau khi xử lý độ phủ; không phải bằng chứng thay riêng optimizer sẽ giảm CER ở DenseNet–Transformer hiện tại. SAM cần hai lượt tính gradient và quản lý BN/RNG đúng, nên có thêm chi phí và yêu cầu kiểm chứng.
3. [Kang et al., Pay Attention to What You Read](https://arxiv.org/abs/2005.13044): mô hình hóa cả đặc trưng thị giác và văn bản bằng attention. Ablation của chính paper cho thấy visual self-attention chỉ có lợi nhỏ trong cấu hình đó. Không nên mặc định thêm visual Transformer encoder sẽ giải quyết chênh attention greedy/CTC trong dự án.

**Ưu tiên tiếp theo: A/B chỉ đổi sampler để bảo đảm phủ đủ train.** Đây là can thiệp có cơ chế và hạn chế hiện tại đo được, không thêm tham số hoặc tăng số lượt ảnh. Giữ ảnh64×1.024, DenseNet–Transformer/context CTC, source A51, loss, optimizer, support A39, decoder và ngân sách y hệt nhau. Nguồn mới không lấy từ prototype hoặc nhánh được chọn theo điểm đẹp.

Primary đăng ký trước cho can thiệp mới: B−A CER giảm ít nhất0,5pp, CI95 theo dòng và writer có cận trên<0; WER, D, D_end và edit chữ số không tăng; inference≤2× và training peak<3GiB. Lần này ưu tiên CER do mục tiêu sửa thiếu độ phủ/perception, không thay gate WER của51 hồi tố. Nếu pilot đạt mới replication nhiều seed. Nếu không đạt, chuyển sang diagnostic generalization/SAM hoặc khả năng bám ảnh của decoder thay vì tự động nối thêm epoch.

Spec: `runs/coverage_followup_spec_20261120/next_experiment_spec.json`. Chưa có trainer/notebook52 hoặc full validation của sampler mới. Khi triển khai cần QA resume qua ranh epoch, đối chứng model/optimizer/RNG, progress/ETA và preview ảnh/nhãn/prediction/CSV. Không yêu cầu người dùng chạy lại51.

## 6. Kiểm chứng và giới hạn

- 17 unittest qua:5sampler,4vertical pool,8factorial/runner cũ. Không cài thêm thư viện.
- Audit51 và suy luận CTC train không cập nhật trọng số. Các probe chỉ cập nhật trong bộ nhớ/thư mục mới; checkpoint nguồn và run51 được giữ nguyên.
- Đã thử20update riêng pooling và17 full-model smoke update tổng cộng (reference1+A8+B8); không được viết thành “không training bất kỳ bước nào”. Không checkpoint thử nào được promote.
- Không chạy test, không chọn lại checkpoint triển khai, không tuyên bố có CER validation mới tốt hơn từ các diagnostic.
- Coverage mới giải quyết độ phủ theo thiết kế; lợi ích độ chính xác **còn phải đo bằng A/B**. Hiện chưa có cơ sở cam kết CER<10% hoặc WER<20%.

Các artifact chính: `runs/contextual_factorial_deep_review_20261120/verified_results.json`, `runs/vector_resolution_diagnostic_20261120/`, `runs/contextual_vertical_pool_diagnostic_20261120/`, `runs/contextual_vertical_pool_ab_probe_20261120/`, `runs/repeated_sampler_coverage_audit_20261120/`.

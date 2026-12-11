# VietScript — Nhận dạng chữ viết tay tiếng Việt (DenseNet–Transformer Decoder)

Dự án khóa luận tốt nghiệp xây dựng hệ thống nhận dạng ảnh **một dòng chữ viết tay tiếng Việt** sang chuỗi Unicode (chuẩn hóa NFC) bằng kiến trúc lai **DenseNet – Transformer Decoder**, kết hợp nhánh **Contextual CTC** và thuật toán giải mã hai bước dựa trên **Bigram LM + Từ điển tập train** (**A55 + cấu hình giải mã 61/G1**), kèm ứng dụng web demo **VietScript** trên Streamlit.

---

## 1. Kiến trúc mô hình & Luồng suy luận (A55 + 61/G1)

```text
Ảnh dòng grayscale [B, 1, 64, 1024] (BICUBIC, căn trái, nền trắng, chuẩn hóa [0, 1])
                         │
                DenseNet Backbone V2
            (3 DenseBlocks × 4 layers, AvgPool (2,1))
                         │
                F: [B, 256, 4, 256]
              ╱                      ╲
    mean theo chiều cao      ResidualVisualRefinement
            │               (GroupNorm + DWConv 1×7 / dilation 2)
    X: [B, 256, 256]                  │
            │                AdaptiveAvgPool2d → 4×64
   LayerNorm + BiGRU         + 2D Sinusoidal PE → 256 tokens
  + Linear + tanh(gate)               │
            │                 Transformer Decoder
     CTC Head (279 lớp)    (4 layers, 8 heads, d=256, FFN=1024)
            │                         │
    CTC Prefix Beam (P0)      Teacher-forced Attention Score
              ╲                      ╱
               Candidate Union & Rescoring (61 / G1)
         (P0 → Lexicon vòng 1 [≤24] → Lexicon vòng 2 [≤12] + Train Bigram LM)
                         │
                Chuỗi văn bản tiếng Việt (NFC)
```

* **Vocabulary:** 278 token cho Transformer Decoder (274 ký tự Unicode + `<PAD>`, `<SOS>`, `<EOS>`, `<UNK>`) và 279 lớp cho nhánh CTC (thêm `blank = 278`).
* **Điểm xếp hạng ứng viên cuối cùng (recipe 61 / G1):**
  $$\text{score}(y) = \frac{0.5 \cdot \log P_{\text{attn}}(y|x) + 0.5 \cdot \log P_{\text{CTC}}(y|x)}{\left(\frac{5 + \max(1, |y|)}{6}\right)^{0.8}} - 5 \cdot \mathbb{I}(\neg\text{EOS}) + 0.5 \cdot \text{LM}_{\text{bigram}}(y)$$
* Toàn bộ tài nguyên mô hình (checkpoint, runtime, vocabulary, lexicon, bigram LM) được khóa toàn vẹn bằng SHA-256 trong `demo/model_manifest.json`.

---

## 2. Kết quả thực nghiệm chính

Dữ liệu thực nghiệm chính là ảnh dòng raster hóa từ **HANDS-VNOnDB** (`InkData_line`): **4.433** dòng train (106 `Writer_ID`), **1.229** dòng validation (35 `Writer_ID`, 83.806 ký tự, 19.318 đơn vị tách bởi khoảng trắng) và **1.634** dòng test lịch sử (60 `Writer_ID`), không giao `Writer_ID` giữa các tập.

| Mốc cấu hình | CER (%) | WER (%) | Lỗi ký tự | Lỗi đơn vị | Exact Match |
|---|---:|---:|---:|---:|---:|
| B54 — Tái học thị giác (CTC greedy) | 9,58 | 28,38 | 8.026 | 5.482 | — |
| A55 epoch 4 — Full hybrid union | 9,12 | 25,97 | 7.640 | 5.017 | 106 / 1.229 |
| A55 + Train Bigram LM (bước 59) | 8,62 | 24,62 | 7.222 | 4.756 | 152 / 1.229 |
| A55 + Mở rộng Lexicon 1 bước (bước 60) | 8,15 | 22,62 | 6.826 | 4.369 | 182 / 1.229 |
| **A55 + Giải mã 2 bước 61 / G1 (bản chốt demo)** | **7,77** | **20,97** | **6.514** | **4.051** | **200 / 1.229** |

> **Lưu ý khoa học:**
> * Các chỉ số trên đo trên tập **validation lịch sử** (1.229 dòng đã được sử dụng qua nhiều vòng nghiên cứu), không phải độ tin cậy cho từng ảnh tải lên hoặc tập test độc lập mới.
> * `WER` được tính trên **đơn vị phân tách bởi khoảng trắng** (chủ yếu tương ứng âm tiết tiếng Việt), giữ nguyên chữ hoa/thường, dấu và dấu câu sau chuẩn hóa NFC.

---

## 3. Tính năng ứng dụng Demo (`streamlit_app.py`)

* Tải ảnh **PNG / JPG / WEBP / BMP** (tối đa 10 MB, 16 triệu pixel) hoặc dùng thử 3 ảnh mẫu có sẵn (thuộc tập train VNOnDB, chỉ dùng minh họa thao tác).
* Xoay ảnh (`0°/90°/180°/270°`), đảo màu (chữ sáng trên nền tối) và cắt thủ công một dòng chữ theo tỷ lệ ngang/dọc.
* **5 chế độ xử lý ảnh chụp tùy chọn** (`demo/photo_preprocessing.py`): giữ nguyên ảnh sạch, tăng tương phản, cân bằng nền giấy, cân bằng nền cho mực xanh (kênh đỏ), và cân bằng nền kết hợp nhị phân hóa Otsu — hỗ trợ **đối chiếu nhận dạng trước / sau xử lý** trên cùng vùng cắt.
* Hiển thị canvas đầu vào mô hình (`1024 × 64 px`), đầu ra CTC ban đầu để đối chiếu, và xuất kết quả dạng **TXT (UTF-8)**, **JSON**, **PNG** (ảnh đã xử lý).
* Xử lý ảnh hoàn toàn trong bộ nhớ; cache mô hình một lần bằng `st.cache_resource` kèm khóa luồng (`threading.Lock`).

---

## 4. Cài đặt & Chạy Demo

Yêu cầu: **Python 3.10+**, **Git LFS** (để tải checkpoint `epoch_04.pt` ~69,4 MB) và **PyTorch** (hỗ trợ CUDA hoặc CPU).

```powershell
# 1. Cài đặt Git LFS (chỉ cần chạy một lần trên máy mới) và clone dự án
git lfs install
git clone https://github.com/TuanHocBaiCode/VietNamese_HRT.git
cd VietNamese_HRT

# 2. Cài PyTorch phù hợp phần cứng (CUDA/CPU) từ https://pytorch.org/get-started/locally/
# 3. Cài các thư viện cho demo
python -m pip install -r requirements-demo.txt

# 4. Khởi chạy ứng dụng VietScript
python -m streamlit run streamlit_app.py
```

Sau đó mở trình duyệt tại **http://localhost:8501**. Ứng dụng tự động chọn GPU (`cuda`) nếu có, ngược lại chạy trên CPU.

---

## 5. Kiểm thử

```powershell
# Chạy unit tests cho kiến trúc contextual CTC & bộ tìm kiếm lexicon
python -X utf8 -m unittest discover -s tests -v

# Kiểm thử end-to-end ứng dụng Streamlit và đối chiếu recipe 61/G1
python -X utf8 -m scripts.check_streamlit_demo
```

---

## 6. Cấu trúc thư mục

```text
VietNamese_HRT/
├── streamlit_app.py                 # Giao diện web demo VietScript (Streamlit)
├── demo/                            # Wrapper suy luận, xử lý ảnh đầu vào, ảnh chụp & manifest SHA-256
│   └── assets/                      # vocab.json, text_lm.json, train_lexicon.json và 3 ảnh mẫu
├── models/                          # DenseNet V2, ResidualVisualRefinement, Transformer Decoder, CTC beam
├── scripts/                         # Runtime suy luận 61/G1, script kiểm thử demo & chuẩn bị dữ liệu InkML
├── src/                             # Đọc/raster hóa InkML, Dataset/Vocab và tính metrics độc lập (CER/WER)
├── tests/                           # Unit tests cho các thành phần cốt lõi
├── notebooks/                       # 8 notebook mốc chính (06, 25, 44, 54, 55, 59, 60, 61)
├── reports/                         # 8 báo cáo kiểm toán/kết quả cốt lõi và 5 sơ đồ, biểu đồ (figures/)
├── output/                          # Bản khóa luận (.docx), slide thuyết trình (.pptx) và lời thoại
├── source_split_lists/              # Danh sách phân chia tập train/validation/test gốc
└── runs/
    └── visual_decoder_adaptation_ab_20261122/A/epoch_04.pt   # Checkpoint chốt A55 (Git LFS)
```

---

## 7. Dữ liệu VNOnDB

Bộ dữ liệu gốc **HANDS-VNOnDB** không được phân phối lại trong repository này. Nếu muốn tự chuẩn bị dữ liệu từ file `.inkml` gốc, đặt dữ liệu vào `data/raw/` (`InkData_line/`, `train_set.txt`, `validation_set.txt`, `test_set.txt`) và chạy:

```powershell
python -m pip install -r requirements.txt
python -X utf8 -m scripts.prepare_line --raw data/raw --out data/processed/line
```

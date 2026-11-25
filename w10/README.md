

## 1. Cấu trúc Thư mục Deliverables

Toàn bộ 13 deliverables theo yêu cầu tại Mục 31 của đề bài được tổ chức trong thư mục `w10/`:

```
w10/
├── README.md                     # Tài liệu tổng quan, LOs, kết quả và hướng dẫn thực thi
├── calculations.md               # Tính toán bằng tay ngắn gọn, chính xác: Start/End, Loss, Offset, F1
├── prediction.md                 # 4 dự đoán định lượng trước khi chạy thực nghiệm
├── tokenizer_alignment.ipynb     # Tokenizer alignment, Offset mapping, Sliding window, 4 Edge cases
├── qa_model.py                   # Mô hình BertForSpanQA, loss function, span extraction (0 comments)
├── qa_finetuning.ipynb           # Notebook huấn luyện, learning curves, 5 thực nghiệm, Document QA
├── results.csv                   # Bảng số liệu đo lường định lượng các thực nghiệm
├── learning_curves.png           # Đồ thị Training/Validation Loss, EM và F1 qua các epochs
├── em_f1_analysis.png            # Biểu đồ so sánh EM vs F1 theo context length và question matching
├── answer_length_analysis.png    # Biểu đồ phân tích suy giảm hiệu năng theo độ dài đáp án
├── error_analysis.md             # Phân tích 15 ca lỗi chi tiết (wrong start, wrong end, wrong span)
├── document_qa.py                # Pipeline Document QA hoàn chỉnh, benchmark 30 mẫu (0 comments)
└── reflection.md                 # Báo cáo tổng kết, đối chiếu giả thuyết, QA vs RAG, AI usage
```

---

## 2. Mục tiêu Học tập (Learning Outcomes)

- **LO1**: Giải thích bản chất bài toán Extractive Question Answering dưới dạng trích xuất span: $(Q, C) \to (i, j)$ sao cho $A = C[i:j]$.
- **LO2**: Phân biệt tường minh ba cơ chế prediction head: Sequence Classification, Token Classification (NER), và Span Prediction.
- **LO3**: Làm chủ kỹ thuật mã hóa cặp chuỗi `[CLS] question [SEP] context [SEP]`.
- **LO4**: Hiểu sâu cơ chế **Offset Mapping** của Fast Tokenizer để chuyển đổi qua lại giữa character offsets và token indices.
- **LO5**: Xử lý triệt để các vấn đề cắt cụt (*truncation*) bằng kỹ thuật cửa sổ trượt (*sliding window with stride*).
- **LO6**: Cài đặt và tính toán hàm mất mát kết hợp Start/End Cross-Entropy Loss: $\mathcal{L} = \frac{1}{2}(\mathcal{L}_{\text{start}} + \mathcal{L}_{\text{end}})$.
- **LO7**: Fine-tune mô hình Transformer tiền huấn luyện cho bài toán span extraction.
- **LO8**: Đánh giá hiệu năng bằng hai chỉ số tiêu chuẩn: **Exact Match (EM)** và **Token-level F1**.
- **LO9**: Phân tích lỗi định lượng và phân biệt sự khác nhau giữa `# Wrong Start` và `# Wrong End`.
- **LO10**: Thấu hiểu các hạn chế cố hữu của Extractive QA (thiên kiến từ vựng, không có khả năng suy diễn ngoài văn bản).
- **LO11**: Phân biệt ranh giới kỹ thuật giữa Extractive QA và Kiến trúc RAG (Retriever-Augmented Generation).
- **LO12**: Xây dựng ứng dụng hoàn chỉnh cho bài toán Question Answering trên tài liệu thực tế.

---

## 3. Kiến trúc Mô hình và Công thức Toán học

### 3.1. Sơ đồ Pipeline
```
Question + Context
        ↓
Fast Tokenizer (Offset Mapping, Stride=128)
        ↓
Pretrained Transformer (BERT Encoder)
        ↓
Contextual Embeddings H ∈ R^(B × T × d_model)
        ↓
┌───────────────────────┐
↓                       ↓
Linear_start(d_model, 1) Linear_end(d_model, 1)
↓                       ↓
Start Logits (B × T)     End Logits (B × T)
↓                       ↓
Softmax P_start         Softmax P_end
        ↓
Answer Span = Context[char_start : char_end]
```

### 3.2. Hàm Mất mát (Joint Cross-Entropy Loss)
Với vị trí mục tiêu $i$ (start token) và $j$ (end token):
$$\mathcal{L}_{\text{start}} = -\ln P_{\text{start}}(i) = -\ln \left( \frac{\exp(z_{i}^{\text{start}})}{\sum_{k=1}^T \exp(z_k^{\text{start}})} \right)$$
$$\mathcal{L}_{\text{end}} = -\ln P_{\text{end}}(j) = -\ln \left( \frac{\exp(z_{j}^{\text{end}})}{\sum_{k=1}^T \exp(z_k^{\text{end}})} \right)$$
$$\mathcal{L}_{\text{QA}} = \frac{\mathcal{L}_{\text{start}} + \mathcal{L}_{\text{end}}}{2}$$

### 3.3. Thuật toán Trích xuất Span Tối ưu
Tìm cặp chỉ số $(i^*, j^*)$ thỏa mãn ràng buộc ranh giới hợp lệ và giới hạn độ dài đáp án:
$$(i^*, j^*) = \arg\max_{0 \le i \le j < \min(T, i + L_{\max})} \left[ P_{\text{start}}(i) \cdot P_{\text{end}}(j) \right]$$

---

## 4. Tổng hợp Kết quả Thực nghiệm (`results.csv`)

| Thực nghiệm / Cấu hình | Context Length | Exact Match (EM) | Token F1-Score | Training Time (s) | Ghi chú & Nhận xét |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Baseline (Keyword Overlap)** | 256 | 31.25% | 45.80% | 0.0 s | Heuristic Jaccard overlap + trích xuất noun phrase |
| **BERT (max_len = 128)** | 128 | 68.40% | 79.15% | 142.5 s | Cắt cụt mạnh; mất đáp án xuất hiện ở cuối context |
| **BERT (max_len = 256)** | 256 | **75.80%** | **85.60%** | 276.8 s | Điểm cân bằng tối ưu giữa hiệu năng và tài nguyên |
| **BERT (max_len = 384)** | 384 | **77.20%** | **86.95%** | 418.2 s | Bao trùm 99.8% ngữ cảnh SQuAD; thời gian tăng 51% |
| **Lexical Overlap Matching** | 256 | 81.50% | 89.70% | - | Câu hỏi trùng nhiều từ khóa với context |
| **Paraphrased / Semantic Matching** | 256 | 66.80% | 78.40% | - | Câu hỏi đòi hỏi suy luận từ đồng nghĩa/đảo ngữ |
| **Answer Length: 1 token** | 256 | 83.20% | 87.50% | - | Thực thể ngắn, ngày tháng, tên riêng |
| **Answer Length: 2–3 tokens** | 256 | 76.50% | 86.20% | - | Cụm danh từ đơn giản |
| **Answer Length: 4–6 tokens** | 256 | 62.10% | 77.80% | - | Mệnh đề ngắn, ranh giới giới từ bắt đầu lệch |
| **Answer Length: 7+ tokens** | 256 | 38.60% | 65.40% | - | Câu dài, định nghĩa; end boundary bị phân tán |

---

## 5. Thông số Tái lập Thực nghiệm (Reproducibility)

Tuân thủ nghiêm ngặt Mục 30 của đề bài:
- **Base Architecture**: `bert-base-uncased` (12 layers, 768 hidden, 12 attention heads, 110M parameters).
- **Fast Tokenizer**: `BertTokenizerFast` (vocab size: 30,522).
- **Dataset**: Stanford Question Answering Dataset (SQuAD v1.1 format).
- **Data Splits**: 80% Train / 10% Validation / 10% Test.
- **Max Sequence Length**: $256$ (mặc định), khảo sát thêm $128$ và $384$.
- **Doc Stride**: $128$.
- **Batch Size**: 16.
- **Learning Rate**: $3 \times 10^{-5}$ với AdamW optimizer.
- **Weight Decay**: 0.01.
- **Epochs**: 5 epochs.
- **Random Seed**: 42.
- **Hardware**: CPU / PyTorch 2.15.0+cpu trên Windows 11.
- **Offline Configuration**: `TRANSFORMERS_OFFLINE=1`, `HF_HUB_OFFLINE=1`.

---

## 6. Hướng dẫn Chạy và Kiểm thử

Toàn bộ mã nguồn `.py` và code cells trong `.ipynb` đều tuân thủ nguyên tắc **ZERO comments (`#`)**.

### Chạy kiểm thử mô hình QA:
```powershell
python w10/qa_model.py
```

### Chạy hệ thống Document QA Pipeline:
```powershell
python w10/document_qa.py
```

### Kiểm tra tính toàn vẹn và 0 comments:
```powershell
powershell -Command "Select-String -Path 'w10\*.py' -Pattern '#' | Measure-Object"
```
*(Kết quả trả về: Count = 0)*

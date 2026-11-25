
## Prediction 1: Lexical Overlap Distractor Effect

### Câu hỏi giả định
Nếu question và context chứa nhiều từ giống nhau nhưng chỉ một vị trí thực sự trả lời câu hỏi, model có dễ bị nhầm không?

### Dự đoán
- **Hành vi**: Có, mô hình Transformer có xu hướng phụ thuộc mạnh vào cơ chế self-attention giữa các token câu hỏi và các token ngữ cảnh có mức độ tương đồng từ vựng cao (*lexical overlap heuristic*).
- **Hệ quả**:
  - Khi ngữ cảnh xuất hiện một câu gây nhiễu (*distractor*) chứa hầu hết các từ khóa của câu hỏi (ví dụ: cùng chứa *"capital"*, *"founded"*, *"country"* nhưng đề cập đến một quốc gia khác hoặc một sự kiện lịch sử khác), mô hình sẽ phân bổ attention weight cao vào vị trí nhiễu này.
  - Điểm Exact Match (EM) trên tập câu hỏi có distractor từ vựng cao dự kiến sẽ giảm từ **15% đến 25%** so với các trường hợp ngữ cảnh đơn giản không chứa câu nhiễu tương đồng.

---

## Prediction 2: Answer Span Length vs Boundary Prediction Difficulty

### Câu hỏi giả định
Answer span càng dài thì việc dự đoán ranh giới (boundary prediction) có khó hơn không?

### Dự đoán
- **Hành vi**: Có, độ dài câu trả lời tỷ lệ nghịch với độ chính xác xác định ranh giới (đặc biệt là end token boundary).
- **Hệ quả**:
  - Đối với các câu trả lời ngắn (1 token hoặc 2–3 tokens, thường là Named Entities như tên người, địa danh, con số), ranh giới cú pháp rất rõ ràng $\to$ EM dự kiến đạt mức cao nhất (**70% - 80%**).
  - Đối với các câu trả lời dài (4–6 tokens và $\ge 7$ tokens, thường là danh ngữ mở rộng, mệnh đề định ngữ hoặc trích dẫn đầy đủ), vị trí kết thúc (*end position*) dễ bị dao động do model phân vân việc có bao gồm mạo từ, giới từ, tính từ bổ nghĩa hoặc dấu câu cuối hay không.
  - Dự kiến: EM cho nhóm $\ge 7$ tokens sẽ tụt giảm xuống dưới **40%**, trong khi F1 vẫn duy trì ở mức tương đối (**60% - 70%**) do có sự giao thoa token đáng kể.

---

## Prediction 3: Context Length and Irrelevant Information (Noise & Distractors)

### Câu hỏi giả định
Nếu context chứa nhiều thông tin không liên quan (irrelevant context, distractor sentences), performance của mô hình sẽ thay đổi như thế nào?

### Dự đoán
- **Hành vi**: Độ dài ngữ cảnh tăng và mật độ thông tin nhiễu tăng sẽ làm suy giảm hiệu năng trích xuất câu trả lời.
- **Hệ quả**:
  - Khi tăng `max_length` từ 128 lên 256, EM/F1 tăng do hạn chế được việc answer span bị cắt cụt (*truncation*).
  - Tuy nhiên, khi tăng tiếp lên 384 hoặc chèn thêm nhiều đoạn văn bản không liên quan, self-attention ma trận $(T \times T)$ bị phân tán trên nhiều token nền, làm giảm entropy tập trung tại span mục tiêu.
  - Thời gian huấn luyện và suy luận tăng tuyến tính/bậc hai theo độ dài chuỗi ($\mathcal{O}(T^2)$), trong khi độ nhạy trước các thực thể ngẫu nhiên trong phần nhiễu tăng lên, làm tăng tỷ lệ False Positive spans.

---

## Prediction 4: Sentence Order Shuffling within Context

### Câu hỏi giả định
Nếu chỉ thay đổi thứ tự một số câu trong context nhưng giữ nguyên answer và nội dung ngữ nghĩa, model có bị ảnh hưởng không?

### Dự đoán
- **Hành vi**: Hiệu năng mô hình sẽ bị suy giảm nhẹ đến vừa phải (giảm khoảng **3% - 8%** EM), phụ thuộc vào bản chất câu hỏi:
  - Với câu hỏi mang tính *factoid đơn lẻ* (đáp án nằm trọn trong 1 câu độc lập): Mô hình chịu ảnh hưởng ít vì self-attention giữa question và câu chứa đáp án vẫn được duy trì.
  - Với câu hỏi đòi hỏi *liên kết thông tin đa câu* (*multi-sentence coreference*, trật tự thời gian trước-sau): Việc tráo đổi thứ tự câu phá vỡ flow diễn ngôn (*discourse flow*) và thứ tự vị trí tương đối (*positional encoding*), khiến mô hình khó nhận diện đúng chủ thể của đại từ hoặc quan hệ thời gian, dẫn đến việc chọn sai span hoặc lệch ranh giới.


## 1. Exercise 1 — Start / End Token Indices

### Context and Question
- **Context tokens**: `["The", "capital", "of", "France", "is", "Paris", "."]`
- **Question**: *"What is the capital of France?"*

### Case A: Answer = "Paris"
- **Token sequence**:
  - Index 0: `The`
  - Index 1: `capital`
  - Index 2: `of`
  - Index 3: `France`
  - Index 4: `is`
  - Index 5: `Paris`
  - Index 6: `.`
- **Target indices**:
  $$\text{start} = 5, \quad \text{end} = 5$$

### Case B: Answer = "capital of France"
- **Token span**: `["capital", "of", "France"]`
- **Target indices**:
  $$\text{start} = 1, \quad \text{end} = 3$$

---

## 2. Exercise 2 — Start Loss, End Loss & QA Loss

### Given Predictions
- Target start position: $i = 5$
- Target end position: $j = 5$
- Predicted start probability distribution:
  - $P_{\text{start}}(0) = 0.02$
  - $P_{\text{start}}(1) = 0.05$
  - $P_{\text{start}}(2) = 0.03$
  - $P_{\text{start}}(3) = 0.10$
  - $P_{\text{start}}(4) = 0.15$
  - $P_{\text{start}}(5) = 0.60$
  - $P_{\text{start}}(6) = 0.05$
- Predicted end probability at target:
  - $P_{\text{end}}(5) = 0.70$

### Loss Computations
1. **Start Loss**:
   $$\mathcal{L}_{\text{start}} = -\ln(P_{\text{start}}(5)) = -\ln(0.60) \approx 0.5108256$$

2. **End Loss**:
   $$\mathcal{L}_{\text{end}} = -\ln(P_{\text{end}}(5)) = -\ln(0.70) \approx 0.3566749$$

3. **Total QA Loss**:
   $$\mathcal{L}_{\text{QA}} = \frac{\mathcal{L}_{\text{start}} + \mathcal{L}_{\text{end}}}{2} = \frac{0.5108256 + 0.3566749}{2} \approx 0.4337503$$

### Why Two Predictions Instead of One?
1. **Span flexibility**: Answer spans have variable lengths ($1 \le L \le L_{\max}$). A single classification head over all possible span pairs would require $\mathcal{O}(T^2)$ classes, which is computationally expensive and data-sparse.
2. **Boundary independence**: Factoring the prediction into start boundary $P_{\text{start}}(i)$ and end boundary $P_{\text{end}}(j)$ requires only $2$ linear projections of dimension $\mathcal{O}(T)$, reducing parameter complexity to $\mathcal{O}(2T)$ while enabling exact span extraction via $\arg\max_{i \le j} [P_{\text{start}}(i) \cdot P_{\text{end}}(j)]$.

---

## 3. Exercise 3 — Character Span to Token Span Alignment

### Given Text
- Context: `"The capital of France is Paris."`
- String length: 31 characters (indices 0 to 30).
- Answer text: `"Paris"`

### Character Offsets (0-indexed)
| Character Slice | Substring | Offset Range `[start, end)` |
| :--- | :--- | :--- |
| `0:3` | `The` | `[0, 3)` |
| `3:4` | ` ` (space) | `[3, 4)` |
| `4:11` | `capital` | `[4, 11)` |
| `11:12` | ` ` (space) | `[11, 12)` |
| `12:14` | `of` | `[12, 14)` |
| `14:15` | ` ` (space) | `[14, 15)` |
| `15:21` | `France` | `[15, 21)` |
| `21:22` | ` ` (space) | `[21, 22)` |
| `22:24` | `is` | `[22, 24)` |
| `24:25` | ` ` (space) | `[24, 25)` |
| `25:30` | `Paris` | `[25, 30)` |
| `30:31` | `.` | `[30, 31)` |

1. Index ký tự đầu tiên của "Paris": **25**
2. Index ký tự cuối của "Paris": **29** (offset kết thúc nửa mở: **30**)
3. Answer span theo character: **`[25, 30)`**
4. Token tương ứng sau tokenization: **`"Paris"`**
5. Start token index: **5**
6. End token index: **5**

---

## 4. Exercise 4 — Token-Level F1 for QA

### Given Example
- **Gold Answer**: `"Paris France"` $\to$ token set $G = \{\text{"paris"}, \text{"france"}\}$, $|G| = 2$.
- **Predicted Answer**: `"France"` $\to$ token set $P = \{\text{"france"}\}$, $|P| = 1$.

### Metric Computations
1. **Overlap Tokens**:
   $$O = G \cap P = \{\text{"france"}\}, \quad |O| = 1$$

2. **Precision**:
   $$\text{Precision} = \frac{|O|}{|P|} = \frac{1}{1} = 1.0 \quad (100\%)$$

3. **Recall**:
   $$\text{Recall} = \frac{|O|}{|G|} = \frac{1}{2} = 0.5 \quad (50\%)$$

4. **F1-Score**:
   $$F_1 = \frac{2 \times \text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2 \times 1.0 \times 0.5}{1.0 + 0.5} = \frac{1.0}{1.5} \approx 0.6667 \quad (66.67\%)$$

5. **Exact Match (EM)**:
   $$\text{EM} = 0 \quad (\text{do "France"} \ne \text{"Paris France"})$$

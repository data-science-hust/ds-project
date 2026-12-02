# EVAL1 – Evaluation Results Report

> This report is compiled directly from the 12 CSV files provided. The
> configuration names `T`, `TC`, `TS`, and `TSC` are retained exactly as
> they appear in the data. Their abbreviations are not interpreted
> because no accompanying definitions were provided.
> **Table formatting:** Descriptive columns are left-aligned, numerical columns are right-aligned, status columns are centered, and row labels are bolded for easier scanning.


## 1. Results Summary

- The DEV dataset contains **1,400** records. Gold labels are available
  for **1,395** records, while **5** records have missing gold labels.
- Among the available gold labels: class `0` = **746**, class `1` =
  **649**; `needs_adjudication` = **319**, according to
  `gold_summary.csv`.
- Human annotator agreement: raw agreement **77.71%**, Cohen’s kappa
  **0.5511** across **1,400** pairs; **320** cases required adjudication
  (**22.86%**), according to `human_summary.csv`.
- **TSC (0.7927)** achieved the highest Macro-F1, followed by **TS
  (0.7900)**. The small difference between these two configurations is
  not sufficient to support a confident conclusion based on the
  available bootstrap results.
- Across all four configurations, the number of `FN` cases (true class
  `1`, predicted class `0`) is higher than the number of `FP` cases
  (true class `0`, predicted class `1`). Improving recall for class `1`
  is therefore a potential direction for further improvement.

## 2. Gold Labels and Human Annotation

### 2.1. Gold Dataset Distribution

| Metric | Count |
| :--- | ---: |
| **DEV records** | 1,400 |
| **Gold labels** | 1,395 |
| **Missing gold labels** | 5 |
| **Class 0** | 746 |
| **Class 1** | 649 |
| **Needs adjudication (gold summary)** | 319 |

### 2.2. Overall Human Agreement Metrics

| Metric | Value |
| :--- | ---: |
| **Number of pairs** | 1,400 |
| **Raw agreement** | 77.71% |
| **Cohen’s kappa** | 0.5511 |
| **Adjudication cases** | 320 |
| **Adjudication rate** | 22.86% |
| **Flag A rate** | 0.64% |
| **Flag B rate** | 0.79% |

### 2.3. Agreement by Annotator Pair

| Annotator A | Annotator B | n | Agreement | Kappa | Disagreement |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **P1** | P2 | 156 | 69.87% | 0.4346 | 30.13% |
| **P1** | P9 | 156 | 83.97% | 0.6849 | 16.03% |
| **P2** | P3 | 156 | 81.41% | 0.6329 | 18.59% |
| **P3** | P4 | 156 | 85.90% | 0.7123 | 14.10% |
| **P4** | P5 | 156 | 75.00% | 0.5081 | 25.00% |
| **P6** | P5 | 155 | 69.03% | 0.3482 | 30.97% |
| **P6** | P7 | 155 | 82.58% | 0.6269 | 17.42% |
| **P7** | P8 | 155 | 79.35% | 0.5528 | 20.65% |
| **P8** | P9 | 155 | 72.26% | 0.4638 | 27.74% |

**Data validation note:** `gold_summary.csv` reports
`needs_adjudication = 319`, whereas `human_summary(1).csv` reports
`adjudication_n = 320`. Both values are retained in this report. The
counting definitions or filtering procedure should be checked if these
two fields are expected to match.

## 3. Coverage and Output Validity

| Configuration | DEV | Returned | Valid | Invalid | Missing | Coverage | Retry records | Valid without retry | Common no fallback | Evaluated |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **T** | 1,400 | 1,400 | 1,399 | 1 | 0 | 99.93% | 2 | 1,398 | 1,398 | 1,394 |
| **TC** | 1,400 | 1,400 | 1,399 | 1 | 0 | 99.93% | 2 | 1,398 | 1,398 | 1,394 |
| **TS** | 1,400 | 1,400 | 1,399 | 1 | 0 | 99.93% | 3 | 1,397 | 1,398 | 1,394 |
| **TSC** | 1,400 | 1,400 | 1,398 | 2 | 0 | 99.86% | 4 | 1,396 | 1,398 | 1,393 |

- `coverage` is retained as provided in the source file and displayed as
  a percentage.
- The number of `evaluated_n` records is lower than `valid_n` because
  **5 records have missing gold labels**. For `T`, `TC`, and `TS`: 1,399
  valid records minus 5 records with missing gold labels gives 1,394
  evaluated records. For `TSC`: 1,398 valid records minus 5 gives 1,393.
- The columns `retry_record_n`, `valid_no_retry_n`, and
  `common_no_fallback_n` reflect the counts in the CSV files only. This
  report does not infer additional procedural meanings beyond the field
  names.

## 4. LLM Prediction Performance

### 4.1. Overall Metrics

| Configuration | n | Accuracy | Macro-F1 | Kappa | F1 (0) | F1 (1) | Recall (1) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **T** | 1,394 | 77.98% | 0.7707 | 0.5492 | 0.8163 | 0.7252 | 62.50% |
| **TC** | 1,394 | 77.91% | 0.7723 | 0.5494 | 0.8115 | 0.7331 | 65.28% |
| **TS** | 1,394 | 79.48% | 0.7900 | 0.5828 | 0.8219 | 0.7580 | 69.14% |
| **TSC** | 1,393 | 79.68% | 0.7927 | 0.5874 | 0.8221 | 0.7632 | 70.48% |

### 4.2. Precision and Recall by Class

| Configuration | Precision 0 | Recall 0 | Precision 1 | Recall 1 |
| :--- | ---: | ---: | ---: | ---: |
| **T** | 73.73% | 91.42% | 86.35% | 62.50% |
| **TC** | 74.66% | 88.87% | 83.60% | 65.28% |
| **TS** | 76.74% | 88.47% | 83.90% | 69.14% |
| **TSC** | 77.40% | 87.67% | 83.21% | 70.48% |

### 4.3. Confusion Matrix Counts

| Configuration | TN | FP | FN | TP | Total errors (FP + FN) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **T** | 682 | 64 | 243 | 405 | 307 |
| **TC** | 663 | 83 | 225 | 423 | 308 |
| **TS** | 660 | 86 | 200 | 448 | 286 |
| **TSC** | 654 | 92 | 191 | 456 | 283 |

In this table: `TN` = class 0 correctly predicted as 0; `FP` = class 0
predicted as 1; `FN` = class 1 predicted as 0; `TP` = class 1 correctly
predicted as 1. Classes `0` and `1` have not been mapped to business
label names because the source data does not define them.

**Observation:** Comparing `T` with `TSC`, Macro-F1 increases from
**0.7707** to **0.7927**. Recall for class `1` increases from **62.50%**
to **70.48%**, while FP increases from **64** to **92**. The two
configurations have different evaluation sample sizes (`1,394` and
`1,393`); therefore, comparisons of paired improvements should
prioritize the results on the common evaluation set in Section 5.

## 5. Paired Bootstrap Comparison

`Δ Macro-F1` is calculated as **Macro-F1(B) − Macro-F1(A)** on the
common records for each pair. The confidence interval (CI) values are
copied from the source file; the confidence level is not specified in
the CSV.

| A | B | Common n | F1(A) | F1(B) | Δ Macro-F1 | CI lower | CI upper | CI contains 0? |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **T** | TC | 1,394 | 0.7707 | 0.7723 | 0.0016 | -0.0095 | 0.0134 | Yes |
| **T** | TS | 1,394 | 0.7707 | 0.7900 | 0.0193 | 0.0053 | 0.0340 | No |
| **T** | TSC | 1,393 | 0.7705 | 0.7927 | 0.0222 | 0.0063 | 0.0377 | No |
| **TC** | TS | 1,394 | 0.7723 | 0.7900 | 0.0177 | 0.0056 | 0.0301 | No |
| **TC** | TSC | 1,393 | 0.7721 | 0.7927 | 0.0206 | 0.0068 | 0.0338 | No |
| **TS** | TSC | 1,393 | 0.7898 | 0.7927 | 0.0029 | -0.0070 | 0.0125 | Yes |

- `T → TS` and `T → TSC` show positive differences with CIs that **do
  not contain 0** in the supplied results.
- `TC → TS` and `TC → TSC` also have CIs that **do not contain 0**.
- `T → TC` and `TS → TSC` have CIs that **contain 0**. Based on these
  intervals, there is not sufficient evidence to conclude that B
  performs better than A.

## 6. Performance by Source and Category

The following tables show **Macro-F1** by group from
`metrics_by_group.csv`. `n (T)` and `n (TSC)` are the sample sizes for
those two configurations; sample sizes for the other configurations are
not inferred from these columns. Metrics for small groups (for example,
`Vehicles`, n = 11) may fluctuate considerably.

### 6.1. By News Source

| Source | n (T) | n (TSC) | T | TC | TS | TSC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **2sao** | 175 | 175 | 0.8076 | 0.8065 | 0.8109 | 0.8097 |
| **afamily** | 174 | 174 | 0.7467 | 0.7341 | 0.7287 | 0.7368 |
| **cafef** | 175 | 175 | 0.6956 | 0.6753 | 0.7412 | 0.7367 |
| **dantri** | 174 | 174 | 0.6390 | 0.6878 | 0.7138 | 0.6994 |
| **eva** | 173 | 173 | 0.6855 | 0.7121 | 0.7383 | 0.7546 |
| **kenh14** | 174 | 173 | 0.7279 | 0.7212 | 0.7485 | 0.7466 |
| **thanhnien** | 174 | 174 | 0.6821 | 0.7139 | 0.7196 | 0.7138 |
| **tuoitre** | 175 | 175 | 0.6613 | 0.6557 | 0.6212 | 0.6547 |

### 6.2. By Category

| Category | n (T) | n (TSC) | T | TC | TS | TSC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Real Estate** | 30 | 30 | 0.7115 | 0.5957 | 0.7115 | 0.6732 |
| **Technology - Science** | 47 | 47 | 0.6398 | 0.6357 | 0.6083 | 0.5890 |
| **Travel - Food** | 43 | 43 | 0.6742 | 0.7171 | 0.7171 | 0.7832 |
| **Education** | 57 | 57 | 0.7799 | 0.7632 | 0.7467 | 0.7905 |
| **Entertainment - Culture** | 152 | 152 | 0.7476 | 0.7662 | 0.7653 | 0.7933 |
| **Other** | 22 | 22 | 0.8706 | 0.9394 | 0.9394 | 0.9394 |
| **Economy - Finance** | 141 | 141 | 0.7208 | 0.7063 | 0.7389 | 0.7032 |
| **Beauty - Fashion** | 64 | 64 | 0.7263 | 0.7733 | 0.8333 | 0.8333 |
| **Law** | 35 | 35 | 0.4615 | 0.4697 | 0.4776 | 0.4776 |
| **Health** | 81 | 81 | 0.7530 | 0.7527 | 0.7890 | 0.7769 |
| **World** | 88 | 88 | 0.7203 | 0.7203 | 0.7325 | 0.7326 |
| **Sports** | 70 | 70 | 0.5868 | 0.5758 | 0.5837 | 0.5837 |
| **Current Affairs - Society** | 287 | 287 | 0.7258 | 0.7377 | 0.7415 | 0.7339 |
| **Horoscope - Feng Shui** | 41 | 41 | 0.5632 | 0.4459 | 0.4533 | 0.4605 |
| **Vehicles** | 11 | 11 | 0.4762 | 0.4500 | 0.4211 | 0.4500 |
| **Lifestyle - Family** | 225 | 224 | 0.6795 | 0.6732 | 0.7131 | 0.7115 |

**Points to note:** For `TSC`, the source groups with lower Macro-F1
include `tuoitre` and `dantri`. The lower-performing categories include
`Vehicles`, `Horoscope - Feng Shui`, and `Law`. These groups should be
prioritized for further inspection, while taking their sample sizes and
label distributions into account.

*Note: Category names have been translated into English for readability.
Original article titles in the error examples below are retained in
Vietnamese to preserve the source data.*

## 7. Analysis of Incorrect Predictions

### 7.1. Total Errors by Configuration

| Configuration | Number of error rows | FP (0→1) | FN (1→0) |
| :--- | ---: | ---: | ---: |
| **T** | 307 | 64 | 243 |
| **TC** | 308 | 83 | 225 |
| **TS** | 286 | 86 | 200 |
| **TSC** | 283 | 92 | 191 |

These figures match the `FP` and `FN` columns in `llm_metrics.csv`. All
misclassified records are retained in the four `errors_*.csv` files;
they are not reproduced in full here to keep the report readable.

### 7.2. Examples of TSC Errors

| Error type | Source | Category | Article title (original) |
| :--- | :--- | :--- | :--- |
| **FN** | kenh14 | Current Affairs - Society | Người phụ nữ 40 tuổi đến ngân hàng Agribank rút tiền tiết kiệm, nhân viên phát hiện dấu hiệu lạ lập tức báo công an |
| **FN** | eva | Current Affairs - Society | Hoa sữa nở nồng nặc, người dân có được tự ý cắt tỉa cây trước nhà? |
| **FN** | kenh14 | Economy - Finance | Giá vàng 9999 SJC hôm nay 23/9/2026 bao nhiêu 1 chỉ? |
| **FP** | afamily | Entertainment - Culture | Tình trạng của Triệu Lệ Dĩnh |
| **FP** | 2sao | Lifestyle - Family | Ảnh nét căng: Văn Thanh mang trap xịn xò đến nhà vợ ‘trâm anh thế phiệt’ dạm ngõ, trao ngay ‘thẻ lương’ uy tín |
| **FP** | thanhnien | Lifestyle - Family | Thanh Niên: Từ tờ báo 1.300 đồng đến cú click chuột |

### 7.3. Most Frequent Error Groups in TSC

**By source:** `cafef` (46), `kenh14` (43), `eva` (41), `afamily` (39),
`thanhnien` (34).

**By category:** `Lifestyle - Family` (53), `Current Affairs - Society`
(47), `Economy - Finance` (37), `Entertainment - Culture` (27), `Sports`
(21).

> **Note:** A high absolute number of errors does not necessarily
> indicate a high error rate when group sample sizes differ. For a fair
> comparison across groups, refer to Macro-F1, Accuracy, and `n` in
> Section 6.

## 8. Records with Missing Gold Labels

Total: **5**.

| Source | Category | Article title (original) |
| :--- | :--- | :--- |
| **afamily** | Entertainment - Culture | Hòa Minzy đáp trả |
| **eva** | Health | Loại quả lọt top tốt trên thế giới trồng thành công ở Việt Nam, là đặc sản nổi tiếng 200.000 đ/kg, tốt cho sức khỏe |
| **eva** | Lifestyle - Family | 10 câu đố vui lịch sử Việt Nam nhân dịp Lễ 2/9, bé làm đúng được bao nhiêu câu? |
| **kenh14** | Health | Nghiên cứu của ĐH Mỹ: Ăn 2 LOẠI trái cây giúp hạ huyết áp, cải thiện mạch máu và “bảo vệ” thận, ở Việt Nam bán rẻ bèo |
| **thanhnien** | Current Affairs - Society | Thêm chỗ dựa cho chắc |

These records should be reviewed and labeled if greater evaluation-set
coverage is required. No labels should be assigned automatically without
confirmed adjudication or ground truth.

## 9. Conclusions and Next Steps

1.  **Prefer `TSC` if the only objective is the observed Macro-F1:** it
    achieves **0.7927** on **1,393** evaluation records, but its
    advantage over `TS` is very small (**Δ = 0.0029** on 1,393 common
    records); the CI for this difference contains 0.
2.  **`TS` is a nearly equivalent option based on the current results:**
    it has Macro-F1 **0.7900**, `invalid_n = 1`, and
    `retry_record_n = 3`, compared with `TSC`, which has `invalid_n = 2`
    and `retry_record_n = 4`. Cost and latency data are not available,
    so operational efficiency cannot be determined.
3.  **Review gold-label reliability:** resolve the 5 records with
    missing labels and investigate the discrepancy between 319 and 320
    adjudication cases in the two summary files.
4.  **Conduct a deeper group-level error analysis:** focus on categories
    with low Macro-F1 and cases where class `1` is predicted as class
    `0`. Also inspect label distributions to avoid misleading
    conclusions caused by class imbalance.

## 10. Source Files

The paths below are **relative paths**. They work on GitHub when the
Markdown file and the CSV files are stored in the same directory and the
filenames remain unchanged.

- [`coverage.csv`](./coverage.csv)
- [`gold_summary.csv`](./gold_summary.csv)
- [`human_agreement.csv`](./human_agreement%281%29.csv)
- [`human_summary.csv`](./human_summary%281%29.csv)
- [`llm_metrics.csv`](./llm_metrics.csv)
- [`metrics_by_group.csv`](./metrics_by_group.csv)
- [`paired_bootstrap.csv`](./paired_bootstrap%281%29.csv)
- [`missing_dev_gold.csv`](./missing_dev_gold.csv)
- [`errors_T.csv`](./errors_T.csv)
- [`errors_TC.csv`](./errors_TC.csv)
- [`errors_TS.csv`](./errors_TS.csv)
- [`errors_TSC.csv`](./errors_TSC.csv)

------------------------------------------------------------------------

**Data source:** The 12 CSV files provided. Decimal values are rounded
for presentation; refer to the original CSV files when exact values are
required.

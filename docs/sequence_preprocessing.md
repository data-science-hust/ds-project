# Shared DL Sequence Preprocessing & PhoW2V Embeddings (P5 Handoff)

This document describes the shared sequence preprocessing pipeline in `src/ds_project/modeling/sequence.py` and the precomputed artifacts in `data/processed/sequence/` used by **BiLSTM + PhoW2V (P5)**, **BiGRU + PhoW2V (P6)**, and **TextCNN + PhoW2V (P7)**.

## Pipeline Summary

1. **Normalization (`normalize_title`)**:
   - Strip invisible Unicode characters (zero-width spaces, BOM, soft hyphen).
   - Unicode NFC + whitespace collapse.
   - Vietnamese new-style tone normalization (`src/ds_project/modeling/tone_norm.py`, e.g., `hóa` → `hoá`, `hòa` → `hoà`) to match PhoW2V's vocabulary.
   - **Preserves casing and punctuation** (`?`, `!`, `...`, quotes) as required by Plan §6 (note: preserving case introduces some case-duplicate vocab entries such as `Vì_sao` vs. `vì_sao`, tracked in `sequence_report.json`).
2. **Word segmentation**: `PyVi ViTokenizer` (`segment_vietnamese`).
3. **Vocabulary & Padding**:
   - Fitted **strictly on `train`** (20,000 headlines) with **`min_frequency = 2`**. Dropping single-occurrence tokens removes singleton memorization noise and ensures `<unk>` (`id = 1`) appears during training (~3.3% of train tokens) instead of remaining untrained.
   - Reserved IDs: `<pad> = 0` (exact zero vector), `<unk> = 1` (initialized to the mean of exact PhoW2V vectors).
   - `max_length = 30` selected from the 99th percentile of `train + dev` (`<0.75%` truncation).
4. **PhoW2V Embedding Matrix (`embedding_matrix.npy`)**:
   - Extracted from `word2vec_vi_words_300dims.txt` (300-dim `float32`).
   - Lookup order:
     1. Exact match in PhoW2V.
     2. Lowercase match in PhoW2V.
     3. Strict sub-token fallback (`min_subtoken_coverage = 1.0`, greedy longest `_`-span weighted average, **L2-renormalized** to match constituent PhoW2V norms, **skipping Title-Case proper nouns** such as `Doãn_Hải_My` / `Quyền_Linh` so person names are not mapped to literal syllable nouns, while recovering clickbait compounds like `Vì_sao`, `Hé_lộ`, `Phó_Chủ_tịch`).
     4. Random `N(0, 0.05)` initialization for remaining true OOV tokens.

## Artifacts in `data/processed/sequence/`

| File | Description |
| :--- | :--- |
| `train.npz`, `dev.npz`, `test_seen.npz`, `test_unseen.npz` | Compressed arrays: `record_id`, `token_ids` `(N, 30)`, `lengths` `(N,)`. |
| `embedding_matrix.npy` | `(vocab_size, 300)` `float32` PhoW2V matrix aligned with `preprocessor.json`. |
| `preprocessor.json` | Frozen `token_to_id` mapping (`min_frequency=2`) and `max_length=30`. |
| `oov_report.json` | Exact PhoW2V coverage, sub-token recovery, true OOV tokens, and per-split token OOV / `<unk>` rates. |
| `sequence_report.json` | Full preprocessing metadata, truncation rates, case-duplicate stats, and OOV summary. |

## Usage for BiLSTM (P5), BiGRU (P6), and TextCNN (P7)

```python
import numpy as np
from ds_project.correction.loader import load_dev, load_test, load_train_set
from ds_project.modeling.sequence import PAD_ID, load_sequence_split

embedding_matrix = np.load("data/processed/sequence/embedding_matrix.npy")

df_train = load_train_set(variant="full_corrected")  # 20,000 rows
df_dev = load_dev(include_gold=True)                 # 1,395 gold rows

train_ds = load_sequence_split("train", labels_df=df_train)
dev_ds = load_sequence_split("dev", labels_df=df_dev)
test_seen_ds = load_sequence_split("test_seen")      # 1,000 rows (unlabeled for pred CSV)
test_unseen_ds = load_sequence_split("test_unseen")  # 1,200 rows (unlabeled for pred CSV)
```

In PyTorch, initialize `nn.Embedding.from_pretrained(torch.from_numpy(embedding_matrix), padding_idx=PAD_ID)`.

## PhoBERT Helper (Optional for P8)

```python
from ds_project.modeling.sequence import segment_vietnamese_text

segmented_title = segment_vietnamese_text("Văn hóa hòa bình...")
```

## Rebuilding

```bash
python scripts/build_sequence_features.py \
  --embeddings-path data/processed/embeddings/word2vec_vi_words_300dims.txt \
  --replace
```


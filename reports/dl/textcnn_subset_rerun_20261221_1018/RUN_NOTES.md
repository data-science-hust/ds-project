# TextCNN subset scaling rerun

Completed 2026-12-21. Verified 15 unique level/seed aggregate rows, 15 checkpoints, five level summaries with three runs each, and 6,400 training records in all 15 run rows.

Supervised training uses 6,400 subset records with labels from load_subset(level, seed).
Levels: 0, 0.25, 0.5, 0.75, 1. Seeds: 2026, 42, 123.

Shared preprocessing is retained: vocabulary was fitted on all 20,000 training headlines.
Max length used train and dev. See docs/sequence_preprocessing.md.

The synthetic alignment test passed; the real-data count check returned 6,400 at all levels for seed 2026.

Checkpoints and aggregate metric rows are per seed. Prediction filenames omit the seed.
Later seeds overwrite earlier predictions; the default final seed is 123.

Checkpoint best_epoch is the stopping epoch, not necessarily the best epoch.
The saved model state is restored to the best dev state.

New models, predictions and reports use textcnn_subset_rerun_20261221_1018 directories; prior outputs are preserved.

The prior reports/dl/textcnn_summary.json recorded train=20,000 alongside a 0.5 correction-level run. The old scaling path overlaid subset labels on the full training dataset and returned all full-training records.
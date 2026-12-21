import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_textcnn import SequenceDataset, scaled_train_dataset

class TextCNNScalingTests(unittest.TestCase):
    def test_subset_ids_and_labels_align(self):
        full = SequenceDataset(record_id=np.array(["a", "b", "c"]), token_ids=np.array([[1], [2], [3]]), lengths=np.array([1, 1, 1]), labels=np.array([1, 1, 1]))
        subset = pd.DataFrame({"record_id": ["c", "a"], "label": [0, 1]})
        with patch("scripts.train_textcnn.load_subset", return_value=subset):
            scaled = scaled_train_dataset(full, 0.5, 42)
        self.assertEqual(scaled.record_id.tolist(), ["a", "c"])
        self.assertEqual(scaled.labels.tolist(), [1, 0])
        self.assertEqual(scaled.token_ids.tolist(), [[1], [3]])
        self.assertEqual(scaled.lengths.tolist(), [1, 1])
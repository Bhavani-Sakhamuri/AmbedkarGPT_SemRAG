# tests/test_chunking.py

import numpy as np
from src.chunking.buffer_merger import BufferMerger


def test_should_merge_true():
    merger = BufferMerger(cosine_threshold=0.8, max_tokens=100)

    v1 = np.array([1.0, 0.0])
    v2 = np.array([0.9, 0.1])

    merged_text = "This is a valid merged sentence."

    assert merger.should_merge(v1, v2, merged_text) is True


def test_should_merge_false_due_to_tokens():
    merger = BufferMerger(cosine_threshold=0.5, max_tokens=3)

    v1 = np.array([1.0, 0.0])
    v2 = np.array([1.0, 0.0])

    merged_text = "This will exceed token limit"

    assert merger.should_merge(v1, v2, merged_text) is False

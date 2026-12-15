from pathlib import Path

import pytest

SNAPSHOT = Path(__file__).resolve().parents[1] / "data/raw/2026-10-28"
# Tests that read the InferenceX snapshot, which is not stored in the repository.
needs_snapshot = pytest.mark.skipif(
    not SNAPSHOT.is_dir(), reason="needs the InferenceX snapshot; run scripts/fetch_inferencex.py data/raw/2026-10-28")

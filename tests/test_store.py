import numpy as np
from rudder.core.store import InsightStore


def test_register_and_utility(tmp_path):
    s = InsightStore(tmp_path)
    rec = s.register_insight(
        vector=np.ones(8, dtype=np.float32), model_id="m", layer=12, tags=["c"]
    )
    v = s.load_vector(rec.insight_id)
    assert v.shape == (8,)
    s.update_utility(rec.insight_id, success=True, steps_saved=2)
    r2 = s.get_insight(rec.insight_id)
    assert r2.success_count == 1
    assert r2.use_count == 1
    assert r2.utility_score > 0


def test_near_duplicate(tmp_path):
    s = InsightStore(tmp_path)
    s.register_insight(vector=np.array([1, 0, 0, 0], dtype=np.float32), model_id="m", layer=1)
    dups = s.find_near_duplicates(np.array([0.999, 0, 0, 0], dtype=np.float32), threshold=0.99)
    assert len(dups) == 1

import numpy as np

from fault_mapping import aggregate_probs, load_mapping


def test_mapping_coverage():
    mapping=load_mapping()
    assert sorted(i for g in mapping["groups"] for i in g["fault_ids"]) == list(range(48))

def test_one_hot_and_normalization():
    for fault in range(48):
        probs=np.eye(48)[fault]
        grouped=aggregate_probs(probs)
        assert grouped.shape == (8,)
        assert np.isclose(grouped.sum(),1)
        assert np.isclose(grouped.max(),1)

def test_batch():
    x=np.ones((3,48))/48
    y=aggregate_probs(x)
    assert y.shape == (3,8)
    np.testing.assert_allclose(y.sum(axis=1), 1)

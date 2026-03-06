import numpy as np

from sph_system.encoding.sparse_encoder import SparseEncoder


def test_sparse_encoder_top_k() -> None:
    enc = SparseEncoder(input_dim=8, output_dim=64, top_k=5, bucket_count=4)
    x = np.array([0.1, -1.0, 0.2, 0.9, 0.4, -0.7, 0.8, 0.3], dtype=np.float64)
    out = enc.encode(x)
    assert out.indices.shape[0] == 5
    assert out.dimension == 64
    assert np.all(np.abs(out.values[:-1]) >= np.abs(out.values[1:]))

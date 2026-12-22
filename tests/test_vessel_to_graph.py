import numpy as np

from graph_dr.graph_stream.vessel_to_graph import (
    EDGE_FEAT_DIM,
    NODE_FEAT_DIM,
    build_vessel_prob_loader,
    cache_graphs_in_chunks,
    vessel_prob_to_graph,
)


def _synthetic_vessel_tree_512() -> np.ndarray:
    prob = np.zeros((512, 512), dtype=np.float32)
    # Main vertical trunk
    prob[100:400, 252:260] = 0.9
    # Left branch (bifurcation at y~250, x~256)
    for step in range(120):
        r = 250 - step // 2
        c = 256 - step
        prob[r - 2 : r + 3, c - 2 : c + 3] = 0.88
    # Right branch
    for step in range(120):
        r = 250 - step // 2
        c = 256 + step
        prob[r - 2 : r + 3, c - 2 : c + 3] = 0.88
    return prob


def test_vessel_to_graph_synthetic_tree():
    prob = _synthetic_vessel_tree_512()
    g = vessel_prob_to_graph(prob, image_id="syn_01")

    assert g.x.ndim == 2
    assert g.x.shape[1] == NODE_FEAT_DIM
    assert g.num_nodes >= 3  # trunk endpoints + branches + bifurcation
    assert g.edge_index.shape[0] == 2
    assert g.num_edges >= 2
    assert g.edge_attr.shape == (g.num_edges, EDGE_FEAT_DIM)
    assert np.isfinite(g.x.numpy()).all()
    assert np.isfinite(g.edge_attr.numpy()).all()
    # Tortuosity (col 2) must be >= 1.0
    assert (g.edge_attr[:, 2].numpy() >= 1.0 - 1e-5).all()


def test_vessel_to_graph_empty_map_fallback():
    empty = np.zeros((512, 512), dtype=np.float32)
    g = vessel_prob_to_graph(empty, image_id="empty_01")

    assert g.x.shape == (1, NODE_FEAT_DIM)
    assert float(g.x.abs().sum()) == 0.0
    assert g.edge_index.shape == (2, 0)
    assert g.edge_attr.shape == (0, EDGE_FEAT_DIM)


def test_cache_graphs_in_chunks_resumable(tmp_path):
    prob = _synthetic_vessel_tree_512()
    ids = ["img_0", "img_1", "img_2"]
    chunks = cache_graphs_in_chunks(ids, lambda _: prob, tmp_path, chunk_size=2)
    assert len(chunks) == 2
    assert all(p.exists() for p in chunks)


def test_build_vessel_prob_loader_npz_and_npy(tmp_path):
    import pandas as pd

    v_dir = tmp_path / "vessels"
    v_dir.mkdir()
    np.savez_compressed(v_dir / "ves_eyepacs_frames_train_000.npz", eyepacs_10_left=np.full((64, 64), 255, dtype=np.uint8))
    np.save(v_dir / "ddr_img1.npy", np.full((64, 64), 0.5, dtype=np.float32))

    df = pd.DataFrame({
        "image_id": ["eyepacs_10_left", "ddr_img1"],
        "dataset": ["eyepacs", "ddr"],
        "source_kind": ["crop_npy_shard", "tar_member"],
        "shard_path": ["/s/frames_train_000.npy", "/s/ddr.tar"],
    })
    loader = build_vessel_prob_loader(df, v_dir, local_tmp_dir=tmp_path / "tmp")
    assert np.allclose(loader("eyepacs_10_left"), 1.0, atol=1e-4)
    assert np.allclose(loader("ddr_img1"), 0.5, atol=1e-4)

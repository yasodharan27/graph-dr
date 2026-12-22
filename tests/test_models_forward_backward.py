import torch

from graph_dr.frontend.vessel_lwnet import WNet
from graph_dr.fusion_head.corn_head import corn_loss, decode_corn_logits
from graph_dr.fusion_head.cross_modal import CrossModalFusion, GraphDRModel
from graph_dr.graph_stream.gat_encoder import VascularGATEncoder
from graph_dr.semantic_stream.retfound_peft import RETFoundLoRAEncoder


def test_a4_full_dual_stream_forward_backward_cpu():
    torch.manual_seed(42)
    b = 2
    images = torch.rand(b, 3, 224, 224)
    grades = torch.tensor([0, 3], dtype=torch.long)

    # 2 graphs in a batch: graph 0 has 3 nodes, graph 1 has 2 nodes
    graph_x = torch.randn(5, 6)
    graph_edge_index = torch.tensor([[0, 1, 1, 2, 3, 4], [1, 0, 2, 1, 4, 3]], dtype=torch.long)
    graph_edge_attr = torch.rand(6, 5)
    graph_batch = torch.tensor([0, 0, 0, 1, 1], dtype=torch.long)

    sem = RETFoundLoRAEncoder(use_stub=True, out_dim=256)
    gat = VascularGATEncoder(in_dim=6, edge_dim=5, hidden_dim=128, out_dim=256, heads=4)
    fusion = CrossModalFusion(embed_dim=256, graph_node_dim=128, num_heads=4)
    model = GraphDRModel(
        ablation="A4_full_dual_stream",
        semantic_encoder=sem,
        graph_encoder=gat,
        fusion=fusion,
        embed_dim=256,
    )

    logits = model(
        images=images,
        graph_x=graph_x,
        graph_edge_index=graph_edge_index,
        graph_edge_attr=graph_edge_attr,
        graph_batch=graph_batch,
    )
    assert logits.shape == (b, 4)

    loss = corn_loss(logits, grades)
    loss.backward()
    assert torch.isfinite(loss)

    probs, preds = decode_corn_logits(logits)
    assert probs.shape == (b, 5)
    assert preds.shape == (b,)
    assert torch.allclose(torch.tensor(probs.sum(axis=1)), torch.ones(b, dtype=torch.float64), atol=1e-5)


def test_lwnet_wnet_eval_shape():
    model = WNet(mode="eval")
    x = torch.rand(1, 3, 64, 64)
    out = model(x)
    assert out.shape == (1, 1, 64, 64)

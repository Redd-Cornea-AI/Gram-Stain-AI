import torch

from gram_stain_ai.models import build_mil_model


def test_dsmil_forward_shapes() -> None:
    model = build_mil_model(feature_size=16, num_classes=1)
    features = torch.randn(7, 16)
    instance_logits, bag_logits, attention, bag_repr = model(features)
    assert instance_logits.shape == (7, 1)
    assert bag_logits.shape == (1, 1)
    assert attention.shape == (7, 1)
    assert bag_repr.shape == (1, 1, 16)
    assert torch.allclose(attention.sum(dim=0), torch.ones(1), atol=1e-5)

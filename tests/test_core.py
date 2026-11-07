import torch

from tnt_pytorch import Norm, Tent, collect_params, configure_model, softmax_entropy
from tnt_pytorch.models import TinyCNN


def test_entropy_matches_manual_formula() -> None:
    logits = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    probabilities = logits.softmax(dim=1)
    expected = -(probabilities * probabilities.log()).sum(dim=1)
    torch.testing.assert_close(softmax_entropy(logits), expected)


def test_entropy_is_finite_for_large_logits() -> None:
    logits = torch.tensor([[1000.0, -1000.0, 0.0]], requires_grad=True)
    entropy = softmax_entropy(logits)
    assert torch.isfinite(entropy).all()
    entropy.sum().backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_configure_uses_batch_norm_batch_statistics() -> None:
    model = TinyCNN(10)
    model.features[1].running_mean.fill_(3.0)
    configure_model(model)
    assert not model.training
    assert model.features[1].training
    assert model.features[1].track_running_stats is False
    assert model.features[1].running_mean is None
    params, names = collect_params(model)
    assert len(params) == 4
    assert names == ["features.1.weight", "features.1.bias", "features.4.weight", "features.4.bias"]


def test_configure_rejects_norm_free_model() -> None:
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1), torch.nn.ReLU())
    try:
        configure_model(model)
    except Exception as error:
        assert "normalization" in str(error)
    else:
        raise AssertionError("expected a normalization error")


def test_tent_updates_only_norm_parameters_and_resets() -> None:
    model = configure_model(TinyCNN(10))
    params, _ = collect_params(model)
    optimizer = torch.optim.Adam(params, lr=1e-2)
    tented = Tent(model, optimizer)
    before = {name: value.detach().clone() for name, value in model.named_parameters() if value.requires_grad}
    frozen = {name: value.detach().clone() for name, value in model.named_parameters() if not value.requires_grad}
    tented(torch.randn(4, 3, 16, 16))
    after = {name: value.detach() for name, value in model.named_parameters() if value.requires_grad}
    assert any(not torch.equal(before[name], after[name]) for name in before)
    for name, value in frozen.items():
        assert torch.equal(value, dict(model.named_parameters())[name])
    tented.reset()
    for name, value in model.named_parameters():
        if name in before:
            assert torch.equal(before[name], value)


def test_norm_baseline_uses_batch_statistics() -> None:
    model = TinyCNN(10)
    normed = Norm(model)
    assert model.features[1].training
    assert normed(torch.ones(2, 3, 16, 16)).shape == (2, 10)
    normed.reset()

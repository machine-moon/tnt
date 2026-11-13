"""E7 follow-up: does each corruption shrink or grow BatchNorm input variance relative to training? (LeViT, early layers)

    uv run --no-sync python analysis/variance_sign.py     (from the tnt-pytorch folder)
Prints, per corruption and BatchNorm layer, mean over channels of log(test variance / training variance):
negative = the corruption SHRINKS the variance, positive = it GROWS it. Forward passes only.
"""
import torch
from tnt_pytorch.experiments import load_experiment
from tnt_pytorch.evaluate import split_dataset, split_loader
from tnt_pytorch.models import build_model
from tnt_pytorch.device import resolve_device, move_model

config, _ = load_experiment("cfgs/levit_weather.yaml", ["data.num_examples=1024"])
device = resolve_device("auto")
model, spec = build_model(config.model)
model = move_model(model, device).eval()
bns = [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)][:12]
for corruption in ("snow", "frost", "fog", "brightness"):
    acc = {}
    hooks = []
    for name, m in bns:
        def hook(_m, inp, name=name):
            x = inp[0].detach().float()
            x = x.transpose(0, 1).reshape(x.shape[1], -1)  # [C, everything else]
            s = acc.setdefault(name, [0, 0, 0])
            s[0] = s[0] + x.sum(1); s[1] = s[1] + (x * x).sum(1); s[2] += x.shape[1]
        hooks.append(m.register_forward_pre_hook(hook))
    loader = split_loader(split_dataset(config, spec, corruption, 5), config, device)
    with torch.no_grad():
        for images, _ in loader:
            model(images.to(device))
    for h in hooks:
        h.remove()
    print(f"\n{corruption}")
    for name, m in bns:
        s0, s1, n = acc[name]
        var = s1 / n - (s0 / n) ** 2
        ratio = torch.log(var.clamp_min(1e-8) / (m.running_var + 1e-8))
        print(f"  {name:<40} mean log(var_test/var_train) = {ratio.mean().item():+.2f}")

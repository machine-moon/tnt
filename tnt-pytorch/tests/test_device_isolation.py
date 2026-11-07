from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "src" / "tnt_pytorch"
FORBIDDEN = (".cuda(", '.to("cuda")', ".to('cuda')", "torch.cuda", '.to("tpu")', "torch.tpu")


def test_device_specific_code_is_confined_to_device_package() -> None:
    offenders: list[str] = []
    for path in SOURCE.rglob("*.py"):
        if "device" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        for token in FORBIDDEN:
            if token in text:
                offenders.append(f"{path.relative_to(SOURCE)}: {token}")
    assert not offenders, offenders

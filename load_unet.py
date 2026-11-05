
def load_unet(checkpoint_path, device=None):
    import torch
    from src.models.unet import UNet2D

    device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    model = UNet2D(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])

    return model.to(device).eval(), checkpoint["config"], device


def predict_flair(model, inputs, config, device):
    import torch

    # inputs: normalized tensor (B, 3, 192, 192), ordered T1n/T1c/T2w.
    assert inputs.ndim == 4 and inputs.shape[1] == 3

    inputs = inputs.to(
        device=device,
        dtype=torch.float32,
    )

    if config["input_mode"] == "t2_only":
        inputs = inputs.clone()
        inputs[:, :2] = 0

    with torch.no_grad():
        # Why: return raw predictions. The agreed evaluator handles
        # brain masks and prediction-range conventions separately.
        return model(inputs).float()

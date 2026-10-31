import torch

from .data import paired_flips
from .metrics import PatientMetrics, synthesis_loss


def prepare_batch(batch, device, input_mode):
    x = batch["x"].to(device, non_blocking=True)
    if input_mode == "t2_only":
        x = x.clone()
        x[:, :2] = 0
    return (x, batch["y"].to(device, non_blocking=True),
            batch["brain_mask"].to(device, non_blocking=True))


def train_epoch(model, loader, optimizer, scaler, device, config):
    model.train()
    total, count = 0.0, 0.0
    for batch in loader:
        if config["augment"]:
            batch = paired_flips(batch)
        x, y, mask = prepare_batch(batch, device, config["input_mode"])
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
            prediction = model(x)
        # Compute losses in float32 outside autocast.
        loss = synthesis_loss(prediction.float(), y, mask, config["ssim_weight"])
        if not torch.isfinite(loss).item():
            raise RuntimeError("Non-finite training loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"],
                                      error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        pixels = mask.sum().item()
        total += loss.item() * pixels
        count += pixels
    if not count:
        raise ValueError("Empty training loader")
    return total / count


@torch.no_grad()
def evaluate(model, loader, device, config, on_batch=None):
    model.eval()
    metrics = PatientMetrics()
    total, count = 0.0, 0.0
    for batch in loader:
        x, y, mask = prepare_batch(batch, device, config["input_mode"])
        prediction = model(x).float()
        loss = synthesis_loss(prediction, y, mask, config["ssim_weight"])
        pixels = mask.sum().item()
        total += loss.item() * pixels
        count += pixels
        metrics.update(prediction, y, mask, batch["patient_id"])
        if on_batch is not None:
            on_batch(batch, prediction.cpu())
    if not count:
        raise ValueError("Empty evaluation loader")
    return total/count, metrics

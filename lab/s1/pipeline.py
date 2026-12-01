"""Section 1 · the pipeline you optimise.

This file trains ResNet-18 for one epoch on 10k parcel-sized images and then
serves batched predictions. It is correct, and it is slow ON PURPOSE in
several places. Do not guess which: profile first (`python run.py s1 profile`),
name the bottleneck, change ONE thing, re-measure (`python run.py s1 bench --tag ...`).

Contract with the frozen benchmark (lab/s1/bench.py) — keep these names:
    build_model() -> nn.Module
    make_optimizer(model) -> torch.optim.Optimizer
    train_loader() / infer_loader() -> iterable of (x, y)   x: uint8 or float, any layout
    train_one_epoch(model, opt, loader, device) -> list[float]  (per-step losses)
    prepare_for_inference(model, device) -> nn.Module
    infer_step(model, x_on_device) -> logits   (x already moved by the bench)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from lab.common import DATA

IMAGE_SIZE = 64          # the camera crop size used at the sorting station
BATCH_SIZE = 64
INFER_BATCH = 64
NUM_WORKERS = 0
MEAN = np.array([0.491, 0.482, 0.447], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.247, 0.243, 0.262], dtype=np.float32).reshape(1, 3, 1, 1)


class ParcelImages(torch.utils.data.Dataset):
    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        self.x, self.y = d[f"x_{split}"], d[f"y_{split}"]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], int(self.y[i])


def collate_images(samples):
    images, labels = zip(*samples)
    batch = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)
    # Resize while pixels are bytes, then normalize every image in the batch.
    resized = F.interpolate(batch, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear",
                            align_corners=False, antialias=True)
    pixels = resized.numpy().astype(np.float32)
    pixels /= 255.0
    pixels -= MEAN
    pixels /= STD
    return torch.from_numpy(pixels), torch.tensor(labels)


def build_model() -> torch.nn.Module:
    model = torchvision.models.resnet18(num_classes=10)
    return model.to(memory_format=torch.channels_last)


def make_optimizer(model):
    fused = next(model.parameters()).is_cuda
    return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4, fused=fused)


def train_loader():
    return torch.utils.data.DataLoader(ParcelImages("train"), batch_size=BATCH_SIZE,
                                       shuffle=True, num_workers=NUM_WORKERS, collate_fn=collate_images)


def infer_loader():
    return torch.utils.data.DataLoader(ParcelImages("test"), batch_size=INFER_BATCH,
                                       shuffle=False, num_workers=NUM_WORKERS, collate_fn=collate_images)


def train_one_epoch(model, opt, loader, device) -> list[float]:
    model.train()
    mixed_precision = device.type == "cuda"
    dtype = torch.float16
    if mixed_precision and torch.cuda.is_bf16_supported(including_emulation=False):
        dtype = torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=mixed_precision and dtype == torch.float16)
    losses = []
    for step, (x, y) in enumerate(loader):
        x = x.to(device=device, memory_format=torch.channels_last, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=mixed_precision):
            loss = F.cross_entropy(model(x), y)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses.append(loss.detach())
        if step % 100 == 0:
            mean_loss = torch.stack(losses[-100:]).mean().item()
            print(f"  step {step:4d}  loss {mean_loss:.3f}")
    return torch.stack(losses).cpu().tolist() if losses else []


def prepare_for_inference(model, device):
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    return model.to(device=device, dtype=dtype).eval()


@torch.no_grad()
def infer_step(model, x):
    x = x.to(dtype=model.conv1.weight.dtype, memory_format=torch.channels_last)
    return model(x)

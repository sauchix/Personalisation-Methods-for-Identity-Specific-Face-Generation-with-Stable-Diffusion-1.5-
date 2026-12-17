"""
Image-conditioned identity training — alignment + diffusion variant.
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from diffusers.models.attention_processor import AttnProcessor2_0
from PIL import Image
from torchvision import transforms

from train_imgcond import SD_MODEL_ID, load_base_unet
from train_imgcond_xattn import freeze_unet_except_cross_attn


# Models — Projector + MLP aligner

class MagFaceProjector(nn.Module):
    def __init__(self, in_dim=512, out_dim=768, num_tokens=16):
        super().__init__()
        self.num_tokens = num_tokens
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim * num_tokens),
            nn.GELU(),
            nn.Linear(out_dim * num_tokens, out_dim * num_tokens),
            nn.LayerNorm(out_dim * num_tokens),
        )

    def forward(self, x):  # (B, 512) → (B, 16, 768)
        return self.net(x).reshape(x.shape[0], self.num_tokens, -1)


class MLPAligner(nn.Module):
    """Checks cosine-similarity alignment loss against CLIP-I.
    """
    def __init__(self, dim=768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
        )

    def forward(self, x):
        return self.net(x)


# Dataset

class ImgCondAlignDataset(Dataset):
    """
    Produces image pixels, magface_emb, clip_image_emb for each image
    """
    def __init__(self, manifest_dir, image_size=512, epoch_length=10**9, seed=42):
        manifest_dir = Path(manifest_dir)
        with open(manifest_dir / "manifest.json") as f:
            manifest = json.load(f)
        self.entries = manifest["entries"]

        # Load precomputed embeddings
        self.magface = np.load(manifest_dir / "magface_embeddings.npz")["embeddings"]
        self.clip_i  = np.load(manifest_dir / "clip_image_embeddings.npz")["embeddings"]
        assert len(self.magface) == len(self.entries)
        assert len(self.clip_i) == len(self.entries)
        print(f"[dataset] {len(self.entries)} images, "
              f"MagFace={self.magface.shape}, CLIP-I={self.clip_i.shape}")

        self.image_size = image_size
        self.epoch_length = epoch_length
        self.rng = np.random.default_rng(seed)

        # Image preprocessing
        self.tf = transforms.Compose([
            transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),                     
            transforms.Normalize([0.5]*3, [0.5]*3),
        ])

    def __len__(self):
        return self.epoch_length

    def __getitem__(self, _):
        idx = int(self.rng.integers(0, len(self.entries)))
        entry = self.entries[idx]
        pil = Image.open(entry["image_path"]).convert("RGB")
        return {
            "pixel_values": self.tf(pil),
            "magface_emb":  torch.from_numpy(self.magface[idx]).float(),
        }


def collate_fn(batch):
    return {
        "pixel_values":   torch.stack([b["pixel_values"]   for b in batch]),
        "magface_emb":    torch.stack([b["magface_emb"]    for b in batch]),
        "clip_image_emb": torch.stack([b["clip_image_emb"] for b in batch]),
    }

def build_models(args, device):
    print("[build] vae")
    vae = AutoencoderKL.from_pretrained(
        SD_MODEL_ID, subfolder="vae", torch_dtype=torch.float16,
    ).to(device).eval()
    vae.requires_grad_(False)

    print("[build] noise scheduler")
    noise_scheduler = DDPMScheduler.from_pretrained(SD_MODEL_ID, subfolder="scheduler")

    print("[build] base UNet (FFT)")
    unet = load_base_unet(args.base_unet, device)
    unet.set_attn_processor(AttnProcessor2_0())

    n_train, n_total = freeze_unet_except_cross_attn(unet)
    print(f"  cross-attn trainable: {n_train:,} / {n_total:,} "
          f"({100 * n_train / n_total:.2f}%)")

    unet.enable_gradient_checkpointing()
    if hasattr(unet, "enable_input_require_grads"):
        unet.enable_input_require_grads()
    unet = unet.to(device)
    unet.train()

    print("[build] projector (MagFace 512 → 768)")
    projector = MagFaceProjector(in_dim=512, out_dim=768).to(device)
    n_proj = sum(p.numel() for p in projector.parameters())
    print(f"  projector params: {n_proj:,}")

    print("[build] MLP aligner (768 → 768)")
    aligner = MLPAligner(dim=768).to(device)
    n_align = sum(p.numel() for p in aligner.parameters())
    print(f"  aligner params: {n_align:,}")

    print(f"[build] TOTAL trainable: {n_train + n_proj + n_align:,}")

    return {
        "vae":             vae,
        "noise_scheduler": noise_scheduler,
        "unet":            unet,
        "projector":       projector,
        "aligner":         aligner,
    }

# Save training checkpoints
def save_checkpoint(out_dir: Path, step: int, models, optimizer, args):
    ckpt_dir = out_dir / f"step_{step:07d}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Trainable cross-attn weights
    cross_attn_state = {
        name: p.detach().cpu().clone()
        for name, p in models["unet"].named_parameters() if p.requires_grad
    }
    torch.save(cross_attn_state, ckpt_dir / "unet_cross_attn.pt")
    torch.save(models["projector"].state_dict(), ckpt_dir / "projector.pt")
    torch.save(models["aligner"].state_dict(),   ckpt_dir / "aligner.pt")

    torch.save({
        "step": step,
        "optimizer": optimizer.state_dict(),
        "args": vars(args),
    }, ckpt_dir / "trainer_state.pt")

    latest = out_dir / "latest"
    if latest.exists() or latest.is_symlink():
        latest.unlink()
    latest.symlink_to(ckpt_dir.name, target_is_directory=True)
    print(f"  [ckpt] saved → {ckpt_dir}")


def load_checkpoint(ckpt_dir: Path, models, optimizer, device):
    sd = torch.load(ckpt_dir / "unet_cross_attn.pt", map_location=device, weights_only=True)
    own = dict(models["unet"].named_parameters())
    for name, val in sd.items():
        if name in own:
            own[name].data.copy_(val.to(own[name].device, dtype=own[name].dtype))

    proj_sd = torch.load(ckpt_dir / "projector.pt", map_location=device, weights_only=True)
    models["projector"].load_state_dict(proj_sd)

    align_sd = torch.load(ckpt_dir / "aligner.pt", map_location=device, weights_only=True)
    models["aligner"].load_state_dict(align_sd)

    state = torch.load(ckpt_dir / "trainer_state.pt", map_location=device, weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    print(f"  [resume] from step {state['step']}")
    return state["step"]

# Training loop

def train(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] device = {device}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Load dataset and batch loader
    dataset = ImgCondAlignDataset(
        args.manifest_dir,
        image_size=args.image_size,
        epoch_length=10**9,
        seed=args.seed,
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn,
        pin_memory=True, drop_last=True,
    )

    models = build_models(args, device)

    # Optimizer with separate LR groups
    proj_params  = list(models["projector"].parameters())
    align_params = list(models["aligner"].parameters())
    xattn_params = [p for p in models["unet"].parameters() if p.requires_grad]

    param_groups = [
        {"params": proj_params,  "lr": args.lr_projector},
        {"params": align_params, "lr": args.lr_aligner},
        {"params": xattn_params, "lr": args.lr_xattn},
    ]
    print(f"[train] LR proj={args.lr_projector}  align={args.lr_aligner}  "
          f"xattn={args.lr_xattn}  align_weight={args.align_weight}")

    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(param_groups)
        opt_name = "AdamW8bit"
    except (ImportError, RuntimeError):
        optimizer = torch.optim.AdamW(param_groups)
        opt_name = "AdamW"
    print(f"[train] optimizer: {opt_name}")

    scaler = torch.amp.GradScaler("cuda")

    start_step = 0
    if args.resume:
        latest = out_dir / "latest"
        if latest.exists():
            start_step = load_checkpoint(latest.resolve(), models, optimizer, device)
        else:
            print(f"[train] --resume but no latest at {latest}; starting fresh")

    log_path = out_dir / "train_log.jsonl"
    pbar = tqdm(total=args.max_steps, initial=start_step, desc="train")

    models["unet"].train()
    models["projector"].train()
    models["aligner"].train()

    step = start_step
    diff_ema  = None
    align_ema = None
    t_last_log = time.time()
    all_trainable = proj_params + align_params + xattn_params

    try:
        while step < args.max_steps:
            for batch in loader:
                if step >= args.max_steps:
                    break

                pixel_values    = batch["pixel_values"].to(device, non_blocking=True)
                magface_emb     = batch["magface_emb"].to(device, non_blocking=True)
                clip_image_emb  = batch["clip_image_emb"].to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=torch.float16):
                    projected = models["projector"](magface_emb)  # (B, 16, 768)

                cond = projected.to(torch.float16)

                # VAE-encode pixel target
                with torch.no_grad():
                    pixels_fp16 = pixel_values.to(torch.float16)
                    latents = models["vae"].encode(pixels_fp16).latent_dist.sample()
                    latents = latents * models["vae"].config.scaling_factor

                # Forward diffusion
                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                timesteps = torch.randint(
                    0, models["noise_scheduler"].config.num_train_timesteps,
                    (bsz,), device=device,
                ).long()
                noisy_latents = models["noise_scheduler"].add_noise(latents, noise, timesteps)

                # UNet noise prediction
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    noise_pred = models["unet"](
                        noisy_latents, timesteps, encoder_hidden_states=cond,
                    ).sample
                    diff_loss = F.mse_loss(noise_pred.float(), noise.float())

                # Alignment loss
                aligned_f32 = aligned.float()
                clip_f32    = clip_image_emb.float()
                aligned_n = F.normalize(aligned_f32, dim=-1)
                clip_n    = F.normalize(clip_f32, dim=-1)
                cos_sim = (aligned_n * clip_n).sum(dim=-1)               # (B,)
                align_loss = (1.0 - cos_sim).mean()

                # Total loss
                loss = diff_loss

                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(all_trainable, args.grad_clip)
                scaler.step(optimizer)
                scaler.update()

                d, a = diff_loss.item(), align_loss.item()
                diff_ema  = d if diff_ema  is None else 0.98 * diff_ema  + 0.02 * d
                align_ema = a if align_ema is None else 0.98 * align_ema + 0.02 * a

                step += 1
                pbar.update(1)
                pbar.set_postfix(
                    diff=f"{diff_ema:.4f}",
                    align=f"{align_ema:.4f}",
                    cos=f"{(1-align_ema):.3f}",
                )

                if step % args.log_every == 0:
                    now = time.time()
                    sps = args.log_every / (now - t_last_log)
                    t_last_log = now
                    log_entry = {
                        "step":      step,
                        "diff_loss": d,
                        "align_loss": a,
                        "cos_sim":   1 - a,
                        "diff_ema":  diff_ema,
                        "align_ema": align_ema,
                        "steps_per_sec": sps,
                    }
                    with open(log_path, "a") as f:
                        f.write(json.dumps(log_entry) + "\n")

                if step % args.save_every == 0 or step == args.max_steps:
                    save_checkpoint(out_dir, step, models, optimizer, args)

    except KeyboardInterrupt:
        print("\n[train] interrupted; saving final checkpoint...")
        save_checkpoint(out_dir, step, models, optimizer, args)

    pbar.close()
    print(f"[train] done at step {step}.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest_dir", required=True)
    p.add_argument("--image_size", type=int, default=512)

    p.add_argument("--out_dir", required=True)
    p.add_argument("--resume", action="store_true")

    p.add_argument("--base_unet", default="sauchix/SD1.5_FFT")

    p.add_argument("--max_steps", type=int, default=30000)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr_projector", type=float, default=1e-4)
    p.add_argument("--lr_aligner",   type=float, default=1e-4)
    p.add_argument("--lr_xattn",     type=float, default=2e-5)
    p.add_argument("--grad_clip",    type=float, default=1.0)
    p.add_argument("--num_workers",  type=int, default=2)
    p.add_argument("--seed",         type=int, default=42)

    # Loss weighting
    p.add_argument("--align_weight", type=float, default=0.1)

    p.add_argument("--log_every",  type=int, default=50)
    p.add_argument("--save_every", type=int, default=2000)

    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    train(args)


if __name__ == "__main__":
    main()

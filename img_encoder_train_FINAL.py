"""
This is the final code version of our working Mag Face Image encoder, which produced the results we shown in the final report
Previously we encounted a problem where the MagFace tokens being pulled toward CLIP-I, erasing identity-discriminative information
The resulting generation images did not preserve detailed identity features.

We fixed it with a alignment side head to prevent the MagFace collapse, and started generating good results.
We also decided to use 16 MagFace tokens and 4 CLIP-I tokens from CLS.

Image-conditioned identity training — dual-stream, alignment as SIDE TASK,
CFG dropout, augmentation-based view-pair training.

Key fixes vs the previous version (which wasn't preserving identity):

  (1) Alignment loss is now a SIDE TASK, not a path constraint.
      A separate `align_head` projects the MagFace tokens to CLIP space ONLY
      for computing the alignment loss. The UNet conditioning path is NOT
      pulled toward CLIP space — identity stays intact end-to-end.
      Previously the aligner output fed both the UNet AND the loss, so
      identity was being trained away.

  (2) Pseudo view-pair training via augmentation.
      The supervisory image is augmented (h-flip, colour jitter, slight
      crop). MagFace + CLIP embeddings are loaded from the CLEAN original
      (precomputed offline). The model is forced to learn identity-from-
      embedding rather than pixel reconstruction.

  (3) Independent-head CLIPTokenizer (matches MagFaceProjector structure).
      Previous version had a single shared bottleneck that tended to
      collapse all tokens to the same vector.


Frozen: VAE, UNet self-attn / FFN / ResNet / conv, MagFace, CLIP image encoder.
Trainable: UNet cross-attn (attn2), MagFaceProjector, MLPAligner, AlignHead,
           CLIPTokenizer, null_magface, null_clip.

Usage:
    python train_imgcond_align_dualstream.py \\
        --manifest_dir ./celebahq512_full \\
        --out_dir ./run01 \\
        --max_steps 30000 \\
        --batch_size 8 \\
        --base_unet sauchix/SD1.5_FFT \\
        --align_weight 0.02 \\
        --cfg_dropout 0.1 \\
        --n_magface_tokens 16 \\
        --n_clip_tokens 4
"""

import argparse
import json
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


# ──────────────────────────────────────────────────────────────────────────────
# Models
# ──────────────────────────────────────────────────────────────────────────────

class MagFaceProjector(nn.Module):
    """MagFace 512-d → (n_tokens, 768). Deeper independent heads with residual.
    I tried a deeper head to see if it improve the loss and cosine similarity, but I dont think it did much

    Structure per head (depth 3, with residuals):
      512 → LayerNorm → Linear→512 → GELU         (pre-expansion refinement)
            + residual from input
      → Linear→768 → GELU                          (expansion + nonlinearity)
      → Linear→768 → LayerNorm                     (final shaping)
            + residual from expansion output
    """
    def __init__(self, in_dim=512, out_dim=768, n_tokens=16):
        super().__init__()
        self.n_tokens = n_tokens
        self.in_norm = nn.LayerNorm(in_dim)

        self.heads = nn.ModuleList()
        for _ in range(n_tokens):
            head = nn.ModuleDict({
                "refine":  nn.Sequential(
                    nn.Linear(in_dim, in_dim),
                    nn.GELU(),
                    nn.LayerNorm(in_dim),
                ),
                "expand":  nn.Linear(in_dim, out_dim),
                "post":    nn.Sequential(
                    nn.GELU(),
                    nn.Linear(out_dim, out_dim),
                    nn.LayerNorm(out_dim),
                ),
            })
            self.heads.append(head)

    def forward(self, x):  # (B, 512) → (B, n_tokens, 768)
        x = self.in_norm(x)
        tokens = []
        for head in self.heads:
            # Refine in input space with residual
            refined = head["refine"](x) + x         # (B, 512)
            # Expand to output dim
            expanded = head["expand"](refined)       # (B, 768)
            # Post-process with residual around the nonlinear refinement
            out = head["post"](expanded) + expanded  # (B, 768)
            tokens.append(out)
        return torch.stack(tokens, dim=1)            # (B, n_tokens, 768)


class MLPAligner(nn.Module):
    """Per-token refinement, identity-preserving.

    NOTE: This is no longer constrained by the alignment loss. It just gives
    the projector output one more transform before it hits the UNet. The
    alignment loss is computed on a SEPARATE head (`AlignHead`).
    """
    def __init__(self, dim=768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
        )

    def forward(self, x):  # (B, n_tokens, 768) → (B, n_tokens, 768)
        return self.net(x)


class AlignHead(nn.Module):
    """Side head: pool MagFace tokens, project to 768-d CLIP space.
    A key difference from my previous version, prevent the MagFace being corrupted.

    Used ONLY for computing the alignment loss. Its output does NOT feed the
    UNet. This decouples 'learn to align with CLIP' from 'learn to generate
    faithful identity tokens', so the alignment loss can't corrupt the
    conditioning path.
    """
    def __init__(self, dim=768):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def forward(self, tokens):  # (B, n_tokens, 768) → (B, 768)
        pooled = tokens.mean(dim=1)
        return self.net(pooled)


class CLIPTokenizer(nn.Module):
    """CLIP-I CLS 768-d → (n_tokens, 768). Independent head per token.
    I needed to project the CLIP-I CLS to 4 tokens so i built another projector for CLIP-I

    Same structure as MagFaceProjector to avoid the shared-bottleneck collapse
    of the previous version.
    """
    def __init__(self, dim=768, n_tokens=4):
        super().__init__()
        self.n_tokens = n_tokens
        self.norm = nn.LayerNorm(dim)
        self.token_projections = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, dim),
                nn.GELU(),
                nn.Linear(dim, dim),
                nn.LayerNorm(dim),
            )
            for _ in range(n_tokens)
        ])

    def forward(self, x):  # (B, 768) → (B, n_tokens, 768)
        x = self.norm(x)
        return torch.stack([proj(x) for proj in self.token_projections], dim=1)


# ──────────────────────────────────────────────────────────────────────────────
# Dataset (with augmentation; embeddings come from clean image)
# ──────────────────────────────────────────────────────────────────────────────

class ImgCondAlignDataset(Dataset):
    """Yields (augmented_image, magface_emb_from_clean, clip_emb_from_clean).

    Embeddings are precomputed offline on the un-augmented original. The
    pixel target IS augmented (h-flip + colour jitter + slight crop), so the
    model is forced to learn identity-from-embedding rather than memorising
    the conditioning-to-target pixel mapping.
    """
    def __init__(self, manifest_dir, image_size=512, epoch_length=10**9,
                 seed=42, augment=True):
        manifest_dir = Path(manifest_dir)
        with open(manifest_dir / "manifest.json") as f:
            manifest = json.load(f)
        self.entries = manifest["entries"]

        self.magface = np.load(manifest_dir / "magface_embeddings.npz")["embeddings"]
        self.clip_i  = np.load(manifest_dir / "clip_image_embeddings.npz")["embeddings"]
        assert len(self.magface) == len(self.entries) == len(self.clip_i)
        print(f"[dataset] {len(self.entries)} images, "
              f"MagFace={self.magface.shape}, CLIP-I={self.clip_i.shape}, augment={augment}")

        self.image_size   = image_size
        self.epoch_length = epoch_length
        self.rng          = np.random.default_rng(seed)
        self.augment      = augment

        # Slight crop: resize to 1.05× then random-crop back. Keeps the face
        # well within frame while introducing positional jitter.
        crop_resize = int(round(image_size * 1.05))

        if augment:
            self.tf = transforms.Compose([
                transforms.Resize(crop_resize,
                                  interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.RandomCrop(image_size),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.1, contrast=0.1,
                                       saturation=0.1, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize([0.5]*3, [0.5]*3),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize(image_size,
                                  interpolation=transforms.InterpolationMode.BILINEAR),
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
        pixel_values = self.tf(pil)
        return {
            "pixel_values":   pixel_values,
            "magface_emb":    torch.from_numpy(self.magface[idx]).float(),
            "clip_image_emb": torch.from_numpy(self.clip_i[idx]).float(),
        }


def collate_fn(batch):
    return {
        "pixel_values":   torch.stack([b["pixel_values"]   for b in batch]),
        "magface_emb":    torch.stack([b["magface_emb"]    for b in batch]),
        "clip_image_emb": torch.stack([b["clip_image_emb"] for b in batch]),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Build models
# ──────────────────────────────────────────────────────────────────────────────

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

    print(f"[build] projector (MagFace 512 → {args.n_magface_tokens} × 768)")
    projector = MagFaceProjector(
        in_dim=512, out_dim=768, n_tokens=args.n_magface_tokens
    ).to(device)
    n_proj = sum(p.numel() for p in projector.parameters())
    print(f"  projector params: {n_proj:,}")

    print("[build] MLP aligner (per-token 768 → 768, NOT loss-constrained)")
    aligner = MLPAligner(dim=768).to(device)
    n_align = sum(p.numel() for p in aligner.parameters())
    print(f"  aligner params: {n_align:,}")

    print("[build] align head (side task only; feeds align loss, not UNet)")
    align_head = AlignHead(dim=768).to(device)
    n_head = sum(p.numel() for p in align_head.parameters())
    print(f"  align head params: {n_head:,}")

    print(f"[build] CLIP tokenizer (768 → {args.n_clip_tokens} × 768)")
    clip_tokenizer = CLIPTokenizer(
        dim=768, n_tokens=args.n_clip_tokens
    ).to(device)
    n_clip = sum(p.numel() for p in clip_tokenizer.parameters())
    print(f"  clip tokenizer params: {n_clip:,}")

    # Learnable null embeddings for CFG. One null token sequence per stream,
    # expanded to the right token count at runtime.
    null_magface = nn.Parameter(
        torch.randn(1, args.n_magface_tokens, 768, device=device) * 0.02
    )
    null_clip = nn.Parameter(
        torch.randn(1, args.n_clip_tokens, 768, device=device) * 0.02
    )
    print(f"  null embeddings: magface {tuple(null_magface.shape)}, "
          f"clip {tuple(null_clip.shape)}")

    total_trainable = n_train + n_proj + n_align + n_head + n_clip + null_magface.numel() + null_clip.numel()
    print(f"[build] TOTAL trainable: {total_trainable:,}")

    return {
        "vae":             vae,
        "noise_scheduler": noise_scheduler,
        "unet":            unet,
        "projector":       projector,
        "aligner":         aligner,
        "align_head":      align_head,
        "clip_tokenizer":  clip_tokenizer,
        "null_magface":    null_magface,
        "null_clip":       null_clip,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Save / load checkpoints
# ──────────────────────────────────────────────────────────────────────────────

def save_checkpoint(out_dir: Path, step: int, models, optimizer, args):
    ckpt_dir = out_dir / f"step_{step:07d}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cross_attn_state = {
        name: p.detach().cpu().clone()
        for name, p in models["unet"].named_parameters() if p.requires_grad
    }
    torch.save(cross_attn_state, ckpt_dir / "unet_cross_attn.pt")
    torch.save(models["projector"].state_dict(),      ckpt_dir / "projector.pt")
    torch.save(models["aligner"].state_dict(),        ckpt_dir / "aligner.pt")
    torch.save(models["align_head"].state_dict(),     ckpt_dir / "align_head.pt")
    torch.save(models["clip_tokenizer"].state_dict(), ckpt_dir / "clip_tokenizer.pt")
    torch.save({
        "null_magface": models["null_magface"].detach().cpu(),
        "null_clip":    models["null_clip"].detach().cpu(),
    }, ckpt_dir / "null_embeddings.pt")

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

    models["projector"].load_state_dict(
        torch.load(ckpt_dir / "projector.pt", map_location=device, weights_only=True))
    models["aligner"].load_state_dict(
        torch.load(ckpt_dir / "aligner.pt", map_location=device, weights_only=True))
    models["align_head"].load_state_dict(
        torch.load(ckpt_dir / "align_head.pt", map_location=device, weights_only=True))
    models["clip_tokenizer"].load_state_dict(
        torch.load(ckpt_dir / "clip_tokenizer.pt", map_location=device, weights_only=True))

    nulls = torch.load(ckpt_dir / "null_embeddings.pt", map_location=device, weights_only=True)
    models["null_magface"].data.copy_(nulls["null_magface"].to(device))
    models["null_clip"].data.copy_(nulls["null_clip"].to(device))

    state = torch.load(ckpt_dir / "trainer_state.pt", map_location=device, weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    print(f"  [resume] from step {state['step']}")
    return state["step"]


# ──────────────────────────────────────────────────────────────────────────────
# Training loop
# ──────────────────────────────────────────────────────────────────────────────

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

    dataset = ImgCondAlignDataset(
        args.manifest_dir,
        image_size=args.image_size,
        epoch_length=10**9,
        seed=args.seed,
        augment=not args.no_augment,
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn,
        pin_memory=True, drop_last=True,
    )

    models = build_models(args, device)

    proj_params  = list(models["projector"].parameters())
    align_params = list(models["aligner"].parameters())
    head_params  = list(models["align_head"].parameters())
    clip_params  = list(models["clip_tokenizer"].parameters())
    null_params  = [models["null_magface"], models["null_clip"]]
    xattn_params = [p for p in models["unet"].parameters() if p.requires_grad]

    param_groups = [
        {"params": proj_params,  "lr": args.lr_projector},
        {"params": align_params, "lr": args.lr_aligner},
        {"params": head_params,  "lr": args.lr_aligner},   # same LR as aligner
        {"params": clip_params,  "lr": args.lr_clip},
        {"params": null_params,  "lr": args.lr_projector}, # small, easy to learn
        {"params": xattn_params, "lr": args.lr_xattn},
    ]
    print(f"[train] LR proj={args.lr_projector}  align={args.lr_aligner}  "
          f"clip={args.lr_clip}  xattn={args.lr_xattn}")
    print(f"[train] align_weight={args.align_weight}  cfg_dropout={args.cfg_dropout}")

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
    models["align_head"].train()
    models["clip_tokenizer"].train()

    step = start_step
    diff_ema  = None
    align_ema = None
    t_last_log = time.time()
    all_trainable = (proj_params + align_params + head_params +
                     clip_params + null_params + xattn_params)

    try:
        while step < args.max_steps:
            for batch in loader:
                if step >= args.max_steps:
                    break

                pixel_values   = batch["pixel_values"].to(device, non_blocking=True)
                magface_emb    = batch["magface_emb"].to(device, non_blocking=True)
                clip_image_emb = batch["clip_image_emb"].to(device, non_blocking=True)
                bsz = pixel_values.shape[0]

                # Run projector/aligner/tokenizer in fp32 — they're small and
                # fp16 here causes precision issues with the 512→768 expansion.
                # 1. MagFace stream
                projected = models["projector"](magface_emb)         # (B, n_mf, 768)
                aligned   = models["aligner"](projected)             # (B, n_mf, 768)

                # 2. CLIP stream
                clip_tokens = models["clip_tokenizer"](clip_image_emb)  # (B, n_clip, 768)

                # 3. CFG dropout — independently drop each stream and replace
                # with the learnable null embedding.
                if args.cfg_dropout > 0:
                    drop_mf   = (torch.rand(bsz, device=device) < args.cfg_dropout).view(bsz, 1, 1).float()
                    drop_clip = (torch.rand(bsz, device=device) < args.cfg_dropout).view(bsz, 1, 1).float()
                    aligned     = (1 - drop_mf)   * aligned     + drop_mf   * models["null_magface"].expand(bsz, -1, -1)
                    clip_tokens = (1 - drop_clip) * clip_tokens + drop_clip * models["null_clip"].expand(bsz, -1, -1)

                # 4. Side-task alignment loss — uses align_head on a COPY of
                # the aligned tokens. Gradients flow back to projector +
                # aligner + align_head, but NOT through the UNet conditioning.
                # This regularises the identity tokens to live in a
                # CLIP-compatible neighbourhood without dictating their
                # exact direction.
                aligned_for_loss = models["align_head"](aligned)              # (B, 768)
                aligned_n = F.normalize(aligned_for_loss.float(), dim=-1)
                clip_n    = F.normalize(clip_image_emb.float(),  dim=-1)
                cos_sim   = (aligned_n * clip_n).sum(dim=-1)
                align_loss = (1.0 - cos_sim).mean()

                # 5. Concat streams for UNet
                cond = torch.cat([aligned, clip_tokens], dim=1).to(torch.float16)

                # Diagnostics every 200 steps
                if step % 200 == 0:
                    with torch.no_grad():
                        mf_norm   = aligned.float().norm(dim=-1).mean().item()
                        clip_norm = clip_tokens.float().norm(dim=-1).mean().item()
                        mf_div = F.cosine_similarity(
                            aligned[:, 0].float(), aligned[:, 1].float(), dim=-1
                        ).mean().item() if aligned.shape[1] >= 2 else 1.0
                        clip_div = F.cosine_similarity(
                            clip_tokens[:, 0].float(), clip_tokens[:, 1].float(), dim=-1
                        ).mean().item() if clip_tokens.shape[1] >= 2 else 1.0
                        print(f"\n  [diag step {step}] "
                              f"||mf||={mf_norm:.2f}  ||clip||={clip_norm:.2f}  "
                              f"mf_div={mf_div:.3f}  clip_div={clip_div:.3f}  "
                              f"align_cos={cos_sim.mean().item():.3f}")

                # 6. VAE-encode pixel target (augmented)
                with torch.no_grad():
                    latents = models["vae"].encode(
                        pixel_values.to(torch.float16)
                    ).latent_dist.sample()
                    latents = latents * models["vae"].config.scaling_factor

                # 7. Forward diffusion
                noise = torch.randn_like(latents)
                timesteps = torch.randint(
                    0, models["noise_scheduler"].config.num_train_timesteps,
                    (bsz,), device=device,
                ).long()
                noisy_latents = models["noise_scheduler"].add_noise(latents, noise, timesteps)

                # 8. UNet noise prediction (fp16 autocast for the UNet only)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    noise_pred = models["unet"](
                        noisy_latents, timesteps, encoder_hidden_states=cond,
                    ).sample
                    diff_loss = F.mse_loss(noise_pred.float(), noise.float())

                # 9. Total loss
                loss = diff_loss + args.align_weight * align_loss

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
                    with open(log_path, "a") as f:
                        f.write(json.dumps({
                            "step": step,
                            "diff_loss": d,
                            "align_loss": a,
                            "cos_sim": 1 - a,
                            "diff_ema": diff_ema,
                            "align_ema": align_ema,
                            "steps_per_sec": sps,
                        }) + "\n")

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
    p.add_argument("--image_size",   type=int, default=512)

    p.add_argument("--out_dir", required=True)
    p.add_argument("--resume",  action="store_true")

    p.add_argument("--base_unet", default="sauchix/SD1.5_FFT")

    p.add_argument("--n_magface_tokens", type=int, default=16)
    p.add_argument("--n_clip_tokens",    type=int, default=4)

    p.add_argument("--max_steps",    type=int,   default=30000)
    p.add_argument("--batch_size",   type=int,   default=8)
    p.add_argument("--lr_projector", type=float, default=5e-5)
    p.add_argument("--lr_aligner",   type=float, default=5e-5)
    p.add_argument("--lr_clip",      type=float, default=5e-5)
    p.add_argument("--lr_xattn",     type=float, default=3e-5)
    p.add_argument("--grad_clip",    type=float, default=1.0)
    p.add_argument("--num_workers",  type=int,   default=2)
    p.add_argument("--seed",         type=int,   default=42)

    # Loss weighting — alignment as a regulariser, kept small
    p.add_argument("--align_weight", type=float, default=0.05)

    # CFG — drop each stream independently with this prob
    p.add_argument("--cfg_dropout", type=float, default=0.1)

    # Disable target augmentation if you want to debug pure reconstruction
    p.add_argument("--no_augment", action="store_true")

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
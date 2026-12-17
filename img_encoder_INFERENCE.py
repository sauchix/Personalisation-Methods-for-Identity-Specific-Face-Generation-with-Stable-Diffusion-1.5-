"""
Inference + identity-preservation evaluation for image-conditioned SD training.

For each saved checkpoint, generates N samples from a reference image using
the trained adapters and CFG, saves a grid, and reports the MagFace cosine
similarity between reference and generated faces. This is the actual signal
for whether identity is being preserved — much better than training-loss curves.

Usage:
    # Single checkpoint, one reference
    python eval_imgcond.py \\
        --ckpt_dir ./run01/step_0010000 \\
        --reference ./refs/photo1.jpg \\
        --out_dir ./eval_out \\
        --n_samples 4 \\
        --guidance 5.0

    # Sweep all checkpoints in a run (for tracking over training)
    python eval_imgcond.py \\
        --run_dir ./run01 \\
        --reference ./refs/photo1.jpg \\
        --out_dir ./eval_out \\
        --n_samples 4 \\
        --guidance 5.0
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from diffusers.models.attention_processor import AttnProcessor2_0
from transformers import CLIPProcessor, CLIPVisionModelWithProjection

from magface_setup import FaceEncoder
from train_imgcond import SD_MODEL_ID, load_base_unet
from train_imgcond_align_dualstream import (
    MagFaceProjector, MLPAligner, AlignHead, CLIPTokenizer,
)


CLIP_MODEL_NAME = "openai/clip-vit-large-patch14"


# ──────────────────────────────────────────────────────────────────────────────
# Checkpoint loading
# ──────────────────────────────────────────────────────────────────────────────

def load_checkpoint_for_inference(ckpt_dir: Path, device, args_from_train):
    """Build all the trained modules and load weights from a step_NNNNNNN dir."""
    n_mf   = args_from_train["n_magface_tokens"]
    n_clip = args_from_train["n_clip_tokens"]

    print(f"[load] {ckpt_dir}  (n_mf={n_mf}, n_clip={n_clip})")

    # UNet (base + trained cross-attn weights overlaid)
    unet = load_base_unet(args_from_train["base_unet"], device)
    unet.set_attn_processor(AttnProcessor2_0())
    xattn_state = torch.load(ckpt_dir / "unet_cross_attn.pt",
                             map_location=device, weights_only=True)
    own = dict(unet.named_parameters())
    for name, val in xattn_state.items():
        if name in own:
            own[name].data.copy_(val.to(own[name].device, dtype=own[name].dtype))
    unet = unet.to(device=device, dtype=torch.float16).eval()

    # Adapters
    projector = MagFaceProjector(in_dim=512, out_dim=768, n_tokens=n_mf).to(device).eval()
    projector.load_state_dict(torch.load(ckpt_dir / "projector.pt",
                                         map_location=device, weights_only=True))

    aligner = MLPAligner(dim=768).to(device).eval()
    aligner.load_state_dict(torch.load(ckpt_dir / "aligner.pt",
                                       map_location=device, weights_only=True))

    align_head = AlignHead(dim=768).to(device).eval()  # not used at inference, but loaded for completeness
    align_head.load_state_dict(torch.load(ckpt_dir / "align_head.pt",
                                          map_location=device, weights_only=True))

    clip_tokenizer = CLIPTokenizer(dim=768, n_tokens=n_clip).to(device).eval()
    clip_tokenizer.load_state_dict(torch.load(ckpt_dir / "clip_tokenizer.pt",
                                              map_location=device, weights_only=True))

    nulls = torch.load(ckpt_dir / "null_embeddings.pt",
                       map_location=device, weights_only=True)
    null_magface = nulls["null_magface"].to(device)
    null_clip    = nulls["null_clip"].to(device)

    return {
        "unet":           unet,
        "projector":      projector,
        "aligner":        aligner,
        "clip_tokenizer": clip_tokenizer,
        "null_magface":   null_magface,
        "null_clip":      null_clip,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Sampling
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def sample(modules, vae, scheduler, face_enc, clip_model, clip_proc,
           reference_pil, n_samples, guidance, num_steps, image_size, device,
           seed=None):
    """Generate `n_samples` images conditioned on the reference."""
    if seed is not None:
        torch.manual_seed(seed)

    # Embed the reference image
    magface_emb = face_enc.encode_pil(reference_pil)                  # (1, 512)
    clip_in = clip_proc(images=[reference_pil], return_tensors="pt").to(device)
    clip_emb = clip_model(**clip_in).image_embeds                     # (1, 768)

    # Repeat for batch
    magface_emb = magface_emb.expand(n_samples, -1).float()
    clip_emb    = clip_emb.expand(n_samples, -1).float()

    # Build conditioning
    projected = modules["projector"](magface_emb)                     # (B, n_mf, 768)
    aligned   = modules["aligner"](projected)                         # (B, n_mf, 768)
    clip_tok  = modules["clip_tokenizer"](clip_emb)                   # (B, n_clip, 768)
    cond_real = torch.cat([aligned, clip_tok], dim=1)                 # (B, T, 768)

    # Unconditional: replace both streams with their null embeddings
    null_mf   = modules["null_magface"].expand(n_samples, -1, -1)
    null_clip = modules["null_clip"].expand(n_samples, -1, -1)
    cond_null = torch.cat([null_mf, null_clip], dim=1)

    # Stack for CFG (one UNet call instead of two)
    cond_batch = torch.cat([cond_null, cond_real], dim=0).to(torch.float16)

    # Sample
    scheduler.set_timesteps(num_steps, device=device)
    latents = torch.randn(
        (n_samples, 4, image_size // 8, image_size // 8),
        device=device, dtype=torch.float16,
    ) * scheduler.init_noise_sigma

    for t in tqdm(scheduler.timesteps, desc="sample", leave=False):
        latent_in = torch.cat([latents, latents], dim=0)
        latent_in = scheduler.scale_model_input(latent_in, t)
        noise_pred = modules["unet"](
            latent_in, t, encoder_hidden_states=cond_batch,
        ).sample
        noise_uncond, noise_cond = noise_pred.chunk(2)
        noise_pred = noise_uncond + guidance * (noise_cond - noise_uncond)
        latents = scheduler.step(noise_pred, t, latents).prev_sample

    # Decode
    latents = latents / vae.config.scaling_factor
    images = vae.decode(latents.to(vae.dtype)).sample
    images = (images.float().clamp(-1, 1) + 1) / 2
    images = (images * 255).byte().permute(0, 2, 3, 1).cpu().numpy()
    return [Image.fromarray(im) for im in images]


# ──────────────────────────────────────────────────────────────────────────────
# Identity similarity
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def identity_similarity(reference_pil, generated_pils, face_enc):
    """MagFace cosine similarity: reference vs each generated image."""
    ref_emb = face_enc.encode_pil(reference_pil)                      # (1, 512)
    ref_n   = F.normalize(ref_emb.float(), dim=-1)
    sims = []
    for g in generated_pils:
        try:
            g_emb = face_enc.encode_pil(g)
            g_n = F.normalize(g_emb.float(), dim=-1)
            sims.append((ref_n * g_n).sum(dim=-1).item())
        except Exception as e:
            # If MagFace can't find a face in the generation, that's a strong
            # negative signal on its own.
            print(f"  [warn] MagFace failed on a generation: {e}")
            sims.append(float("nan"))
    return sims


# ──────────────────────────────────────────────────────────────────────────────
# Grid
# ──────────────────────────────────────────────────────────────────────────────

def make_grid(reference, generations, save_path, label=""):
    """[reference | gen1 | gen2 | ... | genN] horizontal strip."""
    n = len(generations)
    w, h = reference.size
    grid = Image.new("RGB", (w * (n + 1), h), color=(0, 0, 0))
    grid.paste(reference, (0, 0))
    for i, g in enumerate(generations):
        gr = g.resize((w, h), Image.LANCZOS)
        grid.paste(gr, (w * (i + 1), 0))
    grid.save(save_path, quality=95)
    if label:
        print(f"  [grid] {label}: {save_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def step_from_dirname(name: str) -> int:
    m = re.match(r"step_(\d+)$", name)
    return int(m.group(1)) if m else -1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_dir",  help="Single checkpoint dir (step_NNNNNNN)")
    p.add_argument("--run_dir",   help="Run dir containing many step_* dirs (sweep mode)")
    p.add_argument("--reference", required=True, help="Path to reference image")
    p.add_argument("--out_dir",   required=True)
    p.add_argument("--n_samples", type=int, default=4)
    p.add_argument("--guidance",  type=float, default=5.0)
    p.add_argument("--num_steps", type=int, default=30)
    p.add_argument("--image_size", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--magface_ckpt", default="./magface_iresnet100.pth")
    args = p.parse_args()

    if not (args.ckpt_dir or args.run_dir):
        raise SystemExit("Pass --ckpt_dir or --run_dir")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve checkpoints to evaluate
    if args.run_dir:
        run_dir = Path(args.run_dir)
        ckpts = sorted(
            [d for d in run_dir.iterdir() if d.is_dir() and d.name.startswith("step_")],
            key=lambda d: step_from_dirname(d.name),
        )
        print(f"[main] sweeping {len(ckpts)} checkpoints in {run_dir}")
    else:
        ckpts = [Path(args.ckpt_dir)]

    # Load shared resources (VAE, face enc, CLIP, scheduler) once
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[main] loading shared models (VAE, MagFace, CLIP)...")
    vae = AutoencoderKL.from_pretrained(
        SD_MODEL_ID, subfolder="vae", torch_dtype=torch.float16,
    ).to(device).eval()
    face_enc = FaceEncoder(args.magface_ckpt, device=str(device))
    clip_model = CLIPVisionModelWithProjection.from_pretrained(
        CLIP_MODEL_NAME,
    ).to(device).eval()
    clip_proc = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
    scheduler = DDIMScheduler.from_pretrained(SD_MODEL_ID, subfolder="scheduler")

    reference_pil = Image.open(args.reference).convert("RGB")
    # Reference for display: use the same size as outputs for clean grids
    reference_pil_display = reference_pil.resize(
        (args.image_size, args.image_size), Image.LANCZOS,
    )

    # Each run/ckpt may have different n_tokens; pull from training config.
    # Try ckpt_dir/../config.json, then ckpt_dir/trainer_state.pt → args.
    def resolve_train_args(ckpt: Path):
        cfg = ckpt.parent / "config.json"
        if cfg.exists():
            return json.loads(cfg.read_text())
        state = torch.load(ckpt / "trainer_state.pt", map_location="cpu", weights_only=False)
        return state["args"]

    summary = []
    for ckpt in ckpts:
        step = step_from_dirname(ckpt.name)
        train_args = resolve_train_args(ckpt)
        modules = load_checkpoint_for_inference(ckpt, device, train_args)

        gens = sample(
            modules, vae, scheduler, face_enc, clip_model, clip_proc,
            reference_pil, args.n_samples, args.guidance,
            args.num_steps, args.image_size, device, seed=args.seed,
        )

        sims = identity_similarity(reference_pil_display, gens, face_enc)
        mean_sim = np.nanmean(sims) if sims else float("nan")

        grid_path = out_dir / f"step_{step:07d}_g{args.guidance}.jpg"
        make_grid(
            reference_pil_display, gens, grid_path,
            label=f"step {step}  mean_id_sim={mean_sim:.3f}",
        )

        print(f"  [eval] step {step}: per-sample MagFace sim = "
              f"{['%.3f' % s for s in sims]}  mean={mean_sim:.3f}")
        summary.append({
            "step": step,
            "sims": sims,
            "mean": float(mean_sim),
            "guidance": args.guidance,
        })

        # Free memory between checkpoints
        del modules
        torch.cuda.empty_cache()

    # Write summary
    summary_path = out_dir / "eval_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[done] summary written to {summary_path}")
    print("Identity-similarity over training:")
    for s in summary:
        bar = "█" * int(max(0, s["mean"]) * 40)
        print(f"  step {s['step']:>7d}  {s['mean']:.3f}  {bar}")


if __name__ == "__main__":
    main()
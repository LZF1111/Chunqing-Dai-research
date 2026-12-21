"""Single-card RTX 5090 (32 GB GDDR7) PyTorch CLI training, curriculum rollout fine-tuning,
overlapping-tile seamless inference, and hardware benchmark engine for STRATA-Lite QPF.

Supports:
- ``--mode budget``: Pure Python/NumPy VRAM & throughput audit (runs anywhere without GPU/PyTorch).
- ``--mode train``: Single-step local 128x128 tile training with convective extreme oversampling
  and MultiScaleFairCRPSLoss (or ResidualFlowMatchingWrapper via ``--head rfm``).
- ``--mode rollout_finetune``: STRATA 1 -> 3 -> 6 step curriculum autoregressive rollout fine-tuning
  to suppress patch-scale aliasing and rollout drift.
- ``--mode infer``: Full-domain 25% overlapping-tile raised-cosine seamless inference with
  continuous-coordinate FGN functional noise coherence.
- ``--mode benchmark``: Micro-benchmark measuring real CUDA peak VRAM, step latency, and BF16/FP8 MFU.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from strata_qpf.model_5090 import (
    MultiScaleFairCRPSLoss,
    ResidualFlowMatchingWrapper,
    Strata5090Config,
    StrataLiteFGN5090,
    _require_torch,
    estimate_rtx5090_budget,
)
from strata_qpf.synthetic_meta_case import load_meta_case_split
from strata_qpf.tiling import sample_local_training_tiles


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preset",
        choices=("tiny_smoke", "rtx5090_base", "rtx5090_large"),
        default="rtx5090_base",
        help="Configuration preset from configs/rtx5090_strata_lite.json",
    )
    parser.add_argument(
        "--mode",
        choices=("budget", "train", "rollout_finetune", "infer", "benchmark"),
        default="budget",
        help="Execution mode ('budget' runs without PyTorch/CUDA)",
    )
    parser.add_argument(
        "--head",
        choices=("fgn_crps", "rfm"),
        default="fgn_crps",
        help="Probabilistic head: 1-step FGN multi-scale twCRPS vs 6-step Residual Flow Matching",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/strata_meta_case"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/rtx5090_run"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--steps-per-epoch", type=int, default=20)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument(
        "--curriculum-steps",
        type=str,
        default="1,3,6",
        help="Comma-separated curriculum rollout horizons for rollout_finetune mode",
    )
    parser.add_argument("--precision", choices=("bf16", "fp8", "fp32"), default=None)
    parser.add_argument("--use-8bit-adam", action="store_true")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile(mode='max-autotune')")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def _build_optimizer(model: Any, lr: float, weight_decay: float, use_8bit: bool, device_type: str) -> Any:
    import torch

    params = [p for p in model.parameters() if p.requires_grad]
    if use_8bit:
        try:
            import bitsandbytes as bnb  # type: ignore[import-not-found]

            return bnb.optim.AdamW8bit(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))
        except ImportError:
            pass
    fused_ok = device_type == "cuda"
    try:
        return torch.optim.AdamW(
            params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95), fused=fused_ok
        )
    except TypeError:
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))


def _maybe_fp8_context(precision: str, device_type: str) -> Any:
    """Enter NVIDIA Transformer Engine FP8 autocast on Blackwell RTX 5090 when available."""
    import contextlib

    if precision == "fp8" and device_type == "cuda":
        try:
            import transformer_engine.pytorch as te  # type: ignore[import-not-found]

            return te.fp8_autocast(enabled=True)
        except ImportError:
            pass
    return contextlib.nullcontext()


def _pad_or_trim_channels(context_arr: np.ndarray, expected_channels: int) -> np.ndarray:
    c_curr = context_arr.shape[1]
    if c_curr == expected_channels:
        return context_arr
    if c_curr > expected_channels:
        return context_arr[:, :expected_channels]
    pad_c = expected_channels - c_curr
    zeros = np.zeros(
        (context_arr.shape[0], pad_c, context_arr.shape[2], context_arr.shape[3]),
        dtype=context_arr.dtype,
    )
    return np.concatenate([context_arr, zeros], axis=1)


def run_gpu_pipeline(args: argparse.Namespace, cfg: Strata5090Config) -> dict[str, Any]:
    _require_torch()
    import torch

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    amp_enabled = device.type == "cuda" and cfg.precision in ("bf16", "fp8")
    amp_dtype = torch.bfloat16 if amp_enabled else torch.float32

    if args.head == "fgn_crps":
        model: Any = StrataLiteFGN5090(cfg).to(device)
        criterion: Any = MultiScaleFairCRPSLoss(dx_km=cfg.dx_km, zone_size_km=cfg.zone_size_km).to(device)
    else:
        model = ResidualFlowMatchingWrapper(cfg).to(device)
        criterion = None

    real_param_count = sum(p.numel() for p in model.parameters())

    if args.checkpoint is not None and args.checkpoint.is_file():
        state = torch.load(args.checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(state["model_state_dict"])

    compiled_model = model
    if args.compile or (cfg.torch_compile_mode != "none" and device.type == "cuda"):
        mode_str = cfg.torch_compile_mode if cfg.torch_compile_mode != "none" else "max-autotune"
        compiled_model = torch.compile(model, mode=mode_str)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "benchmark":
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        optimizer = _build_optimizer(model, args.lr, args.weight_decay, cfg.use_8bit_adamw, device.type)
        b = cfg.batch_tiles
        ts = cfg.tile_spatial
        dummy_ctx = torch.randn((b, cfg.in_context_channels, ts, ts), device=device, dtype=torch.float32)
        dummy_base = torch.rand((b, cfg.out_lead_steps, ts, ts), device=device, dtype=torch.float32) * 10.0
        dummy_tgt = torch.rand((b, cfg.out_lead_steps, ts, ts), device=device, dtype=torch.float32) * 25.0

        step_times_ms: list[float] = []
        for step in range(5):
            t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                with _maybe_fp8_context(cfg.precision, device.type):
                    if args.head == "fgn_crps":
                        ens_out = compiled_model(dummy_ctx, dummy_base)
                        loss_dict = criterion(ens_out, dummy_tgt)
                        loss = loss_dict["total_loss"]
                    else:
                        loss_dict = compiled_model.compute_training_loss(dummy_ctx, dummy_base, dummy_tgt)
                        loss = loss_dict["total_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            if step >= 1:
                step_times_ms.append((time.perf_counter() - t0) * 1000.0)

        peak_vram_gb = (
            float(torch.cuda.max_memory_allocated(device)) / (1024.0**3) if device.type == "cuda" else 0.0
        )
        summary = {
            "mode": "benchmark",
            "preset": cfg.preset_name,
            "head": args.head,
            "device": str(device),
            "measured_parameters": int(real_param_count),
            "mean_step_ms": round(float(np.mean(step_times_ms)), 2),
            "measured_peak_vram_gb": round(peak_vram_gb, 3),
        }
        (args.output_dir / "benchmark_5090.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        return summary

    if args.mode in ("train", "rollout_finetune"):
        train_data = load_meta_case_split(args.data_dir, "train")
        ctx_all = _pad_or_trim_channels(
            np.asarray(train_data["context"], dtype=np.float32), cfg.in_context_channels
        )
        base_all = np.asarray(train_data["hrrr_lead_qpf"], dtype=np.float32)
        tgt_all = np.asarray(train_data["target_qpe"], dtype=np.float32)
        tile_sz = min(cfg.tile_spatial, ctx_all.shape[-2], ctx_all.shape[-1])

        optimizer = _build_optimizer(model, args.lr, args.weight_decay, cfg.use_8bit_adamw, device.type)
        total_steps = max(1, args.epochs * args.steps_per_epoch)
        horizons = (
            [int(s.strip()) for s in args.curriculum_steps.split(",") if s.strip()]
            if args.mode == "rollout_finetune"
            else [1]
        )

        history: list[dict[str, float]] = []
        global_step = 0
        for epoch in range(args.epochs):
            cur_horizon = horizons[min(epoch, len(horizons) - 1)]
            epoch_losses: list[float] = []
            for step in range(args.steps_per_epoch):
                global_step += 1
                # Cosine warmup LR schedule
                warmup = min(1.0, global_step / max(1.0, 0.1 * total_steps))
                cosine = 0.5 * (1.0 + math.cos(math.pi * global_step / total_steps))
                lr_now = args.lr * warmup * max(0.05, cosine)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now

                # Sample local spatial tiles with convective extreme oversampling (strictly split='train')
                packed = np.concatenate([ctx_all, base_all], axis=1)
                batch = sample_local_training_tiles(
                    inputs=packed,
                    targets=tgt_all,
                    split="train",
                    tile_size=tile_sz,
                    num_tiles=cfg.batch_tiles * cur_horizon,
                    extreme_threshold_mm=20.0,
                    extreme_oversample_weight=5.0,
                    seed=args.seed + global_step,
                )
                bx_packed = torch.from_numpy(batch["inputs"]).to(device=device, dtype=torch.float32)
                by = torch.from_numpy(batch["targets"]).to(device=device, dtype=torch.float32)
                bx_ctx = bx_packed[:, : cfg.in_context_channels]
                bx_base = bx_packed[:, cfg.in_context_channels :]

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    with _maybe_fp8_context(cfg.precision, device.type):
                        if args.mode == "rollout_finetune" and args.head == "fgn_crps" and cur_horizon > 1:
                            b_eff = cfg.batch_tiles
                            ctx_seq = bx_ctx.reshape(b_eff, cur_horizon, cfg.in_context_channels, tile_sz, tile_sz)
                            base_seq = bx_base.reshape(b_eff, cur_horizon, cfg.out_lead_steps, tile_sz, tile_sz)
                            tgt_seq = by.reshape(b_eff, cur_horizon, cfg.out_lead_steps, tile_sz, tile_sz)
                            roll_preds = compiled_model.rollout_forward(
                                ctx_seq, base_seq, rollout_steps=cur_horizon
                            )
                            step_losses = [
                                criterion(roll_preds[s], tgt_seq[:, s])["total_loss"]
                                for s in range(cur_horizon)
                            ]
                            loss = sum(step_losses) / float(cur_horizon)
                        elif args.head == "fgn_crps":
                            ens_pred = compiled_model(bx_ctx, bx_base)
                            loss = criterion(ens_pred, by)["total_loss"]
                        else:
                            loss = compiled_model.compute_training_loss(bx_ctx, bx_base, by)["total_loss"]

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                epoch_losses.append(float(loss.detach().cpu().item()))

            history.append(
                {
                    "epoch": epoch + 1,
                    "curriculum_horizon": cur_horizon,
                    "mean_loss": round(float(np.mean(epoch_losses)), 5),
                }
            )

        ckpt_path = args.output_dir / f"strata_5090_{cfg.preset_name}_{args.head}.pt"
        torch.save(
            {
                "config": cfg.to_dict(),
                "head": args.head,
                "model_state_dict": model.state_dict(),
                "history": history,
            },
            ckpt_path,
        )
        summary = {
            "mode": args.mode,
            "preset": cfg.preset_name,
            "head": args.head,
            "measured_parameters": int(real_param_count),
            "checkpoint_path": str(ckpt_path),
            "history": history,
        }
        (args.output_dir / "train_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        return summary

    # mode == "infer": Seamless overlapping-tile cosine-blended full-domain inference
    val_data = load_meta_case_split(args.data_dir, "validation")
    ctx_val = _pad_or_trim_channels(
        np.asarray(val_data["context"], dtype=np.float32), cfg.in_context_channels
    )
    base_val = np.asarray(val_data["hrrr_lead_qpf"], dtype=np.float32)

    model.eval()
    t0 = time.perf_counter()
    ctx_t = torch.from_numpy(ctx_val).to(device=device, dtype=torch.float32)
    base_t = torch.from_numpy(base_val).to(device=device, dtype=torch.float32)

    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
        if args.head == "fgn_crps":
            if ctx_t.shape[-2] >= cfg.tile_spatial and ctx_t.shape[-1] >= cfg.tile_spatial:
                ens_val = model.infer_full_domain(ctx_t, base_t)
            else:
                ens_val = model(ctx_t, base_t)
        else:
            ens_val = model.sample_ensemble(ctx_t, base_t, num_members=cfg.num_ensemble_members)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    out_npz = args.output_dir / "validation_ensemble_predictions.npz"
    np.savez_compressed(out_npz, ensemble_qpf=ens_val.float().cpu().numpy())
    return {
        "mode": "infer",
        "preset": cfg.preset_name,
        "head": args.head,
        "n_issues": int(ctx_val.shape[0]),
        "ensemble_shape": list(ens_val.shape),
        "total_inference_ms": round(elapsed_ms, 2),
        "ms_per_issue": round(elapsed_ms / max(1, ctx_val.shape[0]), 2),
        "predictions_path": str(out_npz),
    }


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    cfg = Strata5090Config.from_preset(args.preset)
    if args.precision is not None:
        cfg.precision = args.precision
    if args.use_8bit_adam:
        cfg.use_8bit_adamw = True
    cfg.validate()

    if args.mode == "budget":
        budget = estimate_rtx5090_budget(cfg)
        print(json.dumps(budget, ensure_ascii=False, indent=2))
        return 0 if budget["fits_rtx5090_32gb"] else 1

    result = run_gpu_pipeline(args, cfg)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

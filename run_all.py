"""Train every compared method one after another, then evaluate them all and write the summary.

    python run_all.py --profile {smoke,full} --data-dir DIR --out-dir DIR [--seed 0] [--workers N] [--only METHOD]

Resumable: a method with metrics.json is skipped; an interrupted one continues from its
ckpt_last.pt. Run prepare_data.py with the same profile first.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from viewgan import camera, classifier, evaluate, metrics, models, norb, trainer
from viewgan.classifier import ready_classifier
from viewgan.data import ObjectStore
from viewgan.evaluate import CHAIN_LENGTH, Group, evaluate_group, eval_sources, save_samples
from viewgan.methods import METHODS, Method
from viewgan.metrics import Lpips, lpips_hub_dir
from viewgan.norb import objects_dir
from viewgan.profiles import PROFILES, Profile
from viewgan.report import estimate_seconds, write_summary
from viewgan.trainer import load_generator, time_train_step, train_method
from viewgan.utils import RunLog, load_json, save_json, seed_everything

CLASSIFIER_DIR = "_classifier"
# A GPU with this much free memory is "large": cudnn.benchmark is turned on (it picks faster
# convolution algorithms for a few hundred MB of workspace) and the full profile's batch size is
# timed for the wall-time estimate (that peaks near 6 GB). Smoke runs on a shared 8 GB card stay lean.
LARGE_GPU_FREE_BYTES = 12 * 2**30


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", choices=sorted(PROFILES), required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--only", choices=list(METHODS), help="train and evaluate just this method")
    return parser.parse_args()


def fixed_settings() -> dict:
    """Every setting not in the method or profile config, for config.json."""
    return {
        "optimizer": "adam", "lr": trainer.LR, "betas": list(trainer.BETAS), "gan_loss": "hinge",
        "checkpoint_every_sec": trainer.CHECKPOINT_EVERY_SEC,
        "gen_channels": models.GEN_CHANNELS, "disc_channels": models.DISC_CHANNELS,
        "cond_embed": models.COND_EMBED, "classifier_channels": models.CLASSIFIER_CHANNELS,
        "classifier_lr": classifier.CLASSIFIER_LR, "classifier_holdout": "1 view in 20 (data.is_holdout_view)",
        "azim_step_deg": camera.AZIM_STEP_DEG, "elev_step_deg": camera.ELEV_STEP_DEG,
        "elev_scale_deg": camera.ELEV_SCALE_DEG, "condition": "(sin turn, cos turn, tilt deg / elev_scale_deg)",
        "camera": norb.LEFT_CAMERA, "image_size": 96,
        "generator_precision": "bf16 autocast on CUDA GPUs that support it, else fp32",
        "chain_length": evaluate.CHAIN_LENGTH, "turntable_steps": evaluate.TURNTABLE_STEPS,
        "ssim": {"sigma": metrics.SSIM_SIGMA, "window": metrics.SSIM_WINDOW}, "lpips_net": "alex",
    }


def _check_or_write_config(run_dir: Path, config: dict) -> None:
    """Write config.json, or refuse to resume a run made with different settings."""
    path = run_dir / "config.json"
    if path.exists():
        old, new = load_json(path), json.loads(json.dumps(config))
        changed = [k for k in ("method", "profile", "seed", "settings") if old.get(k) != new.get(k)]
        if changed:
            raise SystemExit(f"{run_dir} holds a run with different {changed}; use another --out-dir")
    save_json(path, config)


def _train(method: Method, profile: Profile, seen: ObjectStore, args, device: torch.device, log: RunLog) -> dict:
    run_dir = args.out_dir / method.name
    run_dir.mkdir(parents=True, exist_ok=True)
    _check_or_write_config(run_dir, {
        "method": method.to_dict(), "profile": profile.to_dict(), "seed": args.seed,
        "settings": fixed_settings(), "workers": args.workers, "device": str(device),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "torch": torch.__version__, "data_dir": str(args.data_dir), "out_dir": str(args.out_dir)})
    log(f"{method.name}: training ({method.description})")
    steps = method.train_steps(profile.train_steps)
    kw = dict(steps=steps, batch_size=profile.batch_size, seed=args.seed, device=device,
              workers=args.workers, log_every=profile.log_every, checkpoint_every=profile.checkpoint_every)
    # Two calls: the second rebuilds everything from the checkpoint the first one wrote,
    # so every run, smoke included, goes through reload-and-continue.
    train_method(method, seen, run_dir, stop_at=steps // 2, **kw)
    stats = train_method(method, seen, run_dir, **kw)
    return {**stats, "batch_size": profile.batch_size}


def _evaluate(method: Method, train_stats: dict, groups: list[Group], object_classifier, lpips: Lpips,
              profile: Profile, args, device: torch.device, log: RunLog) -> None:
    run_dir = args.out_dir / method.name
    log(f"{method.name}: evaluating")
    generator = load_generator(run_dir, device)
    start = time.time()
    results, samples = {}, []
    for group in groups:
        sources = eval_sources(len(group.store), profile.eval_sources, args.seed)
        results[group.name] = evaluate_group(generator, method.eval_mode, group, object_classifier, lpips,
                                             sources, device)
        samples += save_samples(generator, method.eval_mode, group, sources, run_dir / "samples", device)
    save_json(run_dir / "metrics.json", {  # written last: marks the method finished
        "method": method.name, "description": method.description, "eval_mode": method.eval_mode,
        "chain_lengths": list(range(1, CHAIN_LENGTH + 1)), **results,
        "train": train_stats, "eval_seconds": time.time() - start,
        "samples": [p.relative_to(args.out_dir).as_posix() for p in samples],
    })
    for g, r in results.items():
        log(f"{method.name} {g}: PSNR k=1 {r['psnr'][0]:.2f} k={CHAIN_LENGTH} {r['psnr'][-1]:.2f} | "
            f"same toy k=1 {r['same_toy_acc'][0]:.2f} k={CHAIN_LENGTH} {r['same_toy_acc'][-1]:.2f}")


def main() -> None:
    args = _parse_args()
    profile = PROFILES[args.profile]
    names = [args.only] if args.only else list(METHODS)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log = RunLog(args.out_dir / "run_all_log.txt", prefix="[run_all] ")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    large_gpu = device.type == "cuda" and torch.cuda.mem_get_info(device)[0] >= LARGE_GPU_FREE_BYTES
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = large_gpu
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    seed_everything(args.seed)
    log(f"profile {profile.name}, seed {args.seed}, device {device}, cudnn.benchmark {large_gpu}, methods {names}")

    seen = ObjectStore(objects_dir(args.data_dir), profile.seen_objects)
    unseen = ObjectStore(objects_dir(args.data_dir), profile.unseen_objects)
    all_objects = ObjectStore(objects_dir(args.data_dir), profile.seen_objects + profile.unseen_objects)
    groups = [Group("seen", seen, 0), Group("unseen", unseen, len(seen))]

    pending = [METHODS[n] for n in names if not (args.out_dir / n / "metrics.json").exists()]
    for n in names:
        if METHODS[n] not in pending:
            log(f"{n}: finished earlier, skipped")

    # 1. Train every pending method, one after another.
    train_stats = {m.name: _train(m, profile, seen, args, device, log) for m in pending}

    # 2. Evaluate them all.
    if pending:
        object_classifier, classifier_metrics = ready_classifier(
            all_objects, args.out_dir / CLASSIFIER_DIR, steps=profile.classifier_steps,
            batch_size=profile.classifier_batch_size, seed=args.seed, device=device, workers=args.workers,
            log_every=profile.log_every, checkpoint_every=profile.checkpoint_every)
        log(f"object classifier: accuracy {classifier_metrics['holdout_acc']:.3f} on held-out real views")
        lpips = Lpips(device, lpips_hub_dir(args.data_dir))
        for m in pending:
            _evaluate(m, train_stats[m.name], groups, object_classifier, lpips, profile, args, device, log)

    # 3. Summary over every finished method, including ones finished in earlier runs.
    all_names = list(METHODS)
    finished = {n: load_json(args.out_dir / n / "metrics.json") for n in all_names
                if (args.out_dir / n / "metrics.json").exists()}
    classifier_path = args.out_dir / CLASSIFIER_DIR / "metrics.json"
    classifier_summary = load_json(classifier_path) if classifier_path.exists() else None
    full = PROFILES["full"]
    step_seconds = None
    if large_gpu:
        log(f"timing each method at the full profile's batch size ({full.batch_size})")
        step_seconds = {n: time_train_step(METHODS[n], device, full.batch_size) for n in all_names}
    estimate = estimate_seconds(finished, classifier_summary, all_names, full, step_seconds)
    write_summary(args.out_dir, profile, args.seed, all_names, finished, classifier_summary, estimate)
    log(f"summary: {args.out_dir / 'summary.json'} and {args.out_dir / 'summary.md'} ({len(finished)} methods)")
    if estimate:
        gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
        log(f"estimated wall time of the full profile on this GPU ({gpu}): {estimate['total_hours']:.1f} h "
            f"({estimate['total_seconds'] / 60:.0f} min; training {estimate['basis']}), downloads excluded")


if __name__ == "__main__":
    main()

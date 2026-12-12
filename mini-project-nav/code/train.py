"""Fine-tune ViNT on the processed clips.

    python code/train.py --data data/processed --out runs/first

The data loading, the validation metric and the checkpointing are done. The training itself is yours: search for TODO.
Run the script before you change anything. It prints the validation error of the original model and of a trivial
baseline, which are the numbers to beat, and then stops at the first TODO.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F          # for the loss

from dataset import ClipDataset
from goal_vint import GoalViNT
from vint import STEP, forward, load_model, pick_device


def predict_waypoints(model, obs, goal_img, goal_pt, use_goal):
    """Unified forward call returning [B, 5, 2] waypoints in 0.8 m model units."""
    return model(obs, goal_img, goal_pt) if use_goal else forward(model, obs, goal_img)


@torch.no_grad()
def validate(model, loader, mean_path, dev, use_goal=False):
    """Average distance (meters) between predicted and true waypoints, and the same for always predicting the average path."""
    model.eval()
    errors, baseline = [], []
    for batch in loader:
        if use_goal:
            obs, goal, goal_pt, target = batch
            goal_pt = goal_pt.to(dev)
        else:
            obs, goal, target = batch
            goal_pt = None
        obs, goal, target = obs.to(dev), goal.to(dev), target.to(dev)
        pred = predict_waypoints(model, obs, goal, goal_pt, use_goal)
        errors.append(((pred - target).norm(dim=-1) * STEP).cpu())
        baseline.append(((mean_path.to(dev)[None] - target).norm(dim=-1) * STEP).cpu())
    return float(torch.cat(errors).mean()), float(torch.cat(baseline).mean())


def trainable_parameters(model, args):
    """Return the list of parameters that will be updated based on args.scope."""
    for p in model.parameters():
        p.requires_grad = False
    if args.scope == "all":
        selected = list(model.parameters())
    elif args.scope == "head":
        prefixes = ("compress_obs_enc.", "compress_goal_enc.", "decoder.", "action_predictor.", "dist_predictor.")
        selected = [p for n, p in model.named_parameters() if n.startswith(prefixes)]
    elif args.scope == "no_obs":
        selected = [p for n, p in model.named_parameters() if not n.startswith("obs_encoder.")]
    else:
        raise ValueError(f"unknown --scope {args.scope}")
    for p in selected:
        p.requires_grad = True
    return selected


def make_optimizer(params, args, steps):
    """Return (AdamW optimizer, warmup + cosine decay scheduler)."""
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    warmup = max(1, int(0.05 * steps))

    def lr_lambda(step):
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = float(step - warmup) / float(max(1, steps - warmup))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    return opt, sched


def compute_loss(pred, target, mode="huber"):
    """pred and target are [B, 5, 2] in model units (0.8 m). Returns a scalar loss tensor."""
    if mode == "mse":
        return F.mse_loss(pred, target)
    if mode == "huber":
        return F.smooth_l1_loss(pred, target, beta=0.2)
    if mode == "weighted":
        # PDController reads speed from waypoint 2 (0.75 s) and yaw from waypoint 4 (1.25 s).
        w = torch.tensor([0.5, 0.75, 1.5, 1.0, 1.5], device=pred.device, dtype=pred.dtype).view(1, 5, 1)
        w = w / w.mean()
        return (F.smooth_l1_loss(pred, target, beta=0.2, reduction="none") * w).mean()
    raise ValueError(f"unknown --loss {mode}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--scope", default="all", choices=["all", "head", "no_obs"])
    ap.add_argument("--loss", default="huber", choices=["huber", "mse", "weighted"])
    ap.add_argument("--goal_min", type=int, default=3)
    ap.add_argument("--goal_max", type=int, default=14)
    ap.add_argument("--use_goal", action="store_true")
    ap.add_argument("--dark_aug", action="store_true")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto", help="auto (CUDA if present, else CPU), cpu, cuda or mps")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = pick_device(args.device)

    model = load_model(device=dev)
    if args.use_goal:
        model = GoalViNT(model).to(dev)

    train_set = ClipDataset(args.data, "train", goal_steps=(args.goal_min, args.goal_max), return_goal=args.use_goal, dark_aug=args.dark_aug)
    val_set = ClipDataset(args.data, "val", goal_steps=(args.goal_min, args.goal_max), augment=False, return_goal=args.use_goal)
    # no shuffle=True: the training dataset already draws random samples
    train_loader = torch.utils.data.DataLoader(train_set, args.batch, num_workers=args.workers, drop_last=True, persistent_workers=args.workers > 0)
    val_loader = torch.utils.data.DataLoader(val_set, 128, num_workers=args.workers)
    print(f"{len(train_set.items)} training moments, {len(val_set.items)} validation moments, device {dev}")

    sample = np.stack([train_set[i][-1].numpy() for i in range(2000)])
    mean_path = torch.from_numpy(sample.mean(0))

    ade, avg_ade = validate(model, val_loader, mean_path, dev, args.use_goal)
    print(f"before training: validation error {ade:.3f} m (average path: {avg_ade:.3f} m)", flush=True)

    params = trainable_parameters(model, args)
    opt, sched = make_optimizer(params, args, args.epochs * len(train_loader))

    log, best = [dict(epoch=0, val_error=ade)], ade
    for epoch in range(1, args.epochs + 1):
        model.train()
        start = time.time()
        for step, batch in enumerate(train_loader):
            if args.use_goal:
                obs, goal, goal_pt, target = batch
                goal_pt = goal_pt.to(dev)
            else:
                obs, goal, target = batch
                goal_pt = None
            obs, goal, target = obs.to(dev), goal.to(dev), target.to(dev)

            opt.zero_grad(set_to_none=True)
            pred = predict_waypoints(model, obs, goal, goal_pt, args.use_goal)
            loss = compute_loss(pred, target, mode=args.loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            opt.step()
            sched.step()

            if step % 100 == 0:
                print(f"epoch {epoch} step {step}/{len(train_loader)} loss {loss.item():.4f}", flush=True)
        ade, _ = validate(model, val_loader, mean_path, dev, args.use_goal)
        print(f"epoch {epoch}: validation error {ade:.3f} m  ({time.time() - start:.0f} s)")
        log.append(dict(epoch=epoch, val_error=ade))
        torch.save(model.state_dict(), f"{args.out}/last.pt")
        if ade < best:
            best = ade
            torch.save(model.state_dict(), f"{args.out}/best.pt")
        json.dump(log, open(f"{args.out}/log.json", "w"), indent=1)


if __name__ == "__main__":
    main()

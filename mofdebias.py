"""MOFDebias from Sections 4–5, with DECE or leave-one-out Beta-kernel calibration."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from imputation import cache_key, rebuild, save_features
from utils.data_loader import Features, chunks, read_features, validate_features
from utils.training import fit, network


def load_inputs(args, data, proposed):
    raw = read_features(data)
    if proposed:
        path = data.directory / "imputed.npz"
        key = cache_key(data, raw, args.neighbors, args.sigma)
        cached = False
        if path.is_file() and not args.rebuild:
            with np.load(path, allow_pickle=False) as archive:
                cached = "cache_key" in archive and archive["cache_key"].item() == key
                if cached:
                    raw = validate_features(data, {k: archive[k] for k in ("users", "items")}, path)
        if not cached:
            raw = rebuild(data, raw, args.neighbors, args.sigma, args.threads)
            save_features(path, {**raw, "cache_key": np.asarray(key)})
        print(f"stage1={'cached' if cached else 'rebuilt'} M=4 K={args.neighbors} "
              f"k_min=5 k_max=20 sigma={args.sigma:g}", flush=True)
    return Features(raw["users"], raw["items"], data.device)


def kde_error(score, target, weight, bandwidth):
    """Sum of leave-one-out errors on this minibatch; zero when no other donor exists."""
    value = score.clamp(1e-7, 1 - 1e-7)
    active = weight > 0
    if not active.any():
        return score.sum() * 0
    donor = value[active]
    a, b = 1 + donor / bandwidth, 1 + (1 - donor) / bandwidth
    norm = torch.lgamma(a + b) - torch.lgamma(a) - torch.lgamma(b) + weight[active].log()
    log_kernel = value.log()[:, None] * (a - 1) + torch.log1p(-value)[:, None] * (b - 1) + norm
    idx = torch.arange(len(score), device=score.device)
    self_donor = idx[:, None] == idx[active]
    valid = (~self_donor).any(dim=1)
    if not valid.any():
        return score.sum() * 0
    logits = log_kernel[valid].masked_fill(self_donor[valid], float("-inf"))
    predicted = torch.softmax(logits, dim=1) @ target[active]
    return (predicted - score[valid]).abs().sum()


def train(args, data, features):
    coat = data.name == "coat"
    use_kde = args.method == "mofdebias-kde"
    predictor, propensity = network(512, data.device), network(32, data.device)
    rate = args.learning_rate or (.003 if coat else .001)
    # The archived Coat binner used .01 outside the reported grid. Choose its upper endpoint.
    p_bin_rate = args.bin_learning_rate or .005
    r_bin_rate = args.bin_learning_rate or (.005 if coat else .001)

    def optimizer(model, decay, bin_rate, bin_decay):
        groups = [{"params": model.parameters(), "lr": rate, "weight_decay": decay}]
        binner = None
        if not use_kde:
            binner = nn.Linear(1, 10).to(data.device)
            groups.append({"params": binner.parameters(), "lr": bin_rate, "weight_decay": bin_decay})
        return torch.optim.Adam(groups), binner

    prop_opt, p_bins = optimizer(propensity, 1e-3 if coat else 1e-4, p_bin_rate, 1e-3)
    pred_opt, r_bins = optimizer(predictor, 3e-3 if coat else 5e-5, r_bin_rate, 1e-3 if coat else 5e-6)
    print(f"stage2={args.method} alpha={args.alpha:g} beta={args.beta:g} lr={rate:g} "
          f"patience={args.patience}", flush=True)

    def terms(batch, exposure):
        u, i, y, o = batch
        x = features.pairs(u, i)
        if exposure:
            p = propensity(x).clamp_min(.05)
            return p, o, torch.ones_like(o), F.binary_cross_entropy(p, o, reduction="sum")
        p = propensity(x).detach().clamp_min(.05)
        score = predictor(x)
        w = o / p
        return score, y, w, (w * (score - y).square()).sum()

    def bin_totals(binner, score, target, weight):
        return torch.softmax(binner(score[:, None]), dim=1).T @ (weight * (target - score))

    def update_stage(batch, exposure, size):
        opt, binner, factor = (prop_opt, p_bins, args.alpha) if exposure else (pred_opt, r_bins, args.beta)
        n = len(batch[0])
        opt.zero_grad(set_to_none=True)
        signs = None
        if not use_kde and n > size:
            # d sum_m |S_m| = sum_m sign(S_m) dS_m across the logical block.
            with torch.no_grad():
                total = torch.zeros(10, device=data.device)
                for part in chunks(batch, size):
                    score, target, weight, _ = terms(part, exposure)
                    total += bin_totals(binner, score, target, weight)
                signs = total.sign()
        for part in chunks(batch, size):
            score, target, weight, loss = terms(part, exposure)
            if use_kde:
                penalty = kde_error(score, target, weight, args.bandwidth)
            else:
                totals = bin_totals(binner, score, target, weight)
                penalty = totals.abs().sum() if signs is None else (signs * totals).sum()
            ((loss + factor * penalty) / n).backward()
        opt.step()

    def step(*batch):
        if use_kde:
            # The KDE estimator uses independent comparison points in a stochastic minibatch.
            # Keep group membership the same for both alternating calibrators.
            index = torch.randperm(len(batch[0]), device=data.device)
            batch = tuple(v[index] for v in batch)
        size = args.kde_batch if use_kde else args.chunk_size
        update_stage(batch, True, size)
        update_stage(batch, False, size)

    return fit(args, data, features, predictor, step)

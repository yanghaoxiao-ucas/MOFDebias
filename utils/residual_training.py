"""Shared training loop for residual debiasing with observational auxiliary ratings."""
import numpy as np
import torch

from .data_loader import chunks
from .training import fit


class ObservedSampler:
    def __init__(self, data, seed):
        self.data = data
        self.users = torch.as_tensor(data.rows, dtype=torch.long, device=data.device)
        self.items = torch.as_tensor(data.cols, dtype=torch.long, device=data.device)
        self.rng = np.random.RandomState(seed)

    def sample(self, size):
        choice = self.rng.randint(len(self.users), size=size)
        ids = torch.as_tensor(choice, dtype=torch.long, device=self.users.device)
        users, items = self.users[ids], self.items[ids]
        return users, items, (self.data.matrix[users, items] == 2).float()


def fit_residual(args, data, features, predictor, optimizers, terms, *, beta, rho, gamma):
    sampler = ObservedSampler(data, args.seed)

    def auxiliary_error(users, items, rating):
        return (predictor(features.pairs(users, items)) - rating).square()

    def block_terms(block):
        u, i, y, o = block
        return terms(features.pairs(u, i), y, o)

    def step(*batch):
        size = len(batch[0])
        aux_size = int(batch[3].sum().item())
        auxiliary = sampler.sample(aux_size)
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)

        if size <= args.chunk_size:
            base, corrected = block_terms(batch)
            loss = base.mean() + beta * corrected.mean()
            if aux_size:
                aux = auxiliary_error(*auxiliary).mean()
                loss = loss + rho * aux + gamma * (corrected.mean() - aux).square()
            loss.backward()
        else:
            # The discrepancy couples all chunks. Accumulate its value, then take
            # the exact gradient of the squared difference using its blockwise slope.
            slope = 0.
            if aux_size:
                with torch.no_grad():
                    corrected = sum(block_terms(b)[1].sum() for b in chunks(batch, args.chunk_size)) / size
                    aux = sum(auxiliary_error(*a).sum() for a in chunks(auxiliary, args.chunk_size)) / aux_size
                    slope = 2 * gamma * (corrected - aux)
            for b in chunks(batch, args.chunk_size):
                base, corrected = block_terms(b)
                ((base.sum() + (beta + slope) * corrected.sum()) / size).backward()
            for a in chunks(auxiliary, args.chunk_size):
                ((rho - slope) * auxiliary_error(*a).sum() / aux_size).backward()

        for optimizer in optimizers:
            optimizer.step()

    return fit(args, data, features, predictor, step)

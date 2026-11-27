"""Baseline entry points, indexed by their train.py method names."""
from . import (
    dr, dr_mse, escm2_dr, escm2_ips, esmm, ips, mrdr, naive, res_dr, res_ips, snips,
)


_TRAINERS = {
    "naive": naive.train,
    "ips": ips.train,
    "dr": dr.train,
    "snips": snips.train,
    "mrdr": mrdr.train,
    "dr-mse": dr_mse.train,
    "esmm": esmm.train,
    "escm2-ips": escm2_ips.train,
    "escm2-dr": escm2_dr.train,
    "res-ips": res_ips.train,
    "res-dr": res_dr.train,
}
METHODS = tuple(_TRAINERS)


def train(args, data, features):
    return _TRAINERS[args.method](args, data, features)

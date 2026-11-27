# MOFDebias

*Multi-Source Observational Data Fusion for Imputing Missing Confounders in Debiased Recommendation*. [Information Fusion paper](https://doi.org/10.1016/j.inffus.2026.104687)

## Run

Use Python 3.11 or 3.12.

```sh
python -m pip install -r requirements.txt
python train.py --method mofdebias --dataset coat
python train.py --method mofdebias-kde --dataset coat
```

Table 3 compares DECE and KDE calibration. Both use all observational ratings, four sources, neighborhood bounds 5–20, `alpha=0.1` and `beta=0.05`. Defaults `K=10` and `sigma=1` follow the sensitivity study. KDE uses a reconstructed bandwidth of 0.1 and minibatches of 512.

Use `--quick` for a smoke test or `--rq1` for ten seeds.

Each [baseline](baselines/) has its own file. Run `python train.py --method res-dr --dataset coat`. List all methods with `python train.py --help`.

`res-ips` and `res-dr` draw auxiliary ratings from the observed training set, as in RQ1. The paper leaves the sample size open. This implementation draws one auxiliary rating with replacement per observed rating in each training block, using the run seed. [Residual debiasing paper](https://proceedings.neurips.cc/paper_files/paper/2023/hash/ab3f114401f0523ca1cc09de0621f400-Abstract-Conference.html)

## Data and utilities

Only [Coat](datasets/coat/) is bundled. `user.txt` contains user-selected training ratings. `random.txt` contains randomized ratings (5% validation, 95% test). `features.npz` holds the user and item embeddings for this project. Stage one also writes a reusable `imputed.npz` cache.

[utils/](utils/) contains the data loader, evaluation metrics and training loop.

[MIT](LICENSE) covers the authors’ code. [Coat](https://www.cs.cornell.edu/~schnabts/mnar/) (Schnabel, Swaminathan, Singh, Chandak and Joachims, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)). [Yahoo! R3](datasets/yahoo/README.md) is listed in the [Yahoo! Webscope catalog](https://webscope.sandbox.yahoo.com/catalog.php?datatype=r&did=3).

"""Train four-source MOFDebias or a comparison method."""
import math
import baselines
import mofdebias
from utils.data_loader import Ratings
from utils.training import make_parser, positive_int, run_seeds


def run(args):
    data = Ratings(args)
    if args.patience is None:
        args.patience = 60 if data.name == "coat" else 30
    proposed = args.method.startswith("mofdebias")
    features = mofdebias.load_inputs(args, data, proposed)
    args.rebuild = False  # Stage 1 is independent of the held-out split and training seed.
    if proposed:
        return mofdebias.train(args, data, features)
    return baselines.train(args, data, features)


def main():
    parser = make_parser(__doc__, ("mofdebias", "mofdebias-kde", *baselines.METHODS))
    parser.set_defaults(patience=None)
    parser.add_argument("--rebuild", action="store_true", help="recompute observational imputation")
    parser.add_argument("--neighbors", type=int, choices=(5, 10, 20), default=10, help="initial neighbors K")
    parser.add_argument("--sigma", type=float, choices=(.1, 1., 10.), default=1., help="Gaussian distance scale")
    parser.add_argument("--alpha", type=float, default=.1, help="exposure calibration weight")
    parser.add_argument("--beta", type=float, default=.05, help="prediction calibration weight")
    parser.add_argument("--learning-rate", type=float, choices=(.001, .003, .005))
    parser.add_argument("--bin-learning-rate", type=float, choices=(.001, .003, .005))
    parser.add_argument("--bandwidth", type=float, default=.1, help="Beta-kernel bandwidth h")
    parser.add_argument("--kde-batch", type=positive_int, default=512, help="pairs per leave-one-out KDE estimate")
    args = parser.parse_args()
    if not all(math.isfinite(x) and x >= 0 for x in (args.alpha, args.beta)):
        parser.error("calibration weights must be finite and nonnegative")
    if not math.isfinite(args.bandwidth) or args.bandwidth <= 0 or args.kde_batch < 2:
        parser.error("KDE needs a positive finite bandwidth and at least two pairs per minibatch")
    if args.rebuild and not args.method.startswith("mofdebias"):
        parser.error("--rebuild applies to the two proposed methods")
    run_seeds(args, run)


if __name__ == "__main__":
    main()

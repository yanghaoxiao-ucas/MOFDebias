"""Residual IPS (Li et al., NeurIPS 2023) for four-source observational data."""
from utils.baseline_training import make_head
from utils.residual_training import fit_residual


# Predictor, residual/propensity heads, joint weight, IPS weight, auxiliary weight, discrepancy weight.
SETTINGS = {
    "coat": ((.001, 1e-3), (.001, 1e-2), 1., 1., .5, .5),
    "yahoo": ((.001, .1), (.001, 1.), 1., 1., 1., .5),
}


def train(args, data, features):
    prediction, auxiliary, alpha, beta, rho, gamma = SETTINGS[data.name]
    predictor, pred_opt = make_head(data.device, prediction)
    propensity, prop_opt = make_head(data.device, auxiliary, logits=True)
    prop_residual, residual_opt = make_head(data.device, auxiliary, logits=True)

    def terms(x, y, o):
        pred = predictor(x)
        logit = propensity(x)
        p = logit.sigmoid()
        adjusted = (logit + prop_residual(x)).sigmoid()
        base = (p - o).square() + alpha * (adjusted * pred - o * y).square()
        ips = (o / adjusted.clamp_min(.05)) * (pred - y).square()
        return base, ips

    return fit_residual(args, data, features, predictor, (pred_opt, prop_opt, residual_opt),
                        terms, beta=beta, rho=rho, gamma=gamma)

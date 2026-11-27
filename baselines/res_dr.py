"""Residual DR (Li et al., NeurIPS 2023) with residual exposure and imputation logits."""
from utils.baseline_training import make_head
from utils.residual_training import fit_residual


# Predictor, auxiliary heads, joint/DR/auxiliary/discrepancy/imputation weights.
SETTINGS = {
    "coat": ((.01, 1e-2), (.001, 1e-2), 1., .5, .5, .01, .5),
    "yahoo": ((.001, .05), (.001, .1), 1., .5, .05, .001, .1),
}


def train(args, data, features):
    prediction, auxiliary, alpha, beta, rho, gamma, imp_weight = SETTINGS[data.name]
    predictor, pred_opt = make_head(data.device, prediction)
    propensity, prop_opt = make_head(data.device, auxiliary, logits=True)
    prop_residual, res_opt = make_head(data.device, auxiliary, logits=True)
    imputer, imp_opt = make_head(data.device, auxiliary, logits=True)
    imp_residual, imp_res_opt = make_head(data.device, auxiliary, logits=True)

    def terms(x, y, o):
        pred = predictor(x)
        p_logit, r_logit = propensity(x), imputer(x)
        p = p_logit.sigmoid()
        adjusted_p = (p_logit + prop_residual(x)).sigmoid()
        adjusted_rating = (r_logit + imp_residual(x)).sigmoid()
        error = (pred - y).square()
        proxy = (pred - adjusted_rating).square()
        dr = proxy + (o / adjusted_p.clamp_min(.05)) * (error - proxy)
        fitted = (pred - r_logit.sigmoid()).square()
        imputation_loss = (o / p.clamp_min(.05)) * (fitted - error).square()
        base = (p - o).square() + alpha * (adjusted_p * pred - o * y).square()
        return base + imp_weight * imputation_loss, dr

    optimizers = (pred_opt, prop_opt, res_opt, imp_opt, imp_res_opt)
    return fit_residual(args, data, features, predictor, optimizers, terms,
                        beta=beta, rho=rho, gamma=gamma)

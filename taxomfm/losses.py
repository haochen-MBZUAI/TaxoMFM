"""The two pretraining objectives: multiscale CLR MSE and hierarchical CE."""
import torch
from torch.nn import functional as F
from .taxonomy import LEVELS

def smoothed_clr(profile: torch.Tensor, eps: float) -> torch.Tensor:
    logged = torch.log(profile + float(eps))
    return logged - logged.mean(dim=-1, keepdim=True)


def multiscale_reconstruction_loss(
    predicted: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    levels: tuple[str, ...],
    eps: float,
) -> torch.Tensor:
    losses = []
    for level in levels:
        target = targets[f"{level}_raw"]
        losses.append(F.mse_loss(smoothed_clr(predicted[level], eps), smoothed_clr(target, eps)))
    return torch.stack(losses).mean()


def hierarchical_composition_statistics(decoder, log_conditional, targets):
    numerators, denominators = [], []
    for t in decoder.transitions:
        child = targets[f"{t.child_level}_raw"][:, t.child_index]
        parent = child.new_ones((len(child), 1)) if t.parent_level is None else targets[f"{t.parent_level}_raw"]
        parent_edge = parent[:, t.parent_index]
        q = child / torch.where(parent_edge > 0, parent_edge, torch.ones_like(parent_edge))
        # Zero-abundance branches contribute no conditional cross-entropy.
        log_q = torch.where(q > 0, log_conditional[t.name], torch.zeros_like(q))
        terms = -q * log_q
        ce = terms.new_zeros((len(terms), t.num_parents))
        ce.scatter_add_(1, t.parent_index.unsqueeze(0).expand_as(terms), terms)
        weights = parent.clamp_min(0).sqrt()
        numerators.append((ce * weights).sum())
        denominators.append(weights.sum())
    return torch.stack(numerators), torch.stack(denominators)


def hierarchical_composition_loss(decoder, log_conditional, targets):
    numerators, denominators = hierarchical_composition_statistics(decoder, log_conditional, targets)
    return (numerators / denominators.clamp_min(1e-12)).mean()


def pretraining_loss(model, output, targets, eps=1e-5, *, return_statistics=False):
    multiscale = multiscale_reconstruction_loss(output["profiles"], targets, LEVELS, eps)
    numerators, denominators = hierarchical_composition_statistics(model.decoder, output["log_conditional"], targets)
    hierarchical = (numerators / denominators.clamp_min(1e-12)).mean()
    losses = {"total": multiscale + hierarchical, "multiscale": multiscale, "hierarchical": hierarchical}
    return (losses, (numerators, denominators)) if return_statistics else losses

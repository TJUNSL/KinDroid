"""Proposed training-only diagnostic and auxiliary loss for KinDroid.
For the original concatenation + SimpleLinear network. Reference implementation,
not an experimental result. Input labels and candidates must come from training.
No change to stored weights, training files, or inference at import.
"""
import torch
import torch.nn.functional as F


@torch.no_grad()
def nominations(previous, initial=None, topk=3, strategy="dual"):
    """Scores for new inputs only. Matched control uses previous rankings only.
    In the matched control the *count* comes from the joint proposal. No
    initial-teacher class identities are passed on, but it is not compute-free.
    """
    if strategy not in ("dual", "previous_matched","previous"):
        raise ValueError("Unknown candidate strategy")
    if strategy=="previous_matched" and initial is None:
        raise ValueError("Need initial scores to match the number of candidates")
    k=previous.shape[1]
    eligible=torch.zeros_like(previous, dtype=torch.bool)
    for z in (previous, None if strategy=="previous" else initial):
        if z is not None:
            ids=z.argsort(dim=1, descending=True, stable=True)[:,:min(topk,z.shape[1])]
            eligible.scatter_(1,ids,True)
    if strategy=="previous_matched":
        size=eligible.sum(1,keepdim=True)
        ranked=previous.argsort(dim=1,descending=True,stable=True)
        allowed=torch.arange(k,device=previous.device).view(1,k)<size
        eligible.zero_().scatter_(1,ranked,allowed)
    return eligible


@torch.no_grad()
def select_pairs(logits, targets, previous, initial=None, topk=3, strategy="dual", rng=None):
    """Return [old sample index, new sample index] for each selected family pair.
    Use at most one example pair per family pair per batch. The previous teacher
    must correctly recognize the old training example. Teacher votes on new
    examples identify possible competitors, never pseudo-labels.
    """
    if topk < 1 or not isinstance(topk, int):
        raise ValueError("topk must be a positive integer")
    if logits.ndim != 2 or targets.ndim != 1 or previous.ndim != 2:
        raise ValueError("Expected two score matrices and a label vector")
    b,c = logits.shape
    k = previous.shape[1]
    if targets.dtype != torch.long or len(targets)!=b or previous.shape[0]!=b or not (0<k<c):
        raise ValueError("Need a mixed incremental training batch and int64 labels")
    if initial is not None and (initial.ndim!=2 or initial.shape[0]!=b or not 0<initial.shape[1]<=k):
        raise ValueError("Initial labels must be a prefix of previous labels")
    o = torch.where((targets < k) & (previous.argmax(1)==targets))[0]
    n = torch.where(targets >= k)[0]
    if not o.numel() or not n.numel():
        return targets.new_empty((0,2))
    eligible = nominations(previous[n],None if initial is None else initial[n],topk,strategy)
    ni,oi = torch.where(eligible[:,targets[o]])
    if not ni.numel():
        return targets.new_empty((0,2))
    a,bidx = o[oi], n[ni]
    i,j = targets[a], targets[bidx]
    # The hardest pair for this i,j has the smallest full signed separation.
    s = (logits[bidx,j]-logits[bidx,i])-(logits[a,j]-logits[a,i])
    pairid = i*c+j
    # A uniform permutation followed by stable grouping chooses one uniform
    # eligible example pair per represented (old family, new family) cell.
    # A private CPU stream leaves all model and DataLoader generators unchanged.
    order = (s.argsort(stable=True) if rng is None else
             torch.randperm(s.numel(),device='cpu',generator=rng).to(s.device))
    order = order[pairid[order].argsort(stable=True)]
    ids = pairid[order]
    first = torch.ones_like(ids,dtype=torch.bool)
    first[1:] = ids[1:]!=ids[:-1]
    keep = order[first]
    return torch.stack((a[keep],bidx[keep]),1)


def differences(z,targets,pairs):
    a,b = pairs.unbind(1)
    i,j = targets[a],targets[b]
    return (z[b,j]-z[b,i])-(z[a,j]-z[a,i])


def auxiliary(features, weight, bias, width, targets, pairs, margin=0.5, mode="protect"):
    """An auxiliary scalar whose gradient reaches only the newest feature block.
    width is the number of output features in the newest branch (usually 512).
    Scores with that block masked still use the *current* classifier.
    Assumes the original network's older blocks are frozen, including batch norm.
    "protect" is the proposal. "new_only" is a standard pair hinge with the
    auxiliary gradient on the latest branch only. "plain" also updates the head.
    """
    if mode not in ("protect","new_only","plain"):
        raise ValueError("Unknown loss mode")
    if not 0 < width < features.shape[1] or weight.shape[1]!=features.shape[1]:
        raise ValueError("Expected a pretrained part and a new feature block")
    if not (0.0 < margin < float("inf")):
        raise ValueError("Choose a finite positive margin before running")
    if pairs.numel()==0:
        return features[:,-width:].sum()*0,dict(n=0)
    with torch.no_grad():
        masked = F.linear(features[:,:-width],weight[:,:-width],bias)
        old_gap = differences(masked,targets,pairs)
        deficit = (2*margin-old_gap).clamp_min(0)
    added = F.linear(features[:,-width:],weight[:,-width:].detach(),None)
    gain = differences(added,targets,pairs)
    if mode=="plain":
        z=F.linear(features,weight,bias)
        penalties=(2*margin-differences(z,targets,pairs)).clamp_min(0)
    elif mode=="new_only":
        penalties=(2*margin-old_gap-gain).clamp_min(0)
    else:
        penalties = (deficit-gain).clamp_min(0)
    stats = dict(n=int(len(pairs)),mask_gap=old_gap.detach(),branch_gain=gain.detach(),
                 deficit=deficit.detach(),active=(penalties.detach()>0))
    return penalties.mean(),stats


def kin_auxiliary(model, outputs, targets, initial_scores=None, topk=3, margin=0.5,
                  mode="protect", strategy="dual"):
    """Call only on an incremental train-mode forward pass of MTKDCILFNet.
    Use outputs['features'] (full vector), not the detached IB feature norm.
    For an unchanged frozen initial branch, initial_scores can be calculated by
    initial_model.fc(outputs['features'][:,:model.out_dim].detach())['logits']
    under no_grad. Do not apply this shortcut to modified or unfrozen branches.
    """
    pairs=select_pairs(outputs['logits'],targets,outputs['old_logits'],initial_scores,topk,strategy)
    return auxiliary(outputs['features'],model.fc.weight,model.fc.bias,model.out_dim,
                     targets,pairs,margin=margin,mode=mode)

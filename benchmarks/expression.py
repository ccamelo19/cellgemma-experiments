"""Reconstruct continuous expression with the checkpoint's Tahoe MLP."""
import numpy as np

from cell_cpu import tensors


def decode(root, genes, baseline, text):
    ids = {gene: i for i, gene in enumerate(genes)}
    groups = {"+": [], "-": []}
    rejected = []
    for word in text.split():
        gene = word[1:].upper()
        if word[0] in groups and gene in ids:
            groups[word[0]].append(ids[gene])
        else:
            rejected.append(word)
    up, down = groups.values()
    features = []
    indices = []
    for sign, group in groups.items():
        for rank, index in enumerate(group):
            features.append([float(sign == "+"), rank, len(up), len(down)] +
                            [0] * 7 + [1, baseline[index]])
            indices.append(index)
    if not indices:
        raise ValueError("Generation has no complete signed genes. Increase the output limit.")
    weights = dict(tensors(root / "decoders/tahoe/model.safetensors"))
    x = np.asarray(features, dtype=np.float32)
    x = (x - weights["mlp.0.running_mean"]) / np.sqrt(weights["mlp.0.running_var"] + 1e-5)
    x = x * weights["mlp.0.weight"] + weights["mlp.0.bias"]
    for layer in (1, 3, 5, 7):
        x = x @ weights[f"mlp.{layer}.weight"].T + weights[f"mlp.{layer}.bias"]
        if layer != 7:
            x = np.maximum(x, 0)
    delta = x[:, 0]
    negative = delta < 0
    safe = baseline[indices][negative] + 1e-6
    delta[negative] = safe * np.expm1(delta[negative] / safe)
    residual = np.zeros_like(baseline)
    for index, value in zip(indices, delta):
        residual[index] = value + 1e-6
    prediction = baseline + residual
    if not np.isfinite(prediction).all():
        raise ValueError("Decoder returned invalid expression")
    return prediction, sorted(set(indices)), rejected

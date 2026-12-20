"""CPU reference inference for the downloaded dense CellGemma E4B snapshot."""
import json
import math
from pathlib import Path

import numpy as np


def tensors(path):
    with path.open("rb") as f:
        length = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(length))
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        dtype = {"BF16": "<u2", "F32": "<f4", "I64": "<i8"}[entry["dtype"]]
        yield name, np.memmap(path, dtype, "r", offset=8 + length + entry["data_offsets"][0],
                              shape=tuple(entry["shape"]))


def unpack(x):
    return (x.astype(np.uint32) << 16).view(np.float32)


def norm(x, weight=1):
    return x * (1 / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + 1e-6)) * weight


def gelu(x):
    return x * 0.5 * (1 + np.tanh(0.7978845608 * x * (1 + 0.044715*x*x)))


def rotate(x, position):
    dim = x.shape[-1]
    width, base = (64, 1000000) if dim == 512 else (128, 10000)
    angle = position[:, None, None] * base ** (-2 * np.arange(width, dtype=float) / dim)
    cos, sin = np.cos(angle).astype('f'), np.sin(angle).astype('f')
    a, b = x[..., :width], x[..., dim//2:dim//2+width]
    a[:], b[:] = a*cos - b*sin, b*cos + a*sin
    return x


def attention(q, k, v, window):
    output = np.empty_like(q)
    offset = len(k) - len(q)
    for start in range(0, len(q), 256):
        end = min(start + 256, len(q))
        right = end + offset
        left = max(0, start + offset + 1 - window)
        distance = np.arange(start+offset, right)[:, None] - np.arange(left, right)
        mask = (distance < 0) | (distance >= window)
        for head in range(8):
            scores = q[start:end, head] @ k[left:right, head//4].T
            scores[mask] = -np.inf
            scores -= scores.max(axis=1, keepdims=True)
            np.exp(scores, out=scores)
            scores /= scores.sum(axis=1, keepdims=True)
            output[start:end, head] = scores @ v[left:right, head//4]
    return output.reshape(len(q), -1)


class Model:
    def __init__(self, root):
        self.weights = {}
        for path in root.glob("model-*.safetensors"):
            self.weights.update(tensors(path))
        self.cache = {}
        self.offset = 0

    def step(self, ids, progress=print):
        w = self.weights
        positions = np.arange(self.offset, self.offset + len(ids))
        embed = w["model.embed_tokens.weight"]
        x = unpack(embed[ids]) * math.sqrt(2560)
        ple = unpack(w["model.embed_tokens_per_layer.weight"][ids]) * 16
        projection = x @ unpack(w["model.per_layer_model_projection.weight"]).T
        projection = norm((projection / math.sqrt(2560)).reshape(-1, 42, 256),
                          unpack(w["model.per_layer_projection_norm.weight"]))
        ple = (ple.reshape(-1,42,256) + projection) / math.sqrt(2)
        del projection
        shared = {}
        for i in range(42):
            if len(ids) > 1:
                progress(f"Reading layer {i+1}/42")
            prefix = f"model.layers.{i}."

            def weight(name):
                return unpack(w[prefix + name + ".weight"])

            def linear(z, name):
                return z @ weight(name).T

            z = norm(x, weight("input_layernorm"))
            full = i % 6 == 5
            q = linear(z, "self_attn.q_proj").reshape(len(x), 8, -1)
            q = rotate(norm(q, weight("self_attn.q_norm")), positions)
            if i < 24:
                k = linear(z, "self_attn.k_proj").reshape(len(x), 2, -1)
                k = rotate(norm(k, weight("self_attn.k_norm")), positions)
                v = norm(linear(z, "self_attn.v_proj").reshape(len(x), 2, -1))
                if i in self.cache:
                    old_k, old_v = self.cache[i]
                    k = np.concatenate((old_k, k))
                    v = np.concatenate((old_v, v))
                self.cache[i] = (k, v) if full else (k[-512:].copy(), v[-512:].copy())
            else:
                k, v = shared[full]
            if i in (22, 23):
                shared[full] = k, v
            attended = attention(q, k, v, len(k) if full else 512)
            x += norm(linear(attended, "self_attn.o_proj"), weight("post_attention_layernorm"))
            z = norm(x, weight("pre_feedforward_layernorm"))
            hidden = gelu(linear(z, "mlp.gate_proj")) * linear(z, "mlp.up_proj")
            x += norm(linear(hidden, "mlp.down_proj"), weight("post_feedforward_layernorm"))
            del hidden
            gate = gelu(linear(x, "per_layer_input_gate")) * ple[:,i]
            x += norm(linear(gate, "per_layer_projection"), weight("post_per_layer_input_norm"))
            x *= unpack(w[prefix + "layer_scalar"])
        self.offset += len(ids)
        last = norm(x[-1], unpack(w["model.norm.weight"]))
        scores = np.concatenate([unpack(embed[j:j+8192]) @ last for j in range(0,len(embed),8192)])
        if not np.isfinite(scores).all():
            raise ValueError("Invalid logits")
        return int(scores.argmax())


class Tokenizer:
    def __init__(self, root):
        data = json.loads((root/"tokenizer.json").read_text())
        self.vocab = data["model"]["vocab"]
        self.added = {}
        for item in data["added_tokens"]:
            token = item["content"]
            self.vocab[token] = item["id"]
            self.added.setdefault(token[0], []).append(token)
        for group in self.added.values():
            group.sort(key=len, reverse=True)
        self.reverse = {i:t for t,i in self.vocab.items()}
        self.rank = {tuple(pair):i for i,pair in enumerate(data["model"]["merges"])}

    def bpe(self, text):
        parts = list(text)
        while len(parts) > 1:
            pair = min(zip(parts, parts[1:]), key=lambda p:self.rank.get(p, math.inf))
            if pair not in self.rank:
                break
            joined = []
            i = 0
            while i < len(parts):
                if tuple(parts[i:i+2]) == pair:
                    joined.append(''.join(pair))
                    i += 2
                else:
                    joined.append(parts[i])
                    i += 1
            parts = joined
        return [self.vocab[p] for p in parts]

    def encode(self, text):
        text = text.replace(" ", "▁")
        ids = []
        i = start = 0
        while i < len(text):
            token = next((s for s in self.added.get(text[i], ()) if text.startswith(s,i)), None)
            if token:
                ids.extend(self.bpe(text[start:i]))
                ids.append(self.vocab[token])
                i += len(token)
                start = i
            else:
                i += 1
        return ids + self.bpe(text[start:])

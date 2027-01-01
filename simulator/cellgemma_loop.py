"""Synchronous expression feedback prototype. No outcome reader or fitted rates."""
import gc
import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np

# Small, fixed subset of human ligand/receptor edges. One channel per forward pass.
CHANNELS = (("IFNG", "IFNGR1"), ("IL10", "IL10RA"), ("TNF", "TNFRSF1A"),
            ("IL6", "IL6R"), ("IL4", "IL4R"), ("IL7", "IL7R"))
EXPANDED_CHANNELS = (
    # 20 soluble channels
    ("IFNG", "IFNGR1"),
    ("IL10", "IL10RA"),
    ("TNF", "TNFRSF1A"),
    ("IL6", "IL6R"),
    ("IL4", "IL4R"),
    ("IL7", "IL7R"),
    ("IL1B", "IL1R1"),
    ("IL2", "IL2RA"),
    ("IL15", "IL15RA"),
    ("TGFB1", "TGFBR1"),
    ("HGF", "MET"),
    ("EGF", "EGFR"),
    ("VEGFA", "KDR"),
    ("CXCL12", "CXCR4"),
    ("CCL2", "CCR2"),
    ("CSF1", "CSF1R"),
    ("CSF2", "CSF2RA"),
    ("IFNB1", "IFNAR1"),
    ("OSM", "OSMR"),
    ("LIF", "LIFR"),
    # 11 contact-dependent channels
    ("CD40LG", "CD40"),
    ("TNFSF10", "TNFRSF10B"),
    ("TNFSF12", "TNFRSF12A"),
    ("FASLG", "FAS"),
    ("CD274", "PDCD1"),
    ("PDCD1LG2", "PDCD1"),
    ("CD80", "CD28"),
    ("CD86", "CD28"),
    ("ICAM1", "ITGAL"),
    ("JAG1", "NOTCH1"),
    ("DLL1", "NOTCH1"),
)
EXPANDED_CONTACT_ONLY = (False,) * 20 + (True,) * 11
CHANNEL_PRESETS = {
    "legacy6": (CHANNELS, (False,) * len(CHANNELS)),
    "tme31": (EXPANDED_CHANNELS, EXPANDED_CONTACT_ONLY),
}
MODES = ("off", "fixed", "exchange", "first_receives", "second_receives",
         "sender_permutation")
DEFAULT_MAX_NEW_TOKENS = 8192
SMOKE_MAX_NEW_TOKENS = 512
DEFAULT_SENDER_PERMUTATION_SEED = 1729


def transwell_mask_warning(assay, contact_only):
    """Return a warning message if transwell assay has no contact-only channels."""
    if assay not in ("direct", "transwell"):
        raise ValueError("assay must be 'direct' or 'transwell'")
    if assay != "transwell":
        return ""
    if contact_only is None or not np.asarray(contact_only, dtype=bool).any():
        return (
            "WARNING: assay='transwell' has no True entries in contact_only; "
            "no channels will be masked and transwell will match direct."
        )
    return ""


def messages(receiver, sender, pairs, subtract_autocrine=False):
    """Dimensionless RNA proxy. Rows of the adjacency matrix are receivers.

    When ``subtract_autocrine`` is True, returns ``np.maximum(0.0, hetero - auto)``
    where ``auto`` evaluates the same channels using ``receiver[lig]`` instead of
    ``sender[lig]``.
    """
    pairs = np.asarray(pairs)
    lig, rec = pairs.T
    a, b = sender[lig], receiver[rec]
    rec_term = b / (1 + b)
    hetero = (a / (1 + a)) * rec_term
    if not subtract_autocrine:
        return hetero
    r_lig = receiver[lig]
    auto = (r_lig / (1 + r_lig)) * rec_term
    return np.maximum(0.0, hetero - auto)


def rollout(initial, adjacency, pairs, respond, mode="exchange", steps=2,
            top_k_channels=1, assay="direct", contact_only=None,
            subtract_autocrine=False,
            sender_permutation_seed=DEFAULT_SENDER_PERMUTATION_SEED,
            min_expr_gate=0.0, coupling_gain=1.0):
    """respond(receiver, channel) returns a residual vector on that receiver's panel."""
    start = np.asarray(initial, dtype=float)
    graph = np.array(adjacency, dtype=float, copy=True)
    pairs = np.asarray(pairs)
    if assay not in ("direct", "transwell"):
        raise ValueError("assay must be 'direct' or 'transwell'")
    if not isinstance(subtract_autocrine, (bool, np.bool_)):
        raise ValueError("subtract_autocrine must be a bool")
    if isinstance(sender_permutation_seed, bool) or (
            sender_permutation_seed is not None
            and not isinstance(sender_permutation_seed, (int, np.integer))):
        raise ValueError("sender_permutation_seed must be an int or None")
    if (isinstance(min_expr_gate, (bool, np.bool_))
            or not isinstance(min_expr_gate, (int, float, np.number))
            or not np.isfinite(min_expr_gate) or min_expr_gate < 0.0):
        raise ValueError("min_expr_gate must be a finite float >= 0.0")
    min_expr_gate = float(min_expr_gate)
    if (isinstance(coupling_gain, (bool, np.bool_))
            or not isinstance(coupling_gain, (int, float, np.number))
            or not np.isfinite(coupling_gain) or coupling_gain <= 0.0):
        raise ValueError("coupling_gain must be a finite float > 0.0")
    coupling_gain = float(coupling_gain)
    if top_k_channels is not None and (isinstance(top_k_channels, bool)
                                       or not isinstance(top_k_channels, int)
                                       or top_k_channels < 1):
        raise ValueError("top_k_channels must be a positive int or None")
    if (start.ndim != 2 or len(start) < 2 or graph.shape != (len(start), len(start))
            or not np.isfinite(start).all() or np.any(start < 0)
            or not np.isfinite(graph).all() or np.any(graph < 0) or graph.trace()
            or pairs.ndim != 2 or pairs.shape[1] != 2 or not len(pairs)
            or pairs.dtype.kind not in "iu" or pairs.min() < 0 or pairs.max() >= start.shape[1]
            or mode not in MODES or not isinstance(steps, int) or steps < 1):
        raise ValueError("Invalid graph, state, channel indices or run settings")
    if contact_only is None:
        contact_mask = np.zeros(len(pairs), dtype=bool)
    else:
        contact_mask = np.asarray(contact_only, dtype=bool)
        if contact_mask.shape != (len(pairs),):
            raise ValueError("contact_only must have length equal to pairs")
    tw_warning = transwell_mask_warning(assay, contact_mask)
    if tw_warning:
        warnings.warn(tw_warning, UserWarning, stacklevel=2)
    if mode == "off":
        graph[:] = 0
    if mode.endswith("_receives"):
        if len(start) != 2:
            raise ValueError("One-way presets require two cells")
        graph[1 if mode == "first_receives" else 0] = 0
    sender_order = (
        np.random.default_rng(sender_permutation_seed).permutation(start.shape[1])
        if mode == "sender_permutation"
        else None
    )
    history, events = [start.copy()], []
    for step in range(steps):
        current = history[-1]
        senders = start if mode == "fixed" else current
        if sender_order is not None:
            senders = senders[:, sender_order]
        updated = current.copy()
        for i, row in enumerate(graph):
            active = np.flatnonzero(row)
            if not len(active):
                continue
            weights = row[active] / row[active].sum()
            signal = np.sum([w * messages(current[i], senders[j], pairs,
                                          subtract_autocrine=bool(subtract_autocrine))
                             for w, j in zip(weights, active)], axis=0)
            if assay == "transwell" and contact_mask.any():
                signal = signal.copy()
                signal[contact_mask] = 0.0
            if top_k_channels == 1:
                channel = int(np.argmax(signal))
                strength = float(signal[channel])
                if not strength:
                    continue
                delta = np.asarray(respond(current[i].copy(), channel), dtype=float)
                if delta.shape != current[i].shape or not np.isfinite(delta).all():
                    raise ValueError("Bad response shape or nonfinite value")
                step_delta = (coupling_gain * strength) * delta
                if min_expr_gate > 0.0:
                    step_delta = np.where(current[i] > min_expr_gate, step_delta, 0.0)
                updated[i] = np.maximum(0, current[i] + step_delta)
                if not np.isfinite(updated[i]).all():
                    raise ValueError("Nonfinite expression")
                events.append(dict(step=step+1, receiver=i, channel=channel, strength=strength,
                                   mean_change=float(np.abs(updated[i]-current[i]).mean())))
            else:
                pos = np.flatnonzero(signal > 0)
                if not len(pos):
                    continue
                selected = sorted((int(c) for c in pos),
                                  key=lambda c: (-float(signal[c]), c))
                if top_k_channels is not None:
                    selected = selected[:top_k_channels]
                strengths = [float(signal[c]) for c in selected]
                total_delta = np.zeros_like(current[i], dtype=float)
                for c, s in zip(selected, strengths):
                    delta = np.asarray(respond(current[i].copy(), c), dtype=float)
                    if delta.shape != current[i].shape or not np.isfinite(delta).all():
                        raise ValueError("Bad response shape or nonfinite value")
                    total_delta += (coupling_gain * s) * delta
                if min_expr_gate > 0.0:
                    total_delta = np.where(current[i] > min_expr_gate, total_delta, 0.0)
                updated[i] = np.maximum(0, current[i] + total_delta)
                if not np.isfinite(updated[i]).all():
                    raise ValueError("Nonfinite expression")
                events.append(dict(step=step+1, receiver=i, channel=selected[0],
                                   channels=selected, strength=float(sum(strengths)),
                                   strengths=strengths,
                                   mean_change=float(np.abs(updated[i]-current[i]).mean())))
        history.append(updated)
    return np.stack(history), events


def _rank_genes(names, x, top_n=1000):
    pos = np.flatnonzero(x > 0)
    ordered = sorted(pos, key=lambda i: (-float(x[i]), names[i]))[:top_n]
    return [names[i] for i in ordered]


def prompt_rank_diff(names, state_a, state_b, top_n=1000):
    """Compare top-n ranked gene lists produced by make_prompt's ranking rule."""
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
        raise ValueError("top_n must be a positive int")
    a = np.asarray(state_a, dtype=float)
    b = np.asarray(state_b, dtype=float)
    if a.ndim != 1 or b.ndim != 1 or len(a) != len(names) or len(b) != len(names):
        raise ValueError("state_a and state_b must be 1D arrays matching len(names)")
    list_a = _rank_genes(names, a, top_n=top_n)
    list_b = _rank_genes(names, b, top_n=top_n)
    max_len = max(len(list_a), len(list_b))
    rank_changes = sum(
        1 for idx in range(max_len)
        if (list_a[idx] if idx < len(list_a) else None)
        != (list_b[idx] if idx < len(list_b) else None)
    )
    set_a, set_b = set(list_a), set(list_b)
    set_overlap = len(set_a & set_b)
    union_size = len(set_a | set_b)
    jaccard = float(set_overlap / union_size) if union_size else 1.0
    return dict(rank_changes=rank_changes, set_overlap=set_overlap, jaccard=jaccard)


def make_prompt(names, state, baseline, description):
    # CellGemma's fixed residual task template from the checkpoint model card.
    def rank(x):
        return " ".join(_rank_genes(names, x, top_n=1000))
    return ("<bos><|turn>user\nExamine how the single-cell sample, captured in 'Source:', responds "
            "transcriptionally to the perturbation under the stated experimental "
            "conditions. You are given the dataset-wide average prediction in 'Mean "
            "Global prediction:' and you need to predict the residual from that mean "
            "to the true final expression.\n\n"
            f"{description}\n\nSource: {rank(state)}\n\nMean Global prediction: {rank(baseline)}\n"
            "Target: <turn|>\n<|turn>model\n")


def residual(text, lookup, baseline, weights, deduplicate=True):
    """NumPy inference for the public parse decoder in eval mode."""
    if deduplicate:
        groups = [[], []]
        seen = set()
        for t in text.split():
            if not t or t[0] not in "+-":
                continue
            gene = t[1:].upper()
            if gene not in lookup:
                continue
            idx = lookup[gene]
            if idx in seen:
                continue
            seen.add(idx)
            groups[0 if t[0] == "+" else 1].append(idx)
    else:
        groups = [[lookup[t[1:].upper()] for t in text.split()
                   if t.startswith(sign) and t[1:].upper() in lookup] for sign in "+-"]
    indices = groups[0] + groups[1]
    if not indices:
        raise ValueError("Generation contained no recognized signed genes")
    features = [[1-k, rank, len(groups[0]), len(groups[1]), *([0]*7), 1, baseline[i]]
                for k, group in enumerate(groups) for rank, i in enumerate(group)]
    x = np.asarray(features, dtype=np.float32)
    w = weights
    x = (x-w["bn0.running_mean"]) / np.sqrt(w["bn0.running_var"] + 1e-5)
    x = x*w["bn0.weight"] + w["bn0.bias"]
    for layer in (1, 3, 5, 7):
        x = x @ w[f"mlp.{layer}.weight"].T + w[f"mlp.{layer}.bias"]
        if layer != 7:
            x = np.maximum(0, x)
    x = x.ravel()
    safe = baseline[indices] + 1e-6
    values = np.where(x > 0, x, safe*np.expm1(np.minimum(0, x)/safe)) + 1e-6
    result = np.zeros_like(baseline, dtype=float)
    for i, v in zip(indices, values):
        result[i] = v
    return result


class Response:
    def __init__(self, names, means, descriptions, weights, generate, channels=CHANNELS,
                 cache_path=None):
        self.names = names
        self.index = {g: i for i, g in enumerate(names) if g in means}
        self.mean = np.array([means.get(g, 0.) for g in names])
        self.descriptions, self.weights, self.generate = descriptions, weights, generate
        self.channels = tuple(channels)
        # A prompt alone cannot identify the generation settings. Keep legacy
        # unversioned files intact and only export calls used in this run.
        self.cache = {}
        self._saved = {}
        self.cache_path = None
        if cache_path is not None:
            config = getattr(generate, "cache_config", None)
            if not config:
                raise ValueError("Disk caching requires generate.cache_config")
            stamp = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:24]
            base = Path(cache_path)
            self.cache_path = base.with_name(f"{base.stem}.{stamp}{base.suffix}")
            if self.cache_path.is_file():
                self._saved = json.loads(self.cache_path.read_text(encoding="utf-8"))
                print(f"Found {len(self._saved)} saved prompts in {self.cache_path}", flush=True)

    def _save_cache(self):
        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_path.with_suffix(self.cache_path.suffix + ".tmp")
            tmp.write_text(json.dumps(self._saved), encoding="utf-8")
            tmp.replace(self.cache_path)

    def __call__(self, state, channel):
        ligand = self.channels[channel][0]
        baseline = np.maximum(0, state + self.mean)
        kg = self.descriptions[ligand]
        desc = kg if kg.split()[0] == ligand else ligand + "\n" + kg
        prompt = make_prompt(self.names, state, baseline, desc)
        key = hashlib.sha256(prompt.encode()).hexdigest()
        if key in self._saved:
            self.cache[key] = self._saved[key]
        elif key not in self.cache:
            print("Generating", ligand, key[:10], flush=True)
            t0 = time.monotonic()
            out = self.generate(prompt)
            elapsed = time.monotonic() - t0
            self.cache[key] = out
            if self.cache_path is not None:
                self._saved[key] = out
                self._save_cache()
            print(f"  done {ligand} {key[:10]}: {out.get('tokens', '?')} tokens, "
                  f"truncated={out.get('truncated')} ({elapsed:.1f}s)", flush=True)
        # Only feed back the perturbation-specific residual. Repeatedly adding
        # the dataset-wide shift would confound communication with shared drift.
        return residual(self.cache[key]["text"], self.index, baseline, self.weights)


def truncation_summary(cache):
    """Summarize truncated generations, token lengths, and repetition in Response.cache."""
    truncated_keys = sorted(k for k, v in cache.items() if v.get("truncated"))
    count = len(truncated_keys)
    repetition_stopped = sum(1 for v in cache.values() if v.get("stopped_by_repetition"))
    max_tokens = max((int(v.get("tokens", 0)) for v in cache.values()), default=0)
    ratios = []
    for v in cache.values():
        text = v.get("text")
        if isinstance(text, str):
            words = text.split()
            if words:
                ratios.append(len(set(words)) / len(words))
    min_unique_word_ratio = float(min(ratios)) if ratios else None
    warning = (
        f"WARNING: {count}/{len(cache)} unique generation(s) stopped without an end token "
        "and may have incomplete decoder ranks or gene counts."
        if count else ""
    )
    return dict(
        unique_calls=len(cache),
        truncated=count,
        truncated_keys=truncated_keys,
        repetition_stopped=repetition_stopped,
        warning=warning,
        max_tokens=max_tokens,
        min_unique_word_ratio=min_unique_word_ratio,
    )


def load_colab(limit=DEFAULT_MAX_NEW_TOKENS, four_bit=True):
    import torch
    import transformers
    from huggingface_hub import hf_hub_download, model_info
    from safetensors.numpy import load_file
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        StoppingCriteria,
        StoppingCriteriaList,
    )
    if not torch.cuda.is_available():
        raise RuntimeError("Choose a GPU runtime in Colab")
    model_id = "google/cellgemma-e4b"
    rev = model_info(model_id).sha
    def asset(name):
        return hf_hub_download(model_id, name, revision=rev)
    def read(name):
        return json.loads(Path(asset(name)).read_text())
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    options = {}
    if four_bit:
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=rev, device_map={"": 0}, dtype=dtype,
        low_cpu_mem_usage=True, **options).eval()
    stop = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<turn|>")]

    class RepetitionLoopStopper(StoppingCriteria):
        def __init__(self, prompt_len, min_new_tokens=256, check_every=64,
                     window_words=64, min_new_unique_ratio=0.35):
            self.prompt_len = int(prompt_len)
            self.min_new_tokens = int(min_new_tokens)
            self.check_every = int(check_every)
            self.window_words = int(window_words)
            self.min_new_unique_ratio = float(min_new_unique_ratio)
            self.triggered = False

        def __call__(self, input_ids, scores, **kwargs):
            n_new = int(input_ids.shape[1]) - self.prompt_len
            if n_new < self.min_new_tokens or n_new % self.check_every != 0:
                return False
            gen_ids = input_ids[0, self.prompt_len:].tolist()
            decoded = tokenizer.decode(gen_ids, skip_special_tokens=True)
            words = [w.upper() for w in decoded.split() if len(w) > 1 and w[0] in "+-"]
            if len(words) < self.window_words:
                return False
            prior = set(words[:-self.window_words])
            tail = words[-self.window_words:]
            newly_seen = set(tail) - prior
            if len(newly_seen) / len(tail) < self.min_new_unique_ratio:
                self.triggered = True
                return True
            return False

    @torch.inference_mode()
    def generate(prompt):
        inputs = None
        seq = None
        try:
            inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
            stopper = RepetitionLoopStopper(inputs.input_ids.shape[1])
            seq = model.generate(**inputs, do_sample=False, max_new_tokens=limit,
                                 eos_token_id=stop, pad_token_id=tokenizer.pad_token_id,
                                 stopping_criteria=StoppingCriteriaList([stopper]))
            tokens = seq[0, inputs.input_ids.shape[1]:].tolist()
            text = tokenizer.decode(tokens, skip_special_tokens=True).strip()
            return dict(text=text, tokens=len(tokens),
                        truncated=(not tokens) or (tokens[-1] not in stop),
                        stopped_by_repetition=bool(stopper.triggered))
        finally:
            del inputs, seq
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    generate.cache_config = dict(
        model=model_id, revision=rev, limit=int(limit), four_bit=bool(four_bit),
        dtype=str(dtype), decoding="greedy-repetition-v1", torch=torch.__version__,
        transformers=transformers.__version__,
    )
    return (rev, read("decoders/parse/mean_delta_global.json"), read("kg_sentences.json"),
            load_file(asset("decoders/parse/model.safetensors")), generate)


def _validate_payload(payload):
    x = np.asarray(payload["cpm_log"], dtype=float)
    names = payload["symbols"]
    if (x.shape != (2, len(names)) or len(names) != len(payload["ids"])
            or len(set(payload["ids"])) != len(names) or not np.isfinite(x).all()
            or (x < 0).any() or not np.allclose(np.expm1(x).sum(1), 1e6)):
        raise ValueError("Expected two complete day-zero log1p CPM profiles")
    panel = np.flatnonzero([bool(g) for g in names])
    if len(set(names[i] for i in panel)) != len(panel):
        raise ValueError("Duplicate mapped symbols")
    return x, names, panel


def prepare(payload):
    """Keep all features. The packed symbol list marks ambiguous/unmapped IDs with ''."""
    x, names, panel = _validate_payload(payload)
    pairs = np.array([[names.index(a), names.index(b)] for a, b in CHANNELS])
    return x, panel, pairs


def prepare_channels(payload, preset="tme31"):
    """Validate payload and return active channels and contact flags for a preset."""
    x, names, panel = _validate_payload(payload)
    if preset not in CHANNEL_PRESETS:
        raise ValueError(f"Unknown channel preset: {preset!r}")
    chan_list, contact_flags = CHANNEL_PRESETS[preset]
    symbol_to_idx = {s: i for i, s in enumerate(names) if s}
    pair_rows, active_channels, active_contact = [], [], []
    for (lig, rec), is_contact in zip(chan_list, contact_flags):
        if lig in symbol_to_idx and rec in symbol_to_idx:
            pair_rows.append([symbol_to_idx[lig], symbol_to_idx[rec]])
            active_channels.append((lig, rec))
            active_contact.append(bool(is_contact))
    if not pair_rows:
        raise ValueError(f"No channels from preset {preset!r} matched payload symbols")
    return x, panel, np.array(pair_rows), tuple(active_channels), tuple(active_contact)


def simulate(payload, backend, steps=2, modes=MODES, top_k_channels=1,
             assay="direct", contact_only=None, subtract_autocrine=False,
             sender_permutation_seed=DEFAULT_SENDER_PERMUTATION_SEED,
             min_expr_gate=0.0, coupling_gain=1.0):
    x, panel, pairs = prepare(payload)
    def respond(state, channel):
        update = np.zeros_like(state)
        update[panel] = backend(state[panel], channel)
        return update
    trajectories, log = {}, []
    for mode in modes:
        history, events = rollout(
            x, [[0, 1], [1, 0]], pairs, respond,
            mode=mode, steps=steps, top_k_channels=top_k_channels,
            assay=assay, contact_only=contact_only,
            subtract_autocrine=subtract_autocrine,
            sender_permutation_seed=sender_permutation_seed,
            min_expr_gate=min_expr_gate,
            coupling_gain=coupling_gain,
        )
        trajectories[mode] = history
        for e in events:
            ligand, receptor = CHANNELS[e["channel"]]
            log.append(dict(mode=mode, ligand=ligand, receptor=receptor, **e))
    return trajectories, log

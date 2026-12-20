"""Greedy A549 inference using the bundled Tahoe inputs and decoder."""
import hashlib
import json
from expression import decode
import argparse
from pathlib import Path
import numpy as np
from cell_cpu import Tokenizer, Model

ROOT = Path.home() / "Downloads/cellgemma-e4b"
EXAMPLE = "Drug name: Panobinostat\nDrug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1\nConcentration: 0.5 uM"


def prepare(root, index, treatment, profile=None):
    if type(index) is not int or not 0 <= index < 100:
        raise ValueError("Choose a control from 0 to 99")
    data = json.loads((root/"controls_sample.json").read_text())["tahoe"]
    genes = [g.upper() for g in data["genes"]]
    control = np.array(data["cells"][index]["expression"], dtype='f')
    if profile is not None:
        if not isinstance(profile, dict) or set(profile) != set(genes):
            raise ValueError("Expected the exact Tahoe gene panel")
        control = np.array([profile[g] for g in genes], dtype="f")
        if control.ndim != 1:
            raise ValueError("Each gene needs one expression value")
        if not np.isfinite(control).all() or np.any(control < 0) or not control.any():
            raise ValueError("Expected finite nonnegative Tahoe expression")
    shifts = json.loads((root/"decoders/tahoe/mean_delta_global.json").read_text())
    shifts = {k.upper(): v for k,v in shifts.items()}
    baseline = np.maximum(0, control + np.array([shifts[g] for g in genes], dtype='f'))

    def top(values):
        return " ".join(genes[i] for i in np.argsort(values)[::-1][:1000] if values[i]>0)

    preamble = ("Examine how the single-cell sample, captured in 'Source:', responds "
                "transcriptionally to the perturbation under the stated experimental "
                "conditions. You are given the dataset-wide average prediction in 'Mean "
                "Global prediction:' and you need to predict the residual from that mean "
                "to the true final expression.")
    prompt = (f"<bos><|turn>user\n{preamble}\n\n{treatment}\n\nSource: {top(control)}\n\n"
              f"Mean Global prediction: {top(baseline)}\nTarget: <turn|>\n<|turn>model\n")
    return genes,control,baseline,prompt


def report(root, prepared, index, treatment, tokens, tokenizer, custom=False):
    genes, control, baseline, prompt = prepared
    stops = {1, tokenizer.vocab["<turn|>"]}
    stopped = bool(tokens and tokens[-1] in stops)
    pieces = [tokenizer.reverse[i] for i in tokens if i not in stops]
    text = "".join(pieces).replace("▁", " ").strip()
    prediction, changed, rejected = decode(root, genes, baseline, text)
    revision = json.loads((root / ".snapshot.json").read_text())["sha"]
    return {
        "model": "google/cellgemma-e4b", "revision": revision,
        "dataset": "tahoe", "control": "custom" if custom else index,
        "treatment": treatment, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "method": "greedy, float32 CPU, BF16 checkpoint",
        "finish_reason": "stop" if stopped else "length",
        "token_ids": tokens, "generated": text, "rejected": rejected,
        "genes": genes, "input": control.tolist(), "baseline": baseline.tolist(),
        "prediction": prediction.tolist(), "ranked_indices": changed,
    }


def predict(root, index, treatment, limit, profile=None, progress=print):
    if type(limit) is not int or not 2 <= limit <= 8192:
        raise ValueError("Output budget must be 2 to 8192 tokens")
    if not treatment.strip() or len(treatment) > 2000 or "<" in treatment:
        raise ValueError("Provide a Tahoe perturbation without chat markup")
    prepared = prepare(root, index, treatment, profile)
    tokenizer = Tokenizer(root)
    ids = tokenizer.encode(prepared[-1])
    progress(f"Prompt contains {len(ids)} tokens")
    model = Model(root)
    output = []
    for _ in range(limit):
        token = model.step(ids, progress)
        ids = [token]
        output.append(token)
        progress(f"Generated {len(output)} of {limit} tokens")
        if token in (1, tokenizer.vocab["<turn|>"]):
            break
    return report(root, prepared, index, treatment, output, tokenizer, profile is not None)


def render(result, destination):
    template = Path(__file__).with_name("cell_app.html").read_text()
    before, tail = template.split('<section id="controls">')
    html = before + '<section id="result" hidden>' + tail.split('<section id="result" hidden>')[1]
    html = html.split("async function poll()")[0]
    payload = json.dumps(result, allow_nan=False).replace("<", r"\u003c")
    html += f"show({payload});</script></html>"
    temporary = destination.with_suffix(".html.tmp")
    temporary.write_text(html)
    temporary.replace(destination)


def save(result, destination):
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, allow_nan=False))
    temporary.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--tokens", type=int, default=12)
    parser.add_argument("--treatment", default=EXAMPLE)
    parser.add_argument("--profile", type=Path, help="JSON object mapping all Tahoe genes to normalized values")
    parser.add_argument("--output", type=Path, default=Path("prediction.json"))
    args = parser.parse_args()
    profile = json.loads(args.profile.read_text()) if args.profile else None
    result = predict(ROOT, args.index, args.treatment, args.tokens, profile,
                     lambda line: print(line, flush=True))
    save(result, args.output)
    render(result, args.output.with_suffix(".html"))
    print(result["finish_reason"], result["generated"])

"""CPU inference for the pinned ReactionT5v2 checkpoints, without local project imports."""
import hashlib
import math
import os
from pathlib import Path
import sys

from .chem import canonical, components, similarity
from .core import gather

MODELS = {
    "forward": (
        "sagawa/ReactionT5v2-forward-USPTO_MIT",
        "260cf4aa7e6f55b1a9db1e328f48701cd3fd7cfc",
        "b5fdde934cb203742547527154c3af33560a143e606118dcea81076f0e4ab458",
    ),
    "retro": (
        "sagawa/ReactionT5v2-retrosynthesis-USPTO_50k",
        "7b16838295ddb6174481105bc78bd699181acf1f",
        "799c3289e2d0416f63dc0fbb761136d02893e4a427c0c729001f9456cf2f0653",
    ),
}


def model_path(direction, model_dir):
    repo, revision, expected = MODELS[direction]
    if model_dir is None:
        from huggingface_hub import snapshot_download
        path = Path(snapshot_download(
            repo_id=repo, revision=revision,
            allow_patterns=["config.json", "generation_config.json", "model.safetensors",
                            "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"],
        ))
    else:
        path = Path(model_dir) / direction
    digest = hashlib.sha256()
    with (path / "model.safetensors").open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"{direction}: unexpected model weights in {path}")
    return path


class ReactionT5:
    def __init__(self, direction, model_dir=None, threads=4):
        os.environ.setdefault("USE_TF", "0")
        os.environ.setdefault("USE_FLAX", "0")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        torch.set_num_threads(threads)
        torch.manual_seed(0)
        self.torch = torch
        self.direction = direction
        path = model_path(direction, model_dir)
        kwargs = dict(local_files_only=True, trust_remote_code=False)
        self.tokenizer = AutoTokenizer.from_pretrained(path, **kwargs)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            path, use_safetensors=True, **kwargs
        ).eval()

    def prompt(self, side):
        return f"REACTANT:{side}REAGENT: " if self.direction == "forward" else side

    def encode(self, texts):
        return self.tokenizer(texts, padding=True, truncation=False,
                              return_tensors="pt", return_token_type_ids=False)

    def decode(self, sides, beams=5):
        """One first-beam string per already canonicalized source side."""
        tok = self.tokenizer
        batch = self.encode([self.prompt(s) for s in sides])
        if batch.input_ids.shape[1] > 512:
            raise ValueError("Encoder input exceeds 512 tokens; refusing to truncate")
        with self.torch.inference_mode():
            output = self.model.generate(
                **batch, num_beams=beams, num_return_sequences=beams, max_new_tokens=240,
                use_cache=True, do_sample=False, **({"early_stopping": True} if beams > 1 else {}),
            )
        first = []
        for ids in output[::beams].tolist():
            if tok.eos_token_id not in ids or tok.unk_token_id in ids:
                first.append("")
            else:
                text = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                first.append(text.replace(" ", "").removesuffix("."))
        return first

    def logp(self, pairs):
        """Mean teacher-forced log probability per target token, including EOS."""
        tok = self.tokenizer
        x = self.encode([self.prompt(a) for a, _ in pairs])
        y = self.encode([b for _, b in pairs])
        if max(x.input_ids.size(1), y.input_ids.size(1)) > 512:
            if len(pairs) == 1:
                return [None]
            return [self.logp([pair])[0] for pair in pairs]
        mask = y.attention_mask.bool()
        valid = (x.input_ids != tok.unk_token_id).all(1) & (y.input_ids != tok.unk_token_id).all(1)
        if not (y.input_ids.masked_fill(~mask, -1) == tok.eos_token_id).sum(1).eq(1).all():
            raise ValueError("Unexpected target EOS count")
        with self.torch.inference_mode():
            labels = y.input_ids.masked_fill(~mask, -100)
            logits = self.model(**x, labels=labels, use_cache=False).logits
            nll = self.torch.nn.functional.cross_entropy(
                logits.transpose(1, 2), labels, reduction="none", ignore_index=-100
            )
            means = (-nll.sum(1) / mask.sum(1)).tolist()
        return [v if ok and math.isfinite(v) else None for v, ok in zip(means, valid.tolist())]


def _predict_unique(model, sources, beams):
    items = sorted(set(sources), key=lambda s: (len(s), s))
    found = {}
    i = 0
    while i < len(items):
        length = len(items[i])
        size = (16 if length <= 115 else 8) if beams == 5 else (32 if length < 100 else 12)
        batch = items[i:i + size]
        found.update(zip(batch, model.decode(batch, beams), strict=True))
        i += len(batch)
    return found


def _likelihoods(model, candidates):
    jobs = {}
    for c in candidates:
        a, b = map(canonical, c.rxn.split(">>"))
        jobs[c.rxn] = (a, b) if model.direction == "forward" else (b, a)

    def width(rxn):
        return max(map(len, jobs[rxn]))

    ids = sorted(jobs, key=lambda r: (width(r), r))
    scores = {}
    i = 0
    while i < len(ids):
        w = width(ids[i])
        size = 32 if w < 95 else 16 if w < 155 else 8
        batch = ids[i:i + size]
        scores.update(zip(batch, model.logp([jobs[r] for r in batch]), strict=True))
        i += len(batch)
    for c in candidates:
        if model.direction == "forward":
            c.lf = scores[c.rxn]
        else:
            c.lr = scores[c.rxn]


def _cycles(model, candidates):
    # Reconstruct the invariant side by running the opposite model greedily.
    forward = model.direction == "forward"
    tasks = []
    for c in candidates:
        if (c.side == "reactants") == forward:
            a, b = c.rxn.split(">>")
            tasks.append((c, canonical(a if forward else b), b if forward else a))
    back = _predict_unique(model, (source for _, source, _ in tasks), 1)
    for c, source, target in tasks:
        try:
            result = components(back[source], generated=True)
        except (ValueError, RuntimeError):
            continue
        c.exact = components(target) == result
        c.cycle = similarity(result, target)


def infer(inputs, methods, model_dir=None, threads=4):
    """Infer from ID -> input only. Decode each distinct canonical side once."""
    print(f"Generating candidates for {len(inputs)} reactions", file=sys.stderr)
    pools = {}
    models = {}
    predictions = {}
    for direction, index in (("forward", 0), ("retro", 1)):
        if set(methods) == {"forward" if direction == "retro" else "retro"}:
            predictions[direction] = dict.fromkeys(inputs, "")
            continue
        model = models[direction] = ReactionT5(direction, model_dir, threads)
        sources = {i: canonical(rxn.split(">>")[index]) for i, rxn in inputs.items()}
        decoded = _predict_unique(model, sources.values(), 5)
        predictions[direction] = {i: decoded[s] for i, s in sources.items()}
    for key, raw in inputs.items():
        pools[key] = gather(raw, predictions["forward"][key], predictions["retro"][key])
    candidates = [c for pool in pools.values() for c in pool]
    print(f"Scoring {len(candidates)} candidates", file=sys.stderr)
    for direction, model in models.items():
        if set(methods) & {"v2", "both_ll", direction + "_ll", direction + "_side"}:
            _likelihoods(model, candidates)
        if "roundtrip" in methods:
            _cycles(model, candidates)
    return pools

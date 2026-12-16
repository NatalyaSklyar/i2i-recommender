import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch import nn

DAY = 86_400
TOP_K = 100
CONFIG = json.loads(Path("models/config.json").read_text())
HEADS = ("base", "list", "graph")


class Engine:
    def __init__(self, work, threads):
        self.work, self.threads = work, threads
        self.executable = work / "engine"

        def info(flag):
            return subprocess.check_output(
                [self.executable, flag], text=True
            ).splitlines()

        self.names = info("--features")
        self.extra = info("--extra")
        if self.names != CONFIG["features"] or self.extra != CONFIG["extra"]:
            raise ValueError("Feature order mismatch")
        width, size = map(int, info("--shape")[0].split())
        fields = [
            "user",
            "number",
            "anchor",
            "n",
            "rel",
            "cold",
            "seen",
            "raw_hits",
            "raw_size",
        ]
        self.dtype = np.dtype(
            [(k, "i4") for k in fields]
            + [
                ("ids", "i4", width),
                ("hits", "i4", width),
                ("x", "f4", (width, len(self.names))),
                ("extra", "f4", (TOP_K, len(self.extra))),
                ("views", "i4", TOP_K),
                ("saves", "i4", TOP_K),
            ]
        )
        if size != self.dtype.itemsize:
            raise ValueError("C++ and NumPy layouts differ")

    def batches(self, cutoff):
        command = [self.executable, self.work, str(self.threads), str(cutoff)]
        with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
            while raw := process.stdout.read(128 * self.dtype.itemsize):
                yield np.frombuffer(raw, dtype=self.dtype)
            if process.wait():
                raise RuntimeError("Candidate generation failed")


class Ranker(nn.Module):
    def __init__(self, head, params):
        super().__init__()
        width = params["width"]
        hidden = width // 2
        dropout = params["dropout"]
        n = len(CONFIG["features"]) + (len(CONFIG["extra"]) if head != "base" else 0)
        self.encode = nn.Sequential(
            nn.Linear(n, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, hidden),
            nn.SiLU(),
        )
        self.agg = nn.Sequential(
            nn.Linear(hidden * 3, 40),
            nn.SiLU(),
            nn.Dropout(dropout * 0.8),
            nn.Linear(40, 1),
        )
        self.base = nn.Linear(hidden, 1)
        self.register_buffer("mu", torch.zeros(n))
        self.register_buffer("sd", torch.ones(n))
        if head == "graph":
            self.secondary = nn.Sequential(
                nn.Linear(3 * hidden, 32), nn.SiLU(), nn.Linear(32, 2)
            )

    def forward(self, x, mask, aux=False):
        h = self.encode(((x - self.mu) / self.sd).clamp_(-6, 6))
        prefix = h[:, :TOP_K]
        keep = mask[:, :TOP_K, None]
        high = prefix.masked_fill(~keep, -1e3).amax(1, keepdim=True)
        mean = (prefix * keep).sum(1, keepdim=True) / keep.sum(
            1, keepdim=True
        ).clamp_min(1)
        context = torch.cat((h, h - high, h - mean), -1)
        score = (self.agg(context) + self.base(h)).squeeze(-1).masked_fill(~mask, -1e5)
        if aux:
            return score, self.secondary(context).masked_fill(~mask[:, :, None], -1e5)
        return score


def load(folder):
    models = {}
    for head in HEADS:
        models[head] = []
        for i, params in enumerate(CONFIG["params"]):
            model = Ranker(head, params)
            model.load_state_dict(
                torch.load(
                    folder / f"{head}{i}.pt", map_location="cpu", weights_only=True
                )
            )
            models[head].append(model.eval())
    return models


def score_ensemble(models, features, mask):
    valid = torch.from_numpy(mask)
    predictions = [model(features, valid) for model in models]
    return torch.stack(predictions).mean(0).numpy()


def score_stats(scores, mask):
    count = mask.sum(1, keepdims=True).clip(min=1)
    mean = np.where(mask, scores, 0).sum(1, keepdims=True) / count
    variance = np.where(mask, scores - mean, 0) ** 2
    variance = variance.sum(1, keepdims=True) / count
    return mean, np.sqrt(variance.clip(min=1e-4))


def rerank(models, features, extra, mask):
    extra = torch.from_numpy(np.arcsinh(extra).astype(np.float16)).float()
    inputs = torch.cat([features[:, :TOP_K], extra], dim=-1)
    scores = [score_ensemble(models[head], inputs, mask) for head in ("list", "graph")]
    return np.mean(scores, axis=0)


@torch.inference_mode()
def rank(rows, models):
    def column(name):
        return rows["x"][:, :, CONFIG["features"].index(name)]

    valid = np.arange(rows["ids"].shape[1]) < rows["n"][:, None]
    observed = valid & (column("i_events") > 0)
    features = torch.from_numpy(rows["x"].copy()).asinh_()
    base = score_ensemble(models["base"], features, observed)
    base[~observed] = -np.inf

    # Keep the refined top 100 comparable with the remaining candidates.
    mask = observed[:, :TOP_K]
    refined = rerank(models, features, rows["extra"], mask)
    refined[~mask] = -np.inf
    base_mean, base_std = score_stats(base[:, :TOP_K], mask)
    mean, std = score_stats(refined, mask)
    adjusted = base_mean + base_std * (refined - mean) / std
    scores = np.concatenate([adjusted, base[:, TOP_K:]], axis=1)

    # Items without events fill empty slots in order of location preference.
    floor = np.min(scores, axis=1, where=observed, initial=0, keepdims=True)
    location = 2 * column("same_location") + np.log1p(column("loc_visits"))
    fallback = floor - 2 + location / (1 + location)
    scores = np.where(valid & ~observed, fallback, scores)
    if not np.array_equal(np.isfinite(scores), valid):
        raise ValueError("Invalid candidate scores")
    return np.argsort(-scores, axis=1, kind="stable")[:, :TOP_K]

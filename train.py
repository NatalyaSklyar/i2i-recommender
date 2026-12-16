import shutil

import numpy as np
import torch
from torch.nn import functional as F

from model import CONFIG, DAY, HEADS, TOP_K, Ranker, load, rank
from selector import fit_selector

DISCOUNT = 1 / np.log2(np.arange(2, 12))
IDEAL = np.r_[0, DISCOUNT.cumsum()]


def snapshot(engine, t):
    parts = []
    for rows in engine.batches(t):
        matched = rows[rows["hits"][:, :TOP_K].any(1)]
        if not len(matched):
            continue
        parts.append(
            (
                torch.from_numpy(matched["x"][:, :TOP_K]).asinh().half(),
                torch.from_numpy(np.arcsinh(matched["extra"]).astype(np.float16)),
                torch.from_numpy(np.arange(TOP_K) < matched["n"][:, None]),
                torch.from_numpy(matched["hits"][:, :TOP_K].astype(bool)),
                torch.from_numpy(matched["rel"].astype("int64")),
                torch.from_numpy(matched["cold"].astype("int64")),
                torch.from_numpy(matched["views"].clip(max=15).astype("uint8")),
                torch.from_numpy((matched["saves"] > 0).astype("uint8")),
            )
        )
    path = engine.work / f"{t}.pt"
    torch.save(tuple(map(torch.cat, zip(*parts))), path)
    return torch.load(path, weights_only=True, mmap=True)


def list_loss(scores, targets, normalizer):
    log_probs = F.log_softmax(scores, dim=1)
    return (-(log_probs * targets).sum(1) / normalizer).mean()


def fit(head, params, batches, n_daily):
    torch.manual_seed(params["seed"])
    model = Ranker(head, params)
    aux = CONFIG.get(head, {}).get("aux", 0)

    def inputs(x, extra, indices):
        if head == "base":
            return x[indices].float()
        return torch.cat([x[indices], extra[indices]], dim=2).float()

    step = 32 if head == "base" else 48
    sample = torch.cat(
        [
            inputs(x, extra, slice(None, None, step))[mask[::step]]
            for x, extra, mask, *_ in batches
        ]
    )
    model.mu.copy_(sample.mean(0))
    model.sd.copy_(sample.std(0).clamp_min(0.04))
    del sample
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=params["lr"], weight_decay=0.01
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, params["epochs"], eta_min=0.00025
    )
    ideal = torch.tensor(IDEAL, dtype=torch.float32)
    for epoch in range(params["epochs"]):
        refine = epoch >= params["epochs"] - params["refine"]
        order = torch.randperm(len(batches))
        if refine:
            order = order[order < n_daily]
        for batch_id in order.tolist():
            x, extra, mask, contacts, rel, cold, views, saves = batches[batch_id]
            total = rel if head == "base" else rel + cold
            for indices in torch.randperm(len(x)).split(params["batch_size"]):
                optimizer.zero_grad(set_to_none=True)
                use_aux = aux > 0 and not refine
                output = model(inputs(x, extra, indices), mask[indices], use_aux)
                scores = output[0] if use_aux else output
                loss = list_loss(
                    scores, contacts[indices], ideal[total[indices].clamp(1, 10)]
                )
                if use_aux:
                    targets = (views[indices].float().log1p(), saves[indices].float())
                    for column, target in enumerate(targets):
                        weights = target.sum(1).clamp_min(1)
                        loss += aux * list_loss(output[1][..., column], target, weights)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                optimizer.step()
        schedule.step()
        print(head, params["seed"], epoch + 1, round(loss.item(), 5), flush=True)
    return model


def evaluate(engine, models):
    ndcg = recall = 0.0
    count = 0
    for d in [4, 3, 2, 1]:
        for rows in engine.batches(-d * DAY):
            n = rows["rel"] + rows["cold"]
            hits = np.take_along_axis(rows["hits"], rank(rows, models), axis=1)
            ndcg += ((hits[:, :10] @ DISCOUNT) / IDEAL[n.clip(max=10)]).sum()
            recall += (hits.sum(1) / n).sum()
            count += len(n)
    print(
        f"Queries {count}, NDCG@10 {ndcg / count:.6f}, Recall@100 {recall / count:.6f}"
    )


def train(engine, validate):
    folder = engine.work / ("validation" if validate else "trained")
    folder.mkdir(exist_ok=True)
    fit_selector(engine, range(22, 16, -1), engine.threads)
    shutil.copyfile(engine.work / "select.txt", folder / "select.txt")
    end = -4 * DAY if validate else 0
    dates = range(-16 * DAY, end - DAY + 1, DAY // 4)
    daily = [t for t in dates if t % DAY == 0]
    batches = [snapshot(engine, t) for t in daily + [t for t in dates if t % DAY]]
    for head in HEADS:
        for i, params in enumerate(CONFIG["params"]):
            model = fit(head, params, batches, len(daily))
            torch.save(model.state_dict(), folder / f"{head}{i}.pt")
    if validate:
        evaluate(engine, load(folder))

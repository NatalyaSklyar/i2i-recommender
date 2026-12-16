import argparse
import csv
import shutil
from pathlib import Path

import duckdb
import numpy as np
import torch

from model import Engine, load, rank
from prepare import prepare


def predict(engine, folder, data, extra, output=Path(".")):
    name = "requests_extra" if extra else "requests"
    requests = (
        duckdb.read_parquet(str(data / f"{name}.parquet"))
        .project("request_id")
        .fetchnumpy()["request_id"]
    )
    keys = sorted(requests)
    answers = {}
    shutil.copyfile(folder / "select.txt", engine.work / "select.txt")
    models = load(folder)
    for rows in engine.batches(0):
        top = rank(rows, models)[:, :10]
        item_ids = np.take_along_axis(rows["ids"], top, axis=1)
        for index, count, items in zip(rows["number"], rows["n"], item_ids):
            answers[keys[index]] = " ".join(map(str, items[:count]))
    if len(answers) != len(keys):
        raise ValueError("Missing or duplicate requests")
    path = output / ("answer_extra.csv" if extra else "answer.csv")
    tmp = path.with_suffix(".part")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["request_id", "item_ids"])
        writer.writerows((k, answers[k]) for k in requests)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["predict", "extra", "train", "validate"])
    parser.add_argument("--data", type=Path, default=Path("data/public_dataset"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--models", type=Path, default=Path("models"))
    args = parser.parse_args()
    torch.set_num_threads(min(3, args.threads))
    engine = Engine(Path("work"), args.threads)
    extra = args.command == "extra"
    prepare(args.data, engine.work, args.threads, extra)
    if args.command in ("predict", "extra"):
        predict(engine, args.models, args.data, extra)
    else:
        from train import train

        train(engine, args.command == "validate")


if __name__ == "__main__":
    main()

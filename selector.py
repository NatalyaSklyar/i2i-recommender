"""Fit the candidate stage on disjoint, older snapshots and check native inference."""

import json
import subprocess

import numpy as np

from model import DAY


def export_selector(engine, model, check_x):
    intermediate = engine.work / "select.json"
    model.save_model(str(intermediate), format="json")
    obj = json.loads(intermediate.read_text())
    scale, (bias,) = obj["scale_and_bias"]
    trees = obj["oblivious_trees"]
    with (engine.work / "select.txt").open("w") as out:
        print(len(trees), scale, bias, file=out)
        for tree in trees:
            splits = tree["splits"] or []
            print(len(splits), file=out)
            for split in splits:
                if split["split_type"] != "FloatFeature":
                    raise ValueError("Only numeric features are supported")
                print(split["float_feature_index"], split["border"], file=out)
            print(*tree["leaf_values"], file=out)
    expected = model.predict(check_x, prediction_type="RawFormulaVal")
    raw = subprocess.check_output(
        [engine.executable, engine.work, "1", "--score"], input=check_x.tobytes()
    )
    np.testing.assert_allclose(
        np.frombuffer(raw, dtype=np.float32), expected, atol=3e-5
    )


def fit_selector(engine, days, threads):
    from catboost import CatBoostClassifier, Pool

    subprocess.run(
        [
            engine.executable,
            engine.work,
            str(threads),
            "--sample",
            *[str(-i * DAY) for i in days],
        ],
        check=True,
    )
    arrays = [
        np.memmap(engine.work / f"sample{-i * DAY}.bin", dtype="f4", mode="r").reshape(
            -1, 2 + len(engine.names)
        )
        for i in days
    ]
    data = np.concatenate(arrays)
    x = data[:, 2:]
    print(
        f"Preselection fit on {len(data):,} examples, {int(data[:, 0].sum()):,} positives",
        flush=True,
    )
    model = CatBoostClassifier(
        loss_function="Logloss",
        iterations=125,
        learning_rate=0.165,
        depth=5,
        random_seed=2026,
        l2_leaf_reg=1,
        thread_count=threads,
        allow_writing_files=False,
        border_count=64,
        verbose=25,
    )
    pool = Pool(
        x,
        data[:, 0],
        weight=data[:, 1],
        feature_names=engine.names,
        thread_count=threads,
    )
    model.fit(pool)

    export_selector(engine, model, x[:: max(1, len(x) // 5000)])
    return model

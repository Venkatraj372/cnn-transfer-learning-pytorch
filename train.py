"""
Day 8 of 30 Days of AI: CNNs and transfer learning in PyTorch, on Fashion-MNIST.

1. MLP (Day 7 style) vs CNN on the same images
2. What the CNN learned: first-layer filters and feature maps
3. Transfer learning: pretrain on 5 clothing classes, then learn 5 NEW classes
   from only 10 / 50 / 200 labelled images each, three ways:
     - from scratch
     - feature extraction (freeze the pretrained conv layers, train a new head)
     - fine-tuning (start from pretrained weights, train everything at a low learning rate)

Run:  python train.py   (about 10 minutes on a laptop CPU; much faster with a GPU)
"""
import copy
import gzip
import json
import os
import time
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from models import MLP, SmallCNN, accuracy, fit, n_params, predict, sample_per_class

BASE = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
SOURCE = [0, 1, 2, 3, 4]      # pretraining task: tops, trousers, pullovers, dresses, coats
TARGET = [5, 6, 7, 8, 9]      # new task: sandals, shirts, sneakers, bags, ankle boots
SEEDS = [0, 1, 2]
torch.manual_seed(0)


def load():
    os.makedirs("data", exist_ok=True)
    arrays = {}
    for split, prefix in [("train", "train"), ("test", "t10k")]:
        for kind, offset in [("images", 16), ("labels", 8)]:
            name = f"{prefix}-{kind}-idx{3 if kind == 'images' else 1}-ubyte.gz"
            path = os.path.join("data", name)
            if not os.path.exists(path):
                urllib.request.urlretrieve(BASE + name, path)
            arrays[(split, kind)] = np.frombuffer(gzip.open(path).read(), dtype=np.uint8, offset=offset)
    to_x = lambda a: torch.tensor(a.reshape(-1, 1, 28, 28) / 255.0, dtype=torch.float32)
    to_y = lambda a: torch.tensor(a.astype(np.int64))
    return (to_x(arrays[("train", "images")]), to_y(arrays[("train", "labels")]),
            to_x(arrays[("test", "images")]), to_y(arrays[("test", "labels")]))


def subset(X, y, classes):
    """Keep only some classes and relabel them 0..k-1."""
    mask = torch.isin(y, torch.tensor(classes))
    remap = {c: i for i, c in enumerate(classes)}
    return X[mask], torch.tensor([remap[int(v)] for v in y[mask]])


def main():
    os.makedirs("plots", exist_ok=True)
    X_tr, y_tr, X_te, y_te = load()
    X_val, y_val = X_tr[55_000:], y_tr[55_000:]
    X_fit, y_fit = X_tr[:55_000], y_tr[:55_000]
    print(f"Fashion-MNIST: {len(X_fit):,} train / {len(X_val):,} validation / {len(X_te):,} test, 10 classes\n")
    results = {}

    # ---------------- 1. MLP vs CNN ----------------
    print("1) MLP vs CNN (Adam 1e-3, batch 128, 10 epochs)")
    rows, curves, trained = [], {}, {}
    for name, cls in [("MLP (2 hidden layers)", MLP), ("CNN (2 conv blocks)", SmallCNN)]:
        torch.manual_seed(0)
        model = cls()
        t0 = time.time()
        curves[name] = fit(model, X_fit, y_fit, epochs=10, X_val=X_val, y_val=y_val)
        test_acc = accuracy(model, X_te, y_te)
        rows.append({"model": name, "params": n_params(model), "val_acc": round(curves[name][-1], 4),
                     "test_acc": round(test_acc, 4), "train_seconds": round(time.time() - t0)})
        trained[name] = model
        print(f"   {name:<24}{n_params(model):>9,} params   val {curves[name][-1]:.4f}   TEST {test_acc:.4f}   "
              f"({rows[-1]['train_seconds']} s)")
    results["mlp_vs_cnn"] = rows
    cnn = trained["CNN (2 conv blocks)"]
    mlp = trained["MLP (2 hidden layers)"]

    # per-class accuracy: where does the CNN help most?
    p_cnn, p_mlp = predict(cnn, X_te), predict(mlp, X_te)
    per_class = []
    for c in range(10):
        m = y_te == c
        per_class.append({"class": CLASSES[c], "mlp": round(float((p_mlp[m] == c).float().mean()), 4),
                          "cnn": round(float((p_cnn[m] == c).float().mean()), 4)})
    results["per_class"] = per_class
    hardest = min(per_class, key=lambda r: r["cnn"])
    print(f"   Hardest class for the CNN: {hardest['class']} ({hardest['cnn']:.1%}); "
          f"mistaken most often for {CLASSES[int(torch.mode(p_cnn[(y_te == CLASSES.index(hardest['class'])) & (p_cnn != y_te)]).values)]}")

    # ---------------- 2. what the CNN learned ----------------
    W = cnn.features[0].weight.detach()[:, 0]          # 32 filters of 3×3
    fig, axes = plt.subplots(4, 8, figsize=(8, 4.2))
    for ax, w in zip(axes.ravel(), W):
        lim = float(w.abs().max())
        ax.imshow(w, cmap="RdBu", vmin=-lim, vmax=lim)
        ax.axis("off")
    fig.suptitle("All 32 first-layer filters (3×3): edge and stroke detectors")
    fig.tight_layout()
    fig.savefig("plots/conv1_filters.png", dpi=150)
    plt.close(fig)

    example = X_te[(y_te == 9).nonzero()[0, 0]]          # an ankle boot
    cnn.eval()
    with torch.no_grad():
        maps1 = cnn.features[:3](example[None])[0]       # after conv1 + BN + ReLU: 32×28×28
        maps2 = cnn.features[:7](example[None])[0]       # after conv2 + BN + ReLU: 64×14×14
    fig, axes = plt.subplots(3, 7, figsize=(10, 4.5))
    axes[0, 0].imshow(example[0], cmap="gray_r")
    axes[0, 0].set_title("input", fontsize=8)
    strongest1 = maps1.flatten(1).mean(1).argsort(descending=True)[:6]
    strongest2 = maps2.flatten(1).mean(1).argsort(descending=True)[:7]
    for ax, i in zip(axes[0, 1:], strongest1):
        ax.imshow(maps1[i], cmap="viridis")
        ax.set_title(f"layer 1, map {int(i)}", fontsize=8)
    for ax, i in zip(axes[1], strongest2):
        ax.imshow(maps2[i], cmap="viridis")
        ax.set_title(f"layer 2, map {int(i)}", fontsize=8)
    weakest2 = maps2.flatten(1).mean(1).argsort()[:7]
    for ax, i in zip(axes[2], weakest2):
        ax.imshow(maps2[i], cmap="viridis")
        ax.set_title(f"layer 2, map {int(i)}\n(quiet)", fontsize=8)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle("Feature maps for one ankle boot: each filter lights up on a different pattern")
    fig.tight_layout()
    fig.savefig("plots/feature_maps.png", dpi=150)
    plt.close(fig)

    # ---------------- 3. transfer learning ----------------
    print("\n3) Transfer learning")
    Xs_tr, ys_tr = subset(X_fit, y_fit, SOURCE)
    Xs_val, ys_val = subset(X_val, y_val, SOURCE)
    torch.manual_seed(0)
    pretrained = SmallCNN(n_classes=5)
    fit(pretrained, Xs_tr, ys_tr, epochs=6, X_val=Xs_val, y_val=ys_val)
    print(f"   Pretrained on {len(Xs_tr):,} images of {', '.join(CLASSES[c] for c in SOURCE)}: "
          f"val acc {accuracy(pretrained, Xs_val, ys_val):.4f}")

    Xt_pool, yt_pool = subset(X_fit, y_fit, TARGET)
    Xt_te, yt_te = subset(X_te, y_te, TARGET)
    print(f"   New task: {', '.join(CLASSES[c] for c in TARGET)} (test set {len(Xt_te):,} images)")

    def run(method, n, seed):
        idx = torch.tensor(sample_per_class(yt_pool.numpy(), n, seed))
        X, y = Xt_pool[idx], yt_pool[idx]
        torch.manual_seed(seed)
        if method == "From scratch":
            model = SmallCNN(n_classes=5)
            params, lr = None, 1e-3
        else:
            model = copy.deepcopy(pretrained)
            model.head[-1] = nn.Linear(128, 5)                 # new output layer for the new classes
            if method == "Feature extraction (frozen)":
                for p in model.features.parameters():
                    p.requires_grad = False
                params, lr = [p for p in model.parameters() if p.requires_grad], 1e-3
            else:                                              # fine-tuning: everything trains, gently
                params, lr = None, 3e-4
        # same number of gradient steps regardless of dataset size
        epochs = max(10, int(2000 / max(1, len(X) // 32)))
        fit(model, X, y, epochs=epochs, lr=lr, batch_size=32, params=params, seed=seed)
        if method == "Feature extraction (frozen)":
            model.features.eval()                              # keep frozen BN statistics
        return accuracy(model, Xt_te, yt_te)

    methods = ["From scratch", "Feature extraction (frozen)", "Fine-tuning"]
    budgets = [10, 50, 200]
    transfer = []
    print(f"   {'Labelled images per class':<28}" + "".join(f"{m:>30}" for m in methods))
    for n in budgets:
        accs = {m: [run(m, n, s) for s in SEEDS] for m in methods}
        row = {"per_class": n, **{m: {"mean": round(float(np.mean(a)), 4), "std": round(float(np.std(a)), 4)}
                                   for m, a in accs.items()}}
        transfer.append(row)
        print(f"   {n:<28}" + "".join(f"{np.mean(accs[m]):>23.4f} ± {np.std(accs[m]):.3f}" for m in methods))
    torch.manual_seed(0)
    full = SmallCNN(n_classes=5)
    fit(full, Xt_pool, yt_pool, epochs=6)
    full_acc = accuracy(full, Xt_te, yt_te)
    print(f"   Reference: from scratch with ALL {len(Xt_pool):,} labelled images: {full_acc:.4f}")
    results["transfer"] = {"source_classes": [CLASSES[c] for c in SOURCE],
                           "target_classes": [CLASSES[c] for c in TARGET],
                           "results": transfer, "scratch_all_data": round(full_acc, 4),
                           "target_train_pool": len(Xt_pool)}

    # ---------------- plots ----------------
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, h in curves.items():
        ax.plot(range(1, 11), h, "o-", ms=3, label=name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy")
    ax.set_title("Same data, same optimiser: MLP vs CNN")
    ax.legend()
    fig.tight_layout()
    fig.savefig("plots/mlp_vs_cnn.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    colours = {"From scratch": "#999999", "Feature extraction (frozen)": "#4C72B0", "Fine-tuning": "#55A868"}
    for m in methods:
        means = [r[m]["mean"] for r in transfer]
        stds = [r[m]["std"] for r in transfer]
        ax.errorbar(budgets, means, yerr=stds, marker="o", capsize=3, label=m, color=colours[m])
    ax.axhline(full_acc, color="black", ls=":", lw=1, label=f"Scratch, all {len(Xt_pool):,} images")
    ax.set_xscale("log")
    ax.set_xticks(budgets, [str(b) for b in budgets])
    ax.set_xlabel("Labelled training images per new class")
    ax.set_ylabel("Test accuracy on the 5 new classes")
    ax.set_title("Transfer learning: pretrained on tops/trousers/dresses → shoes/bags/shirts")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig("plots/transfer_learning.png", dpi=150)
    plt.close(fig)

    torch.save(cnn.state_dict(), "cnn_fashion_mnist.pt")
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved results.json, plots/ and cnn_fashion_mnist.pt")


if __name__ == "__main__":
    main()

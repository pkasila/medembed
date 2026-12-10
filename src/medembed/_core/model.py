"""Internal core helpers. Public compatibility imports remain in :mod:`medembed.core`."""

import numpy as np
from PIL import Image
from scipy.optimize import minimize
from scipy.special import expit


def normalized(features):
    return features / np.linalg.norm(features, axis=-1, keepdims=True)


def load_encoder(config, device):
    import open_clip
    import torch
    from huggingface_hub import snapshot_download

    torch.set_num_threads(2)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this runtime")
    snapshot = snapshot_download(
        config["model"],
        revision=config["revision"],
        allow_patterns=[
            "open_clip_config.json",
            "open_clip_pytorch_model.bin",
            "tokenizer*.json",
            "special_tokens_map.json",
            "vocab.txt",
        ],
    )
    model, transform = open_clip.create_model_from_pretrained(
        f"local-dir:{snapshot}",
        device=device,
    )
    tokenizer = open_clip.get_tokenizer(f"local-dir:{snapshot}")
    return model.eval(), transform, tokenizer


def encode_images(model, transform, paths, device):
    import torch

    tensors = []
    for path in paths:
        with Image.open(path) as image:
            tensors.append(transform(image.convert("RGB")))
    with torch.inference_mode():
        features = model.encode_image(torch.stack(tensors).to(device), normalize=True)
    return features.cpu().numpy()


def encode_prompts(model, tokenizer, config, device):
    import torch

    prompts = []
    for short, positive, negative in config["prompts"].values():
        prompts.extend(
            (
                f"Chest X-ray with {short}.",
                f"Chest X-ray without {short}.",
                f"Chest X-ray showing {positive}.",
                f"Chest X-ray showing {negative}.",
            )
        )
    with torch.inference_mode():
        prototypes = model.encode_text(tokenizer(prompts).to(device), normalize=True)
    prototypes = prototypes.cpu().numpy().reshape(len(config["prompts"]), 2, 2, -1)
    return prototypes[:, 0, 0] - prototypes[:, 0, 1], prototypes[:, 1, 0] - prototypes[:, 1, 1]


def objective(weights, x, y, penalty):
    logits = x @ weights
    known = y >= 0
    residual = np.where(known, expit(logits) - y, 0)
    count = max(known.sum(), 1)
    loss = np.where(known, np.logaddexp(0, logits) - y * logits, 0).sum() / count
    return loss + 0.5 * penalty * np.square(
        weights
    ).sum(), x.T @ residual / count + penalty * weights


def fit_steps(start, x, y, rate, penalty, batch_size, epochs, seed):
    generator = np.random.default_rng(seed)
    weights = start.copy()
    snapshots = {}
    for epoch in range(1, max(epochs) + 1):
        order = generator.permutation(len(x))
        for offset in range(0, len(x), batch_size):
            batch = order[offset : offset + batch_size]
            _, gradient = objective(weights, x[batch], y[batch], penalty)
            weights -= rate * gradient
        if epoch in epochs:
            snapshots[epoch] = weights.copy()
    return snapshots


def fit_converged(start, x, y, penalty):
    def evaluate(flat):
        loss, gradient = objective(flat.reshape(start.shape), x, y, penalty)
        return loss, gradient.ravel()

    result = minimize(
        evaluate,
        start.ravel(),
        method="L-BFGS-B",
        jac=True,
        options={"gtol": 1e-9, "ftol": 1e-15, "maxiter": 2000},
    )
    if not np.isfinite(result.fun) or np.max(np.abs(result.jac)) > 1e-5:
        raise RuntimeError(f"Convergence check failed: {result.message}")
    return result.x.reshape(start.shape)


def with_bias(x):
    return np.column_stack((x, np.ones(len(x))))


def initialization(short, seed):
    text = short.T.astype(np.float64)
    random = np.random.default_rng(seed).normal(size=short.shape)
    random = normalized(random) * np.linalg.norm(short, axis=1, keepdims=True)
    return {
        "random": np.vstack((random.T, np.zeros(text.shape[1]))),
        "text": np.vstack((text, np.zeros(text.shape[1]))),
    }


def permuted_start(short, seed):
    shift = np.random.default_rng(seed + 700).integers(1, len(short))
    permuted = normalized(np.roll(short, shift, axis=0))
    permuted *= np.linalg.norm(short, axis=1, keepdims=True)
    return np.vstack((permuted.T, np.zeros(len(short))))

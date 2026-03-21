#!/usr/bin/env python3
"""
Build t5_embeddings.pkl for Cosmos Policy–style LIBERO datasets.

Scans *_demo.hdf5 under --success-only-dir; each filename
  <stem>_demo.hdf5 → language line stem.replace("_", " ")
(same convention as LIBERODataset / convert_lerobot_cosmos.py).

Embeddings: mean-pooled T5 encoder last hidden state (matches common Cosmos usage).
Requires: pip install torch transformers

Example:
  python demo_collection/build_cosmos_t5_embeddings.py \\
    --success-only-dir /path/to/data_gen/0316_verb_color/cosmos_dataset/success_only/0316_verb_color
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description="T5 embeddings for Cosmos LIBERO HDF5 tasks")
    ap.add_argument(
        "--success-only-dir",
        type=Path,
        required=True,
        help="Directory containing *_demo.hdf5 (e.g. .../success_only/<suite>).",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Default: <success-only-dir>/t5_embeddings.pkl",
    )
    ap.add_argument(
        "--model",
        type=str,
        default="google/t5-v1_1-base",
        help="T5 encoder model (Cosmos often uses v1.1 base-scale encoders).",
    )
    ap.add_argument("--max-length", type=int, default=128)
    args = ap.parse_args()
    d = args.success_only_dir.resolve()
    if not d.is_dir():
        print(f"ERROR: not a directory: {d}", file=sys.stderr)
        sys.exit(1)

    h5s = sorted(d.glob("*_demo.hdf5"))
    if not h5s:
        print(f"ERROR: no *_demo.hdf5 under {d}", file=sys.stderr)
        sys.exit(1)

    instructions: list[str] = []
    for h in h5s:
        if not h.name.endswith("_demo.hdf5"):
            continue
        stem = h.name[: -len("_demo.hdf5")]
        text = stem.replace("_", " ").strip()
        if text:
            instructions.append(text)
    unique = sorted(set(instructions))
    if not unique:
        print("ERROR: could not parse task names from HDF5 filenames", file=sys.stderr)
        sys.exit(1)

    try:
        import torch
        from transformers import AutoTokenizer, T5EncoderModel
    except ImportError:
        print(
            "ERROR: need torch and transformers. Try:\n  pip install torch transformers",
            file=sys.stderr,
        )
        sys.exit(1)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = T5EncoderModel.from_pretrained(args.model)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    out_dict: dict[str, object] = {}
    emb_dim = int(model.config.d_model)

    with torch.no_grad():
        for text in unique:
            batch = tokenizer(
                text,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.max_length,
            ).to(device)
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            vec = pooled.cpu().numpy().astype("float32")[0]
            out_dict[text] = vec

    out_path = (args.output or (d / "t5_embeddings.pkl")).resolve()
    # Flat dict (instruction str -> float32 vector) for drop-in use like libero_t5_embeddings.pkl
    with open(out_path, "wb") as f:
        pickle.dump(out_dict, f)

    meta_path = out_path.with_name("t5_embeddings_meta.json")
    try:
        import json

        with open(meta_path, "w") as f:
            json.dump(
                {
                    "model_name": args.model,
                    "embedding_dim": emb_dim,
                    "num_tasks": len(out_dict),
                    "keys": list(out_dict.keys()),
                },
                f,
                indent=2,
            )
    except OSError:
        pass

    print(f"Wrote {out_path} (flat pickle: dict[str, ndarray])")
    print(f"  tasks={len(out_dict)}, dim={emb_dim}, model={args.model}")


if __name__ == "__main__":
    main()

"""Generate a Llama 3.1 layer-0 Q/K/V fixture from local weights and text."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys

import numpy as np


DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATASET_FILE = "wikitext-2-raw-v1/test-00000-of-00001.parquet"


def load_stream(tokenizer, text_path):
    if text_path is not None:
        text = text_path.read_bytes()
        return tokenizer.encode(text.decode("utf-8"), bos=False, eos=False), {
            "source": "local UTF-8 text", "source_sha256": sha256(text).hexdigest(),
        }
    from huggingface_hub import hf_hub_download
    from pyarrow.parquet import read_table

    source = Path(hf_hub_download(
        "Salesforce/wikitext", DATASET_FILE, repo_type="dataset",
        revision=DATASET_REVISION, token=False,
    ))
    rows = read_table(source, columns=["text"])["text"].to_pylist()
    tokens = []
    for row in rows:
        if row.strip():
            tokens.extend(tokenizer.encode(row, bos=False, eos=True))
    return tokens, {
        "source": "Salesforce/wikitext",
        "dataset_revision": DATASET_REVISION,
        "dataset_file": DATASET_FILE,
        "source_sha256": sha256(source.read_bytes()).hexdigest(),
        "tokenization": "one EOS per nonempty row",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cerium", type=Path, required=True)
    parser.add_argument("--text", type=Path, help="Use local UTF-8 text instead of the pinned WikiText-2 test split")
    parser.add_argument("--output", type=Path, required=True, help="Output .npz file")
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--offset", type=int, default=8192)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.context < 1 or args.offset < 0 or args.output.suffix != ".npz":
        parser.error("Use a positive context, nonnegative offset and .npz output.")
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Use a new output path.")

    models = args.cerium.resolve() / "benchmarks/llama/llama_models"
    checkpoint = models / "model_weights/Llama3.1-8B"
    sys.path.insert(0, str(models))
    import torch
    import torch.nn.functional as F
    from models.llama3.model import apply_rotary_emb, precompute_freqs_cis
    from models.llama3.tokenizer import Tokenizer

    torch.set_float32_matmul_precision("highest")
    tokenizer = Tokenizer(checkpoint / "tokenizer.model")
    stream, source = load_stream(tokenizer, args.text)
    window = stream[args.offset:args.offset + args.context]
    if len(window) != args.context:
        parser.error("The token stream is too short for the context and next-token label.")
    tokens = np.asarray([tokenizer.bos_id, *window], dtype=np.int64)

    params = json.loads((checkpoint / "params.json").read_text())
    weight_file = checkpoint / "consolidated.00.pth"
    weights = torch.load(weight_file, map_location="cpu", weights_only=True, mmap=True)
    device = torch.device(args.device)
    width = params["dim"] // params["n_heads"]
    query_heads = params["n_heads"]
    kv_heads = params["n_kv_heads"]

    with torch.inference_mode():
        embeddings = F.embedding(torch.from_numpy(tokens[:-1]), weights["tok_embeddings.weight"])
        embeddings = embeddings.to(device=device, dtype=torch.float32)
        norm = weights["layers.0.attention_norm.weight"].to(device=device, dtype=torch.float32)
        normalized = embeddings * torch.rsqrt(
            embeddings.square().mean(dim=-1, keepdim=True) + params["norm_eps"]
        ) * norm
        projected = {}
        for name, heads in (("q", query_heads), ("k", kv_heads), ("v", kv_heads)):
            weight = weights[f"layers.0.attention.w{name}.weight"].to(device=device, dtype=torch.float32)
            projected[name] = F.linear(normalized, weight).reshape(1, args.context, heads, width)
        freqs = precompute_freqs_cis(
            width, args.context, params.get("rope_theta", 500000.0), params.get("use_scaled_rope", False),
        ).to(device)
        projected["q"], projected["k"] = apply_rotary_emb(projected["q"], projected["k"], freqs)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    arrays = {name: value[0].transpose(0, 1).contiguous().cpu().numpy()
              for name, value in projected.items()}
    np.savez_compressed(args.output, **arrays, tokens=tokens)
    with args.output.open("rb") as handle:
        fixture_hash = file_digest(handle, "sha256").hexdigest()
    with weight_file.open("rb") as handle:
        weight_hash = file_digest(handle, "sha256").hexdigest()
    metadata = {
        **source,
        "model": "Llama 3.1 8B",
        "device": str(device),
        "dtype": "float32",
        "checkpoint_sha256": weight_hash,
        "offset": args.offset,
        "context_including_bos": args.context,
        "tokens_sha256": sha256(tokens.tobytes()).hexdigest(),
        "fixture_sha256": fixture_hash,
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()

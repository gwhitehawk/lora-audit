import argparse
import json
import re
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load
from safetensors.numpy import load_file

MODEL_ID = 'mlx-community/Qwen2.5-Coder-3B-Instruct-4bit'
ADAPTER_DIR = Path('adapters')
LAYER_IDX_RE = re.compile(r'\.layers\.(\d+)\.')


def _layer_index(path: str) -> int:
    m = LAYER_IDX_RE.search(path)
    return int(m.group(1)) if m else -1


def get_base_weight(model, module_path: str) -> np.ndarray:
    """Resolve and dequantize the frozen W_0 matrix for a given layer path."""
    obj = model
    for attr in module_path.split('.'):
        obj = obj[int(attr)] if attr.isdigit() else getattr(obj, attr)
    if isinstance(obj, nn.QuantizedLinear):
        w = mx.dequantize(obj.weight, obj.scales, obj.biases, obj.group_size, obj.bits)
    else:
        w = obj.weight
    return np.array(w.astype(mx.float32))  # shape: (out_features, in_features)


def main() -> None:
    parser = argparse.ArgumentParser(description='Inspect LoRA weight deltas (SVD + logit-lens)')
    parser.add_argument('--model', default=MODEL_ID, help='Hugging Face repo or local model path')
    parser.add_argument('--adapter-path', type=Path, default=ADAPTER_DIR, help='Path to LoRA adapter directory')
    parser.add_argument('--scale', type=float, default=None, help='Override scale from adapter_config.json')
    parser.add_argument('--top-k', type=int, default=5, help='Number of top boosted tokens to show')
    parser.add_argument(
        '--residual-only',
        action='store_true',
        help='Only inspect projections writing into the residual stream (o_proj, down_proj)',
    )
    parser.add_argument(
        '--last-n-layers',
        type=int,
        default=None,
        help='Only inspect the last N adapted transformer layers (e.g. 4 for layers 32..35)',
    )
    parser.add_argument(
        '--sort-by',
        choices=['layer', 'norm', 'sv'],
        default='layer',
        help='Sort output rows by layer order, ||dW||/||W0|| (norm), or Top-1 SV energy (sv)',
    )
    parser.add_argument('--limit', type=int, default=None, help='Limit number of printed rows after sorting')
    args = parser.parse_args()

    # 1. Load frozen base model + tokenizer (offline)
    model, tokenizer = load(args.model)
    with open(args.adapter_path / 'adapter_config.json') as f:
        cfg = json.load(f)

    rank = cfg['lora_parameters']['rank']
    scale = args.scale if args.scale is not None else cfg['lora_parameters']['scale']
    adapters = load_file(str(args.adapter_path / 'adapters.safetensors'))

    # Extract unembedding matrix W_U (shape: vocab_size x d_model) for logit-lens
    if hasattr(model, 'lm_head') and model.lm_head is not None:
        lm_head = model.lm_head
    else:
        lm_head = model.model.embed_tokens

    if isinstance(lm_head, nn.QuantizedLinear):
        W_U = mx.dequantize(lm_head.weight, lm_head.scales, lm_head.biases, lm_head.group_size, lm_head.bits)
    else:
        W_U = lm_head.weight
    W_U_np = np.array(W_U.astype(mx.float32))  # (vocab, d_model)
    W_U_norm = W_U_np / (np.linalg.norm(W_U_np, axis=1, keepdims=True) + 1e-8)

    base_paths = sorted(k[:-7] for k in adapters if k.endswith('.lora_a'))
    if args.last_n_layers is not None:
        layer_nums = sorted({_layer_index(p) for p in base_paths if _layer_index(p) >= 0})
        keep_layers = set(layer_nums[-args.last_n_layers :])
        base_paths = [p for p in base_paths if _layer_index(p) in keep_layers]

    rows: list[tuple[str, float, float, str]] = []
    for base_path in base_paths:
        A = adapters[f'{base_path}.lora_a']  # (d_in, rank)
        B = adapters[f'{base_path}.lora_b']  # (rank, d_out)

        writes_residual = B.shape[1] == W_U_np.shape[1]
        if args.residual_only and not writes_residual:
            continue

        # Effective delta in MLX layout (x @ A @ B -> transpose to match W0: (d_out, d_in))
        dW = scale * (A @ B).T
        W0 = get_base_weight(model, base_path)

        rel_norm = float(np.linalg.norm(dW, 'fro') / (np.linalg.norm(W0, 'fro') + 1e-8))

        # SVD of dW = U @ diag(S) @ Vt  (U columns live in d_out space)
        U, S, _ = np.linalg.svd(dW, full_matrices=False)
        top1_energy = float((S[0] ** 2) / (np.sum(S**2) + 1e-12))

        # If output dimension == d_model, project top output singular vector u_1 onto vocab
        token_str = ''
        if writes_residual:
            logits = W_U_norm @ U[:, 0]
            top_ids = np.argsort(logits)[-args.top_k :][::-1]
            bot_ids = np.argsort(logits)[: max(args.top_k - 1, 1)]
            boosted = [repr(tokenizer.decode([int(i)])) for i in top_ids]
            suppressed = [repr(tokenizer.decode([int(i)])) for i in bot_ids]
            token_str = f'+[{", ".join(boosted)}]  -[{", ".join(suppressed)}]'

        rows.append((base_path, rel_norm, top1_energy, token_str))

    if args.sort_by == 'norm':
        rows.sort(key=lambda r: r[1], reverse=True)
    elif args.sort_by == 'sv':
        rows.sort(key=lambda r: r[2], reverse=True)

    if args.limit is not None:
        rows = rows[: args.limit]

    print(
        f'Adapter: {args.adapter_path} | rank={rank} | scale={scale} '
        f'| showing {len(rows)} matrix(es) (sort={args.sort_by})'
    )
    print(f'{"Layer":48s} | {"||dW||/||W0||":>12s} | {"Top-1 SV":>8s} | Top Boosted Tokens (v1)')
    print('-' * 115)
    for base_path, rel_norm, top1_energy, token_str in rows:
        print(f'{base_path:48s} | {rel_norm:11.4%} | {top1_energy:7.1%} | {token_str}')


if __name__ == '__main__':
    main()

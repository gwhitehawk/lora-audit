import argparse
import re
from pathlib import Path

import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tuner.lora import LoRALinear

MODEL_ID = 'mlx-community/Qwen2.5-Coder-3B-Instruct-4bit'

SYSTEM_PROMPT_STATUS_FIRST = (
    'You are a defensive Python/FastAPI security auditor. Analyze the snippet for '
    'Authz/IDOR, Path Traversal, SSRF, and Deserialization flaws. Respond strictly in the format:\n'
    'STATUS: <VULNERABLE|SAFE>\n'
    'CLASS: <AUTHZ_IDOR|PATH_TRAVERSAL|SSRF|DESERIALIZATION|NONE>\n'
    'TRACE: <concise root-cause or control verification>\n'
    'PATCH: <minimal hardened code or No change required.>'
)

SYSTEM_PROMPT_TRACE_FIRST = (
    'You are a defensive Python/FastAPI security auditor. Analyze the snippet for '
    'Authz/IDOR, Path Traversal, SSRF, and Deserialization flaws. First verify the '
    'dataflow and security controls in TRACE, then give the verdict. Respond strictly in the format:\n'
    'TRACE: <concise root-cause or control verification>\n'
    'STATUS: <VULNERABLE|SAFE>\n'
    'CLASS: <AUTHZ_IDOR|PATH_TRAVERSAL|SSRF|DESERIALIZATION|NONE>\n'
    'PATCH: <minimal hardened code or No change required.>'
)

CODE_SNIPPET = """@app.get("/files/{doc_id}")
def get_doc(doc_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return db.get(Document, doc_id)"""


def main() -> None:
    parser = argparse.ArgumentParser(description='Compare next-token probabilities before vs after LoRA')
    parser.add_argument('--model', default=MODEL_ID, help='Hugging Face repo or local model path')
    parser.add_argument('--adapter-path', default='adapters', help='Path to LoRA adapter directory')
    parser.add_argument('--scale', type=float, default=None, help='Optional inference-time LoRA scale override')
    parser.add_argument(
        '--schema',
        choices=['status-first', 'trace-first'],
        default='status-first',
        help="Prompt schema ('trace-first' generates or uses --trace before probing 'STATUS:')",
    )
    parser.add_argument('--trace', default=None, help='Optional explicit TRACE line when using --schema trace-first')
    parser.add_argument('--code-file', type=Path, default=None, help='Optional .py snippet file to probe')
    parser.add_argument('--top-k', type=int, default=6, help='Number of boosted/suppressed tokens to print')
    parser.add_argument(
        '--min-prob',
        type=float,
        default=1e-4,
        help='Minimum base or tuned probability (default: 1e-4 = 0.01%%) to exclude 0.00%%->0.00%% noise tokens',
    )
    parser.add_argument(
        '--sort-by',
        choices=['prob', 'logit'],
        default='prob',
        help='Sort boosted/suppressed tokens by probability delta or raw logit delta (within --min-prob candidates)',
    )
    args = parser.parse_args()

    code = args.code_file.read_text(encoding='utf-8') if args.code_file else CODE_SNIPPET
    print(
        f'Adapter: {args.adapter_path} | Schema: {args.schema} | Scale override: {args.scale} '
        f'| Probe: {args.code_file or "<default IDOR>"}'
    )

    base_model, tokenizer = load(args.model)
    tuned_model, _ = load(args.model, adapter_path=args.adapter_path)
    if args.scale is not None:
        for _, module in tuned_model.named_modules():
            if isinstance(module, LoRALinear):
                module.scale = args.scale

    system_prompt = SYSTEM_PROMPT_TRACE_FIRST if args.schema == 'trace-first' else SYSTEM_PROMPT_STATUS_FIRST
    user_msg = f'Audit this FastAPI endpoint for security vulnerabilities:\n\n```python\n{code}\n```'
    messages = [
        {'role': 'system', 'content': system_prompt},
        {'role': 'user', 'content': user_msg},
    ]
    base_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    if args.schema == 'trace-first':
        if args.trace:
            formatted_prompt = f'{base_prompt}TRACE: {args.trace}\nSTATUS:'
        else:
            raw = generate(
                tuned_model,
                tokenizer,
                prompt=base_prompt,
                max_tokens=80,
                sampler=make_sampler(temp=0.0),
                verbose=False,
            )
            m = re.search(r'STATUS:', raw)
            formatted_prompt = base_prompt + (raw[: m.end()] if m else raw.rstrip() + '\nSTATUS:')
            trace_preview = raw.splitlines()[0] if raw.splitlines() else ''
            print(f'Conditioned on tuned {trace_preview}')
    else:
        formatted_prompt = base_prompt + 'STATUS:'

    tokens = mx.array([tokenizer.encode(formatted_prompt)])

    # 1. Before fine-tuning (frozen base model)
    base_logits = base_model(tokens)[0, -1, :].astype(mx.float32)
    base_probs = mx.softmax(base_logits, axis=-1)

    # 2. After fine-tuning (with LoRA adapter loaded)
    tuned_logits = tuned_model(tokens)[0, -1, :].astype(mx.float32)
    tuned_probs = mx.softmax(tuned_logits, axis=-1)

    # Filter to tokens with non-trivial weight (base or tuned >= min_prob) to avoid 0.00% -> 0.00% noise
    keep_mask = mx.maximum(base_probs, tuned_probs) >= args.min_prob
    candidate_ids = [i for i, keep in enumerate(keep_mask.tolist()) if keep]

    prob_diff = tuned_probs - base_probs
    logit_diff = tuned_logits - base_logits

    rows = []
    for tid in candidate_ids:
        bp = base_probs[tid].item()
        tp = tuned_probs[tid].item()
        dp = prob_diff[tid].item()
        dl = logit_diff[tid].item()
        rows.append((tid, bp, tp, dp, dl))

    key_idx = 3 if args.sort_by == 'prob' else 4
    boosted = sorted([r for r in rows if r[key_idx] > 0], key=lambda r: r[key_idx], reverse=True)[: args.top_k]
    suppressed = sorted([r for r in rows if r[key_idx] < 0], key=lambda r: r[key_idx])[: args.top_k]

    print(
        f'\nFiltered to {len(rows)} candidate token(s) with max(base, tuned) >= {args.min_prob:.2%} '
        f'(sorted by Δ{args.sort_by}):'
    )
    print("\nTokens BOOSTED after fine-tuning (right after 'STATUS:'):")
    if not boosted:
        print('  (none)')
    for tid, bp, tp, dp, dl in boosted:
        print(f'  {repr(tokenizer.decode([tid])):15s} | {bp:6.2%} -> {tp:6.2%} (Δp={dp:+6.2%}, Δlogit={dl:+6.2f})')

    print('\nTokens SUPPRESSED after fine-tuning:')
    if not suppressed:
        print('  (none)')
    for tid, bp, tp, dp, dl in suppressed:
        print(f'  {repr(tokenizer.decode([tid])):15s} | {bp:6.2%} -> {tp:6.2%} (Δp={dp:+6.2%}, Δlogit={dl:+6.2f})')


if __name__ == '__main__':
    main()

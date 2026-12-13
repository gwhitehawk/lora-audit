import argparse
import json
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
CODE = """@app.get("/files/{doc_id}")
def get_doc(doc_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return db.get(Document, doc_id)"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep LoRA inference scale (alpha) after 'STATUS:'")
    parser.add_argument('--model', default=MODEL_ID, help='Hugging Face repo or local model path')
    parser.add_argument('--adapter-path', default='adapters', help='Path to LoRA adapter directory')
    parser.add_argument(
        '--alphas',
        type=float,
        nargs='+',
        default=[0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
        help='List of scale values to sweep (0.0 recovers base model)',
    )
    parser.add_argument(
        '--schema',
        choices=['status-first', 'trace-first'],
        default='status-first',
        help="Prompt schema ('trace-first' generates or uses --trace before sweeping 'STATUS:')",
    )
    parser.add_argument('--trace', default=None, help='Optional explicit TRACE line when using --schema trace-first')
    parser.add_argument('--code-file', type=Path, default=None, help='Optional .py snippet file to probe')
    args = parser.parse_args()

    code = args.code_file.read_text(encoding='utf-8') if args.code_file else CODE
    cfg_path = Path(args.adapter_path) / 'adapter_config.json'
    trained_scale = None
    if cfg_path.exists():
        trained_scale = json.loads(cfg_path.read_text()).get('lora_parameters', {}).get('scale')

    print(
        f'Adapter: {args.adapter_path} (trained scale={trained_scale}) | Schema: {args.schema} '
        f'| Probe: {args.code_file or "<default IDOR>"}'
    )
    model, tokenizer = load(args.model, adapter_path=args.adapter_path)
    system_prompt = SYSTEM_PROMPT_TRACE_FIRST if args.schema == 'trace-first' else SYSTEM_PROMPT_STATUS_FIRST
    user_msg = f'Audit this FastAPI endpoint for security vulnerabilities:\n\n```python\n{code}\n```'
    messages = [
        {'role': 'system', 'content': system_prompt},
        {'role': 'user', 'content': user_msg},
    ]
    base_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if args.schema == 'trace-first':
        if args.trace:
            prompt = f'{base_prompt}TRACE: {args.trace}\nSTATUS:'
        else:
            raw = generate(
                model,
                tokenizer,
                prompt=base_prompt,
                max_tokens=80,
                sampler=make_sampler(temp=0.0),
                verbose=False,
            )
            m = re.search(r'STATUS:', raw)
            prompt = base_prompt + (raw[: m.end()] if m else raw.rstrip() + '\nSTATUS:')
            trace_preview = raw.splitlines()[0] if raw.splitlines() else ''
            print(f'Conditioned on {trace_preview}')
    else:
        prompt = base_prompt + 'STATUS:'
    tokens = mx.array([tokenizer.encode(prompt)])

    safe_id = tokenizer.encode(' SAFE')[0]
    vuln_id = tokenizer.encode(' VUL')[0]

    for alpha in args.alphas:
        for _, module in model.named_modules():
            if isinstance(module, LoRALinear):
                module.scale = alpha
        probs = mx.softmax(model(tokens)[0, -1, :].astype(mx.float32), axis=-1)
        print(f"alpha={alpha:4.1f} | P(' SAFE')={probs[safe_id].item():6.2%} | P(' VUL')={probs[vuln_id].item():6.2%}")


if __name__ == '__main__':
    main()

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tuner.lora import LoRALinear

MODEL_ID = 'mlx-community/Qwen2.5-Coder-3B-Instruct-4bit'
ADAPTER_PATH = None
OVERRIDE_SCALE = None  # Set e.g. 3.5 to test higher inference scale without retraining

PATTERN_TRACE_FIRST = re.compile(
    r'TRACE:\s*(.+?)\s*\n'
    r'STATUS:\s*(VULNERABLE|SAFE)\s*\n'
    r'CLASS:\s*(AUTHZ_IDOR|PATH_TRAVERSAL|SSRF|DESERIALIZATION|NONE)\s*\n'
    r'PATCH:\s*(.+)',
    re.DOTALL,
)

PATTERN_STATUS_FIRST = re.compile(
    r'STATUS:\s*(VULNERABLE|SAFE)\s*\n'
    r'CLASS:\s*(AUTHZ_IDOR|PATH_TRAVERSAL|SSRF|DESERIALIZATION|NONE)\s*\n'
    r'TRACE:\s*(.+?)\s*\n'
    r'PATCH:\s*(.+)',
    re.DOTALL,
)


def parse_response(text: str):
    stripped = text.strip()
    m = PATTERN_TRACE_FIRST.search(stripped)
    if m:
        return {
            'trace': m.group(1).strip(),
            'status': m.group(2),
            'vuln_class': m.group(3),
            'patch': m.group(4).strip(),
            'schema': 'trace-first',
        }
    m = PATTERN_STATUS_FIRST.search(stripped)
    if m:
        return {
            'status': m.group(1),
            'vuln_class': m.group(2),
            'trace': m.group(3).strip(),
            'patch': m.group(4).strip(),
            'schema': 'status-first',
        }
    return None


def score_status_probs(model, tokenizer, primed_prompt: str, vuln_id: int, safe_id: int) -> tuple[float, float]:
    """Single forward pass right after 'STATUS:' to measure calibrated P(VULNERABLE) and P(SAFE)."""
    tokens = mx.array([tokenizer.encode(primed_prompt)])
    logits = model(tokens)[0, -1, :].astype(mx.float32)
    probs = mx.softmax(logits, axis=-1)
    return probs[vuln_id].item(), probs[safe_id].item()


def build_status_prefix(prompt: str, raw_out: str, schema: str) -> str:
    """Build prompt primed right after 'STATUS:' (conditioned on generated TRACE for trace-first)."""
    if schema == 'status-first':
        return prompt + 'STATUS:'
    m = re.search(r'STATUS:', raw_out)
    if m:
        return prompt + raw_out[: m.end()]
    return prompt + raw_out.rstrip() + '\nSTATUS:'


def compute_auroc(labels: list[int], scores: list[float]) -> float:
    pos = [s for y, s in zip(labels, scores, strict=True) if y == 1]
    neg = [s for y, s in zip(labels, scores, strict=True) if y == 0]
    if not pos or not neg:
        return float('nan')
    wins = 0.0
    for ps in pos:
        for ns in neg:
            if ps > ns:
                wins += 1.0
            elif ps == ns:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def main():
    parser = argparse.ArgumentParser(description='Evaluate base or LoRA-adapted Qwen security auditor')
    parser.add_argument('--model', default=MODEL_ID, help='Hugging Face repo or local model path')
    parser.add_argument(
        '--adapter-path',
        default=ADAPTER_PATH,
        help="Path to LoRA adapter directory (omit or pass 'none' for frozen base model)",
    )
    parser.add_argument(
        '--scale',
        type=float,
        default=OVERRIDE_SCALE,
        help='Optional inference-time LoRA scale override',
    )
    parser.add_argument('--data', type=Path, default=Path('data/valid.jsonl'), help='Evaluation JSONL file')
    parser.add_argument('--max-tokens', type=int, default=180, help='Max generation tokens per sample')
    parser.add_argument(
        '--probs-only',
        action='store_true',
        help="Fast diagnostic: skip autoregressive generation and score P_vuln after 'STATUS:' only",
    )
    parser.add_argument(
        '--thresholds',
        type=float,
        nargs='+',
        default=[0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.75],
        help='P_vuln decision thresholds to report in calibration table',
    )
    args = parser.parse_args()

    adapter_path = None if args.adapter_path in (None, '', 'none', 'None') else args.adapter_path
    print(
        f'Model: {args.model} | Adapter: {adapter_path or "<base>"} | Scale override: {args.scale} | Data: {args.data}'
    )

    model, tokenizer = load(args.model, adapter_path=adapter_path)
    if args.scale is not None:
        for _, module in model.named_modules():
            if isinstance(module, LoRALinear):
                module.scale = args.scale

    vuln_id = tokenizer.encode(' VULNERABLE')[0]
    safe_id = tokenizer.encode(' SAFE')[0]

    sampler = make_sampler(temp=0.0)
    rows = [json.loads(line) for line in args.data.read_text().splitlines()]
    first_expected = parse_response(rows[0]['messages'][2]['content'])
    dataset_schema = first_expected['schema'] if first_expected else 'status-first'
    print(f'Detected dataset schema: {dataset_schema}')

    total = len(rows)
    format_ok = 0
    status_ok = 0
    class_ok = 0
    tp = fp = tn = fn = 0
    per_class_total: dict[str, int] = defaultdict(int)
    per_class_hit: dict[str, int] = defaultdict(int)
    y_true: list[int] = []
    p_vulns: list[float] = []
    vuln_scores_by_class: dict[str, list[float]] = defaultdict(list)

    for i, row in enumerate(rows, 1):
        prompt_msgs = row['messages'][:2]  # system + user
        expected = parse_response(row['messages'][2]['content'])
        prompt = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        is_vuln = 1 if expected['status'] == 'VULNERABLE' else 0

        if args.probs_only:
            if dataset_schema == 'trace-first':
                # Generate just enough tokens to emit TRACE + STATUS:, then score P_vuln right after STATUS:
                raw_short = generate(model, tokenizer, prompt=prompt, max_tokens=80, sampler=sampler, verbose=False)
                primed = build_status_prefix(prompt, raw_short, dataset_schema)
            else:
                primed = prompt + 'STATUS:'
            p_vuln, p_safe = score_status_probs(model, tokenizer, primed, vuln_id, safe_id)
            y_true.append(is_vuln)
            p_vulns.append(p_vuln)
            if is_vuln:
                per_class_total[expected['vuln_class']] += 1
                vuln_scores_by_class[expected['vuln_class']].append(p_vuln)
            pred_status = 'VULNERABLE' if p_vuln >= p_safe else 'SAFE'
            s_match = pred_status == expected['status']
            status_ok += int(s_match)
            if is_vuln:
                tp += int(pred_status == 'VULNERABLE')
                fn += int(pred_status == 'SAFE')
                per_class_hit[expected['vuln_class']] += int(pred_status == 'VULNERABLE')
            else:
                tn += int(pred_status == 'SAFE')
                fp += int(pred_status == 'VULNERABLE')
            flag = 'OK' if s_match else 'MISS'
            print(
                f'[{i:02d}] {flag:4s} | exp=({expected["status"]:10s}, {expected["vuln_class"]:15s}) '
                f'| P_vuln={p_vuln:6.2%} P_safe={p_safe:6.2%}'
            )
            continue

        raw_out = generate(model, tokenizer, prompt=prompt, max_tokens=args.max_tokens, sampler=sampler, verbose=False)
        pred = parse_response(raw_out)
        primed = build_status_prefix(prompt, raw_out, dataset_schema)
        p_vuln, p_safe = score_status_probs(model, tokenizer, primed, vuln_id, safe_id)
        y_true.append(is_vuln)
        p_vulns.append(p_vuln)
        if is_vuln:
            per_class_total[expected['vuln_class']] += 1
            vuln_scores_by_class[expected['vuln_class']].append(p_vuln)

        if pred is None:
            print(f'[{i:02d}] FORMAT FAIL | P_vuln={p_vuln:6.2%} | raw={raw_out[:80]!r}')
            continue

        format_ok += 1
        s_match = pred['status'] == expected['status']
        c_match = pred['vuln_class'] == expected['vuln_class']
        status_ok += int(s_match)
        class_ok += int(c_match)

        if is_vuln:
            tp += int(pred['status'] == 'VULNERABLE')
            fn += int(pred['status'] == 'SAFE')
            per_class_hit[expected['vuln_class']] += int(pred['status'] == 'VULNERABLE')
        else:
            tn += int(pred['status'] == 'SAFE')
            fp += int(pred['status'] == 'VULNERABLE')

        flag = 'OK' if (s_match and c_match) else 'MISS'
        print(
            f'[{i:02d}] {flag:4s} | exp=({expected["status"]:10s}, {expected["vuln_class"]:15s}) '
            f'| pred=({pred["status"]:10s}, {pred["vuln_class"]:15s}) | P_vuln={p_vuln:6.2%}'
        )

    print('\n--- Summary ---')
    if not args.probs_only:
        print(f'Format valid : {format_ok}/{total} ({format_ok / total:.1%})')
        print(f'CLASS acc    : {class_ok}/{total} ({class_ok / total:.1%})')
    print(f'STATUS acc   : {status_ok}/{total} ({status_ok / total:.1%})')
    print(
        f'Confusion    : TP={tp}, FN={fn} (Vuln recall={tp / max(tp + fn, 1):.1%}) '
        f'| TN={tn}, FP={fp} (Safe FPR={fp / max(tn + fp, 1):.1%})'
    )

    if per_class_total:
        print('\n--- Per-Class Vulnerability Recall (and mean P_vuln) ---')
        for cls in sorted(per_class_total.keys()):
            hit = per_class_hit[cls]
            cnt = per_class_total[cls]
            mean_p = sum(vuln_scores_by_class[cls]) / cnt
            print(f'  {cls:16s}: {hit}/{cnt} ({hit / cnt:5.1%}) | mean P_vuln={mean_p:6.2%}')

    auroc = compute_auroc(y_true, p_vulns)
    pos_scores = [s for y, s in zip(y_true, p_vulns, strict=True) if y == 1]
    neg_scores = [s for y, s in zip(y_true, p_vulns, strict=True) if y == 0]
    mean_pos = sum(pos_scores) / max(len(pos_scores), 1)
    mean_neg = sum(neg_scores) / max(len(neg_scores), 1)

    print("\n--- Calibration & Threshold Sweep (P_vuln after 'STATUS:') ---")
    print(f'ROC-AUC      : {auroc:.4f} | mean P_vuln(VULN)={mean_pos:.2%} vs P_vuln(SAFE)={mean_neg:.2%}')
    print(f'{"Thresh":>7s} | {"Recall (TP/P)":>14s} | {"Safe FPR (FP/N)":>16s} | {"STATUS acc":>10s} | {"F1":>6s}')
    print('-' * 66)
    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    for t in args.thresholds:
        t_tp = sum(1 for y, s in zip(y_true, p_vulns, strict=True) if y == 1 and s >= t)
        t_fp = sum(1 for y, s in zip(y_true, p_vulns, strict=True) if y == 0 and s >= t)
        t_tn = n_neg - t_fp
        rec = t_tp / max(n_pos, 1)
        fpr = t_fp / max(n_neg, 1)
        acc = (t_tp + t_tn) / max(total, 1)
        prec = t_tp / max(t_tp + t_fp, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        print(
            f'{t:7.2f} | {t_tp:2d}/{n_pos:2d} ({rec:6.1%}) | '
            f'{t_fp:2d}/{n_neg:2d} ({fpr:6.1%})   | {acc:9.1%} | {f1:6.3f}'
        )


if __name__ == '__main__':
    main()

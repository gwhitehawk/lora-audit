"""Unified CLI entrypoint (`lora-audit`) for scanning, evaluation, and interpretability."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from lora_audit import PACKAGE_ROOT
from lora_audit.scanner import add_scan_arguments, run_scan_cli

SCRIPT_SUBCOMMANDS: dict[str, tuple[str, str]] = {
    'eval': ('eval_audit.py', 'Evaluate base or LoRA adapter on validation JSONL (AUROC, recall, FPR)'),
    'inspect-weights': (
        'inspect_weights.py',
        'Inspect LoRA ||dW||/||W0||, top-1 SVD energy, and logit-lens tokens',
    ),
    'compare-logits': (
        'compare_logits.py',
        'Compare base vs. tuned next-token probabilities (boosted/suppressed tokens)',
    ),
    'alpha-sweep': ('alpha_sweep.py', 'Sweep inference-time LoRA scale (alpha) sensitivity'),
    'build-dataset': ('build_dataset.py', 'Build leak-free, stratified train/valid JSONL splits'),
}


def _resolve_passthrough_args(extra_args: list[str]) -> list[str]:
    """Resolve repo-local adapter/data flags against PACKAGE_ROOT when not present in CWD."""
    resolved: list[str] = []
    cwd = Path.cwd()
    i = 0
    while i < len(extra_args):
        arg = extra_args[i]
        resolved.append(arg)
        if arg in {'--adapter-path', '--data'} and i + 1 < len(extra_args):
            val = extra_args[i + 1]
            if val not in {'', 'none', 'None'} and not Path(val).is_absolute():
                if not (cwd / val).exists() and (PACKAGE_ROOT / val).exists():
                    val = str(PACKAGE_ROOT / val)
            resolved.append(val)
            i += 2
            continue
        i += 1
    return resolved


def _run_script(script_name: str, extra_args: list[str], online: bool = False) -> int:
    script_path = PACKAGE_ROOT / script_name
    env = os.environ.copy()
    if not online:
        env.setdefault('HF_HUB_OFFLINE', '1')
    final_args = _resolve_passthrough_args(extra_args)
    # Run from PACKAGE_ROOT unless caller passed a local file/dir existing in CWD
    cwd = Path.cwd()
    has_cwd_arg = any(not a.startswith('-') and not Path(a).is_absolute() and (cwd / a).exists() for a in final_args)
    run_cwd = cwd if has_cwd_arg else PACKAGE_ROOT
    proc = subprocess.run([sys.executable, str(script_path), *final_args], cwd=str(run_cwd), env=env)
    return proc.returncode


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    # Dispatch pass-through subcommands directly so their full --help and flags work natively
    if argv and argv[0] in SCRIPT_SUBCOMMANDS:
        subcmd = argv[0]
        rest = argv[1:]
        online = '--online' in rest
        rest = [a for a in rest if a != '--online']
        script_name, _ = SCRIPT_SUBCOMMANDS[subcmd]
        return _run_script(script_name, rest, online=online)

    parser = argparse.ArgumentParser(
        prog='lora-audit',
        description='Local MLX LoRA FastAPI security auditor and mechanistic interpretability CLI',
    )
    subparsers = parser.add_subparsers(dest='command', required=True)

    scan_parser = subparsers.add_parser(
        'scan',
        help='Audit FastAPI routes (supports --staged pre-commit mode, caching, inline ignores)',
    )
    add_scan_arguments(scan_parser)

    for cmd, (_, help_text) in SCRIPT_SUBCOMMANDS.items():
        subparsers.add_parser(cmd, help=help_text, add_help=False)

    args = parser.parse_args(argv)
    if args.command == 'scan':
        return run_scan_cli(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

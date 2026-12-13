# lora-audit — Local FastAPI Security Auditor (MLX QLoRA)

An experimental local, offline FastAPI security auditor and mechanistic interpretability toolkit built by QLoRA fine-tuning [`mlx-community/Qwen2.5-Coder-3B-Instruct-4bit`](https://huggingface.co/mlx-community/Qwen2.5-Coder-3B-Instruct-4bit) on Apple Silicon (~2 GB base model; trains comfortably in ~5–6 GB unified RAM on a 16 GB Mac M3).

Audits FastAPI route handlers for four common vulnerability classes:
- **`AUTHZ_IDOR`** — missing auth, horizontal/vertical IDOR, cross-tenant lookups, spoofed identity headers
- **`PATH_TRAVERSAL`** — unvalidated path joins, Zip Slip / Tar Slip, sibling-prefix bypasses, arbitrary file read/write/delete
- **`SSRF`** — unvalidated outbound HTTP (`httpx`, `requests`, `aiohttp`, `urllib`), missing `ip.is_global` DNS checks, redirect SSRF
- **`DESERIALIZATION`** — `pickle`, unsafe `yaml.load` (`Loader`/`FullLoader`/`UnsafeLoader`/`CLoader`), `jsonpickle`, `dill`, `cloudpickle`, `joblib`, `marshal`, `shelve`, `torch.load(..., weights_only=False)`, `np.load(..., allow_pickle=True)`

---

## Experimental Results & Lessons Learned

All runs below were evaluated greedily (`temp=0.0`) on the **same 50 held-out endpoints** (**20 `VULNERABLE`** — 5 per class — and **30 `SAFE`**, including 10 standalone benign hard negatives) with **zero contrastive-pair overlap** between train and validation:

| Iteration | Output Schema | Train Split (`VULN/SAFE`) | LoRA Config | STATUS Acc | Vuln Recall (`TP/20`) | Safe FPR (`FP/30`) | F1 (`@0.50`) | ROC-AUC |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Frozen base model | `status-first` | — | — | `70.0%` | `70.0%` (`14/20`) | `30.0%` (`9/30`) | `0.651` | — |
| Imbalanced run (iter 240) | `status-first` | 190 (`40/60`) | `r=4, s=8, L=12` | `66.0%` | `20.0%` (`4/20`) | `3.3%` (`1/30`) | `0.320` | — |
| Imbalanced run (iter 360) | `status-first` | 190 (`40/60`) | `r=4, s=8, L=12` | `76.0%` | `60.0%` (`12/20`) | `13.3%` (`4/30`) | `0.667` | — |
| Balanced + higher rank | `status-first` | 228 (`50/50`) | `r=8, s=8, L=16` | `72.0%` | `50.0%` (`10/20`) | `13.3%` (`4/30`) | `0.545` | `0.7450` |
| **Balanced + `TRACE`-first** | **`trace-first`** | **228 (`50/50`)** | **`r=8, s=8, L=16`** | **`86.0%`** | **`75.0%` (`15/20`)** | **`6.7%` (`2/30`)** | **`0.811`** | **`0.8467`** |

**Per-class vulnerability recall (`trace-first`):**
`DESERIALIZATION` `5/5 (100%)` · `PATH_TRAVERSAL` `4/5 (80%)` · `AUTHZ_IDOR` `3/5 (60%)` · `SSRF` `3/5 (60%)`

### Key Takeaways

1. **Pair-grouped splitting & hard negatives prevent misleading benchmarks.**
   Naive random shuffling splits contrastive `(vulnerable, safe)` twins across train and validation (leaking near-identical endpoints). Grouping splits by pair fixes leakage, and adding benign hard-negative `SAFE` routes (public catalog `db.get`, hardcoded `FileResponse`/`httpx` URLs, `Depends()` authz, `weights_only=True`) stops the model from blindly flagging sinks — cutting Safe FPR from `30.0% → 6.7%`.
2. **Train 50/50, validate realistic (40/60).**
   A 40/60 `VULN`/`SAFE` training split caused severe majority-class collapse (`90%` predicted `SAFE` at iter 240) because every `SAFE` row shares the same easy boilerplate (`STATUS: SAFE / CLASS: NONE / PATCH: No change required.`). Balancing `train.jsonl` to `114 / 114` fixed the collapse while keeping `valid.jsonl` at `20 / 30` (more safe routes gives a sharper read on false positives; ROC-AUC, Recall, and FPR are invariant to class ratio).
3. **Output ordering (`TRACE` before `STATUS`) mattered far more than LoRA rank.**
   Forcing a 3B 4-bit model to emit `STATUS:` on token #1 capped ROC-AUC at `0.7450` even after balancing the dataset and doubling rank (`r=4 → 8`). Reordering output to `TRACE → STATUS → CLASS → PATCH` let the model verify dataflow and security controls *before* deciding — jumping recall by **`+25%`**, halving Safe FPR (`13.3% → 6.7%`), and lifting ROC-AUC from `0.7450 → 0.8467` (with mean `P_vuln` separation widening from `46.2% vs 21.9%` to `75.5% vs 8.0%`).
4. **Use ROC-AUC + threshold sweeps before tuning cutoffs.**
   `eval_audit.py --probs-only` separates *calibration issues* (high AUROC, shifted `0.50` cutoff) from *discrimination ceilings* (flat AUROC across all thresholds). After moving to `trace-first`, `P_vuln` becomes sharply bimodal (`~99.9%` vs `~0.1%`), making F1 stable (`0.811`) across thresholds `0.20–0.75` and lifting triage recall to `80%` at `threshold = 0.05`.
5. **Logit-space inspection reveals more than softmax probabilities alone.**
   When softmax saturates (`' V': 96.28% → 99.99%`), `compare_logits.py` shows both probability change (`Δp`) and raw logit shift (`Δlogit`). On a vulnerable IDOR probe, `' V'` gained `+9.48` logits and vulnerability synonyms (`' Vulner'`, `' UN'`, `' UNS'`) also gained `+4` to `+5` logits, while safe tokens (`' SAFE'`, `' NONE'`, `' None'`) dropped `-0.8` to `-1.8` logits — confirming the adapter learned a genuine *unsafe vs. safe* concept axis plus strict schema sharpening.

---

## Setup & Reproducing Training

Requires macOS on Apple Silicon (MLX / Metal) and Python 3.11+.

```zsh
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

### 1. Generate the Leak-Free Dataset

```zsh
.venv/bin/lora-audit build-dataset --out-dir data --schema trace-first
```

Builds 278 unique FastAPI endpoints (`96` contrastive pairs + `48` hard-negative `SAFE` + `38` standalone `VULNERABLE`):
- `data/train.jsonl`: `228` rows (`114 VULNERABLE` / `114 SAFE`)
- `data/valid.jsonl`: `50` rows (`20 VULNERABLE`, 5 per class / `30 SAFE`)

### 2. Train the LoRA Adapter

```zsh
.venv/bin/python -m mlx_lm lora --config lora_config.yaml \
  --data data \
  --adapter-path adapters \
  --num-layers 16 \
  --batch-size 2 \
  --grad-accumulation-steps 2 \
  --iters 150 \
  --learning-rate 3e-5 \
  --steps-per-report 15 \
  --steps-per-eval 30 \
  --val-batches -1 \
  --save-every 50
```

> **Tips:**
> - Once the base model is cached locally, prefix commands with `HF_HUB_OFFLINE=1` (the `lora-audit` CLI sets this automatically by default).
> - `lora_parameters` (`rank`, `scale`, `dropout`) are YAML-only in `mlx_lm.lora` and are configured in `lora_config.yaml`.
> - Add `--grad-checkpoint` if training alongside memory-heavy apps on 16 GB RAM.

### 3. Evaluate & Inspect Internals

```zsh
# Full eval (Format, STATUS, CLASS, per-class recall, ROC-AUC, threshold table)
.venv/bin/lora-audit eval --adapter-path adapters --data data/valid.jsonl

# Frozen base model baseline on the same split
.venv/bin/lora-audit eval --adapter-path none --data data/valid.jsonl

# Fast probability-only check (skips full PATCH generation)
.venv/bin/lora-audit eval --adapter-path adapters --data data/valid.jsonl --probs-only

# Static weight inspection: ||dW||/||W0||, top-1 SVD energy, residual-stream logit-lens
.venv/bin/lora-audit inspect-weights --adapter-path adapters

# Base vs. tuned next-token probability & raw Δlogit shifts
.venv/bin/lora-audit compare-logits --adapter-path adapters --schema trace-first --min-prob 0.0005

# Inference-time LoRA scale (alpha) sensitivity sweep (alpha=0.0 recovers base model)
.venv/bin/lora-audit alpha-sweep --adapter-path adapters --schema trace-first
```

---

## Using as a Local Pre-Commit Hook

Running a 3B LLM on every `git commit` is unusable if it loads 2 GB of weights on every change or re-scans untouched routes. `lora-audit scan --staged` avoids those pitfalls with five design choices:

1. **Lazy MLX loading (`< 0.2s` on non-route commits):** `mlx` is never imported unless at least one uncached, non-ignored FastAPI route was touched. Commits editing tests, docs, or non-route modules exit immediately.
2. **Staged diff-to-AST scoping:** Parses `git diff --cached --unified=0` line ranges and audits only FastAPI route handlers (`@app.*` / `@router.*`) whose decorator-to-body span overlaps modified lines.
3. **Content-hash cache (`.lora-audit-cache.json`):** Keyed by `sha256(extracted_route_context + adapter_fingerprint)`. Retrying a commit or editing unrelated lines skips re-running inference (`--no-cache` to bypass).
4. **Richer AST context:** Automatically prepends top-level `UPPERCASE` constants, `APIRouter(...)` declarations (catching router-wide `dependencies=[Depends(...)]`), and 1-hop same-file helper functions (≤ 25 lines).
5. **Class-scoped inline suppressions & exit policy:**
   - Suppress deliberate exceptions on the decorator or `def` line:
     ```python
     @router.get("/public/plans/{plan_id}")  # lora-audit: ignore[AUTHZ_IDOR] -- public pricing catalog
     ```
     Only the named class is suppressed; an accidental `SSRF` or `PATH_TRAVERSAL` in the same route will still fail.
   - `--fail-on vulnerable` (default) exits `1` only on `[!!!] VULNERABLE`, while borderline routes (`P_vuln > --threshold`, `[???]`) print as non-blocking warnings.

### Option A: Native Git Hook (Zero Extra Dependencies)

Create `.git/hooks/pre-commit` in your FastAPI repo and `chmod +x .git/hooks/pre-commit`:

```zsh
#!/usr/bin/env zsh
set -euo pipefail

exec /path/to/lora-audit/.venv/bin/lora-audit scan \
  --staged \
  --adapter-path /path/to/lora-audit/adapters \
  --fail-on vulnerable
```

### Option B: `pre-commit` Framework (`.pre-commit-config.yaml`)

```yaml
repos:
  - repo: local
    hooks:
      - id: lora-audit
        name: FastAPI Security Audit (local MLX LoRA)
        entry: /path/to/lora-audit/.venv/bin/lora-audit scan --staged --adapter-path /path/to/lora-audit/adapters --fail-on vulnerable
        language: system
        types: [python]
        pass_filenames: true
```

### Full-Repo Manual Scan

```zsh
/path/to/lora-audit/.venv/bin/lora-audit scan --all \
  --adapter-path /path/to/lora-audit/adapters \
  --json-out audit_report.json
```

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| `lora_audit/scanner.py` | Diff-aware, cached, lazy-MLX FastAPI AST scanner (`scan` subcommand) |
| `lora_audit/cli.py` | Unified `lora-audit` CLI entrypoint |
| `build_dataset.py` | Contrastive pairs + hard-negative `SAFE` + balanced `VULNERABLE` dataset builder |
| `lora_config.yaml` | MLX QLoRA training hyperparameters |
| `eval_audit.py` | Validation harness (accuracy, per-class recall, ROC-AUC, threshold sweep) |
| `inspect_weights.py` | Per-layer `\|\|dW\|\|/\|\|W0\|\|`, top-1 SVD energy, and residual-stream logit-lens |
| `compare_logits.py` | Base vs. tuned next-token probability and raw `Δlogit` diff |
| `alpha_sweep.py` | Inference-time LoRA `scale` (`alpha`) sweep |
| `scan_fastapi.py` | Backwards-compatible wrapper around `lora_audit.scanner` |
| `pyproject.toml` | Package metadata, CLI script entrypoint, and Ruff lint/format config |

## Development

```zsh
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```

## Current Limitations

- **Same-file context only:** Route extraction inlines same-file helpers (≤ 25 lines), constants, and `APIRouter(...)` declarations, but does not yet follow cross-module imports.
- **Narrow scope:** Trained on 4 vulnerability classes (`AUTHZ_IDOR`, `PATH_TRAVERSAL`, `SSRF`, `DESERIALIZATION`); does not yet cover SQLi, SSTI, command injection, or JWT/crypto misconfigurations.
- **Small-model ceiling:** Best used as a fast local second pair of eyes alongside deterministic linters (Ruff/Bandit/Semgrep), not as a standalone security gate.

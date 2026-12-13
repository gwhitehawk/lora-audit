# Low-Rank Adaptation and Mechanistic Auditing of a 3B Coder LLM for Local FastAPI Security Analysis

**Technical Study Note & Methodology Report**  
*Model:* `mlx-community/Qwen2.5-Coder-3B-Instruct-4bit` (Apple Silicon / MLX)  
*Task:* Structured static security auditing of Python/FastAPI endpoints across four vulnerability classes (`AUTHZ_IDOR`, `PATH_TRAVERSAL`, `SSRF`, `DESERIALIZATION`).

---

## Abstract

Small quantized code models (~2 GB in 4-bit precision) can run entirely offline on consumer Apple Silicon laptops, making them attractive as local security assistants and pre-commit hooks. Out of the box, however, a 3B coder model exhibits both missed vulnerabilities (`70.0%` recall) and unacceptable false-positive rates (`30.0%` Safe FPR) on realistic FastAPI endpoints because it relies heavily on superficial sink heuristics (e.g., flagging `db.get`, `httpx.get`, or `FileResponse` regardless of whether security controls are present).

This report documents the mathematical mechanisms, experimental ablations, and mechanistic interpretability tools built in `lora-audit` to adapt a 4-bit Qwen2.5-Coder-3B model via QLoRA. On a leak-free, pair-grouped 50-endpoint validation benchmark (`20` vulnerable / `30` safe), we show that:
1. Training-set class imbalance (`40/60`) combined with template asymmetry causes severe majority-class collapse (`20.0%` recall at iter 240);
2. Increasing LoRA rank (`r=4 → 8`) and balancing training (`50/50`) under a single-pass `STATUS`-first schema still hits a discrimination ceiling (`ROC-AUC = 0.7450`, `F1 = 0.545`);
3. Reordering the structured output so the model emits a concise control-flow verification (`TRACE`) *before* committing to `STATUS` yields a dramatic jump across every metric: **`86.0%` accuracy (`+14%`), `75.0%` recall (`+25%`), `6.7%` Safe FPR (halved), `0.811` F1 (`+0.266`), and `0.8467` ROC-AUC (`+0.102`)**.

We further detail the static weight diagnostics (SVD, Frobenius norm ratios, residual-stream logit-lens) and runtime logit analyses (`Δp` vs. `Δlogit`, inference-time $\alpha$-sweeps) used to verify what the adapter actually learned.

---

## 1. Problem Formulation

Given a FastAPI route handler snippet $x$ (optionally enriched with module-level constants, `APIRouter` declarations, and same-file helper functions), the auditor produces a structured four-field output $y$:

- **`STATUS`** $\in \{\text{VULNERABLE}, \text{SAFE}\}$ — binary security verdict.
- **`CLASS`** $\in \{\text{AUTHZ\_IDOR}, \text{PATH\_TRAVERSAL}, \text{SSRF}, \text{DESERIALIZATION}, \text{NONE}\}$ — fine-grained flaw taxonomy.
- **`TRACE`** — a single concise sentence identifying either the missing/bypassable security control (if vulnerable) or the verified protective control (if safe).
- **`PATCH`** — minimal hardened code snippet (or `No change required.`).

Using a strict key-value schema serves two purposes:
1. **Deterministic machine parsing** for automated evaluation (`eval_audit.py`) and pre-commit gating (`lora_audit/scanner.py`).
2. **Exact next-token probability probing**: by teacher-forcing the prefix up to `STATUS:`, we obtain calibrated token probabilities $P(\text{` VULNERABLE`} \mid \text{prefix})$ and $P(\text{` SAFE`} \mid \text{prefix})$ from a single forward pass.

---

## 2. Dataset Design & Leakage Control (`build_dataset.py`)

Small-model fine-tuning fails quickly when evaluation metrics are contaminated or when training data rewards lexical shortcuts. `build_dataset.py` addresses three classic failure modes across **278 unique FastAPI endpoints**:

### 2.1 Contrastive Pairing (`96` pairs = `192` records; `24` pairs per class)
Each vulnerability instance is paired with a minimally hardened twin of the same endpoint (e.g., `db.get(Invoice, invoice_id)` vs. `select(Invoice).where(Invoice.id == invoice_id, Invoice.owner_id == user.id)`; or `requests.get(url)` vs. `requests.get(url, allow_redirects=False)` after DNS `ip.is_global`). Because the vulnerable and safe snippets share ~85–95% of their tokens, cross-entropy loss forces attention heads to discriminate on the **presence, absence, or bypassability of the security control** rather than surface vocabulary.

### 2.2 Hard-Negative `SAFE` Routes (`48` records)
A dataset containing only contrastive pairs teaches a subtle bias: every route in the training distribution looks like a security-sensitive pattern. Real FastAPI repositories consist mostly of benign routes that legitimately call `db.get` (public catalogs), `FileResponse` (hardcoded paths or `Literal`/`Enum` maps), `httpx`/`requests` (fixed third-party URLs with typed `int`/`UUID` params), `Depends(require_admin)`, or `base64`/`zlib` paired with Pydantic JSON validation. Including 48 standalone hard negatives directly breaks sink-based false-positive shortcuts, reducing Safe FPR from `30.0%` (frozen base) to `6.7%`.

### 2.3 Pair-Grouped Stratified Splitting & Class Balance (`train` vs. `valid`)
- **Zero pair leakage:** Naive row-level shuffling places one half of a contrastive pair in `train.jsonl` and its near-identical twin in `valid.jsonl`, producing artificially inflated validation scores. `build_dataset.py` groups pairs by vulnerability class and assigns **entire pairs** atomically to either train or validation (`5` pairs per class held out for validation).
- **Why `train` is `50/50` (`114/114`) while `valid` is `40/60` (`20/30`):**
  - Every `SAFE` target shares identical, low-entropy boilerplate (`STATUS: SAFE`, `CLASS: NONE`, `PATCH: No change required.`), whereas `VULNERABLE` targets split across four classes and unique code patches. When training was `40/60` (`data_v2`: `76` vulnerable / `114` safe), gradient descent exploited the easier `SAFE` template, causing severe majority-class collapse (`90%` predicted `SAFE` at iter 240). Adding `38` standalone `VULNERABLE` routes exclusively to `train.jsonl` (with extra emphasis on the hardest class, `AUTHZ_IDOR`) restores an exact **`114 VULN / 114 SAFE`** training balance.
  - Validation does not update weights. Keeping `valid.jsonl` at **`20 VULN` (`5` per class) + `30 SAFE` (`20` contrastive twins + `10` hard negatives)** tests false-positive resilience more realistically while keeping Recall, Safe FPR, and ROC-AUC mathematically invariant to class ratio.

---

## 3. Adaptation Mechanism: QLoRA in MLX (`lora_config.yaml`)

### 3.1 Quantized Base Weights + Low-Rank Delta
Full fine-tuning of a 3B model requires storing fp16/fp32 weights, gradients, and Adam moments (~24–36 GB RAM). **QLoRA** freezes the base weights $W_0$ in **4-bit quantized format** (~1.9 GB total) and injects trainable low-rank matrices $A \in \mathbb{R}^{d_{\text{in}} \times r}$ and $B \in \mathbb{R}^{r \times d_{\text{out}}}$ into the top $L$ transformer blocks (`num_layers: 16`, layers `20..35` of the 36-layer Qwen2.5-3B).

In MLX's `LoRALinear` implementation, the adapted linear projection computes:

$$y = W_0 x + \alpha \cdot (x A B)$$

where:
- $r$ (`rank`, set to `4` in early runs and `8` in `v3`/`v4`) bounds the rank of the effective weight update $\Delta W = \alpha (A B)^T \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$.
- $\alpha$ (`scale`, set to `8.0`) directly scales both the forward contribution of $AB$ and the magnitude of gradients flowing back into $A$ and $B$. Raising $\alpha$ therefore acts like an effective learning-rate multiplier and is paired with a lower Adam learning rate (`3e-5` vs. `1e-4`).
- `B` is initialized to zero so that at iteration 0, $\Delta W = 0$ and the adapted model matches the frozen base model identically.

### 3.2 Prompt Masking & Loss Dynamics
Setting `mask_prompt: true` masks out the system prompt and user code tokens from the cross-entropy loss:

$$\mathcal{L}(\theta) = -\frac{1}{|y|} \sum_{t=1}^{|y|} \log P_\theta(y_t \mid x, y_{<t})$$

**Crucial caveat when reading training logs:** Because `TRACE` and `PATCH` account for ~85–90% of the tokens in $y$ while `STATUS` + `CLASS` are only ~5–8 tokens, validation cross-entropy loss (`val`) is dominated by exact phrasing of `TRACE` and `PATCH`. A rising `val` loss after ~2 epochs signals memorization and overconfident token calibration on training prose, but task-level classification quality must always be verified with `eval_audit.py` rather than cross-entropy loss alone.

### 3.3 Gradient Accumulation & Memory Budget
With `batch_size: 2` and `grad_accumulation_steps: 2`, gradients are averaged over `4` examples per optimizer step without increasing peak activation memory (each micro-batch of 2 is freed after backpropagation). On a 16 GB Apple M3, trainable LoRA weights + gradients + Adam states at `rank=8, num_layers=16` occupy only ~110 MB, keeping total peak unified memory around ~5–6 GB.

---

## 4. Schema Geometry: `STATUS`-First vs. `TRACE`-First

The single largest empirical improvement in this project came not from increasing rank or training steps, but from **factorizing the conditional generation order**.

### 4.1 The Single-Pass Bottleneck (`STATUS`-First)
Under `STATUS → CLASS → TRACE → PATCH`, the model must emit the binary verdict on the very first assistant token:

$$P_\theta(\text{STATUS} \mid x)$$

In a single forward pass over a 3B 4-bit transformer, subtle multi-clause security invariants—such as distinguishing `if ip.is_private:` (misses link-local `169.254.169.254`) from `if not ip.is_global:`, or checking whether a SQLAlchemy `select()` binds `owner_id == user.id`—exceed the model's one-step representational capacity. When fine-tuning removed the base model's naive sink heuristics, the `STATUS`-first adapters (`v2_s8`, `v3_r8`) dropped Safe FPR from `30.0% → 13.3%`, but vulnerability recall fell (`70% → 50–60%`) and ROC-AUC plateaued at `0.7450`.

### 4.2 Explicit Control-Flow Conditioning (`TRACE`-First)
Reordering the schema to `TRACE → STATUS → CLASS → PATCH` changes the decision distribution to:

$$P_\theta(\text{STATUS} \mid x, \hat{z}), \quad \hat{z} \sim P_\theta(\text{TRACE} \mid x)$$

Generating a concise 1-sentence `TRACE` allocates autoregressive attention steps to explicitly name the untrusted input, the sensitive sink, and whether a valid control blocks exploitation *before* the model commits to `STATUS`. Conditioning `STATUS` on $\hat{z}$ lifted:
- **STATUS accuracy:** `72.0% → 86.0%` (`+14.0%`)
- **Vuln recall:** `50.0% → 75.0%` (`+25.0%`)
- **Safe FPR:** `13.3% → 6.7%` (halved)
- **F1 (@ 0.50):** `0.545 → 0.811` (`+0.266`)
- **ROC-AUC:** `0.7450 → 0.8467` (`+0.1017`)

### 4.3 Bimodal Post-`TRACE` Calibration
A notable side effect of `TRACE`-first conditioning is **bimodal probability sharpening**: once the model finishes writing `TRACE`, its next-token distribution after `STATUS:` becomes nearly deterministic (`~99.9%` if `TRACE` identified a flaw; `~0.1%` if `TRACE` judged the endpoint safe). Empirically, `v4_trace` produced identical Recall (`75%`) and FPR (`6.7%`) across every threshold from `0.20` to `0.75`, and per-class mean `P_vuln` closely matched per-class recall (`100%` / `99.99%` on `DESERIALIZATION`, `80%` / `80.00%` on `PATH_TRAVERSAL`, `60%` / `60.08%` on `AUTHZ_IDOR`). This proves that remaining errors are no longer calibration errors at the `STATUS` token—they originate upstream in `TRACE` reasoning.

---

## 5. Evaluation Metrics & Calibration Diagnostics (`eval_audit.py`)

`eval_audit.py` evaluates both schema orders automatically and reports:
1. **Format validity**: strict regex match across all 4 required fields.
2. **Confusion matrix**: `TP`, `FN` (**Vuln Recall** $= \frac{TP}{TP+FN}$), `TN`, `FP` (**Safe FPR** $= \frac{FP}{TN+FP}$).
3. **Per-class vulnerability recall & mean `P_vuln`**: isolates which CWE categories lag behind.
4. **Exact ROC-AUC (Mann-Whitney $U$ equivalence)** over all `(positive, negative)` score pairs $\mathcal{P} \times \mathcal{N}$ (`20 × 30 = 600` pairs):

$$\text{ROC-AUC} = \frac{1}{|\mathcal{P}||\mathcal{N}|} \sum_{p \in \mathcal{P}} \sum_{n \in \mathcal{N}} \left(\mathbb{I}[s_p > s_n] + \tfrac{1}{2}\mathbb{I}[s_p = s_n]\right)$$

5. **Threshold sweep (`0.05` → `0.75`)**: distinguishes **calibration problems** (high ROC-AUC, poor `0.50` cutoff—fixable by changing threshold) from **discrimination ceilings** (mediocre ROC-AUC across all cutoffs—requiring data or architectural changes).

---

## 6. Mechanistic Interpretability & Weight Diagnostics

To verify *how* LoRA modifies the model rather than treating fine-tuning as a black box, three diagnostic tools inspect the weights and logits directly.

### 6.1 The Transformer Residual Stream (`o_proj` and `down_proj`)
In Qwen2.5-3B (36 layers, hidden dimension $d_{\text{model}} = 2048$), each layer reads from and adds into a shared vector space—the **residual stream** $h \in \mathbb{R}^{2048}$:

$$h^{(\ell + \frac{1}{2})} = h^{(\ell)} + \text{Attn}_\ell(\text{Norm}(h^{(\ell)})), \qquad h^{(\ell + 1)} = h^{(\ell + \frac{1}{2})} + \text{MLP}_\ell(\text{Norm}(h^{(\ell + \frac{1}{2})}))$$

Inside each transformer block, seven linear projections are adapted by LoRA, falling into **internal** vs. **residual-writing** roles:
- **Self-Attention:** `q_proj`, `k_proj`, `v_proj` project $h$ *out* of the residual stream into per-head query/key/value spaces; after attention mixes information across token positions, **`o_proj` (output projection)** maps the concatenated attention heads **back into $\mathbb{R}^{d_{\text{model}}}$** and adds the result to the residual stream.
- **SwiGLU MLP:** `gate_proj` and `up_proj` expand $h$ from $d_{\text{model}} = 2048$ into a much wider intermediate feature space ($d_{\text{ff}} = 11008$ in Qwen2.5-3B) where nonlinear feature combinations fire; **`down_proj` (downward projection)** then compresses that intermediate representation **back down into $\mathbb{R}^{d_{\text{model}}}$** and adds it to the residual stream.

Finally, the unembedding matrix $W_U \in \mathbb{R}^{|V| \times d_{\text{model}}}$ projects $h^{(36)}$ onto vocabulary logits $z = W_U \text{Norm}(h^{(36)})$. Because only `o_proj` and `down_proj` output directly into the shared $d_{\text{model}}$ coordinate system (the same space whose rows are vocabulary embeddings in $W_U$), their singular vectors can be projected directly onto the vocabulary via logit-lens.

### 6.2 Static Weight SVD & Logit-Lens (`inspect_weights.py`)
Without running any prompt, `inspect_weights.py` dequantizes $W_0$ and $W_U$ and computes three diagnostics per adapted matrix:

1. **Relative Frobenius update:**
   $$\rho = \frac{\|\Delta W\|_F}{\|W_0\|_F}, \qquad \Delta W = \alpha (A B)^T$$
   Quantifies how strongly each layer moved relative to its pretrained weights (`~0.5%–5%` is typical healthy adaptation; `<0.1%` suggests under-scaling; `>15%` signals aggressive overwriting).
2. **Singular Value Concentration (Top-1 SV Energy):**
   Decomposing $\Delta W = U \Sigma V^T$ (with at most $r$ nonzero singular values $\sigma_1 \ge \dots \ge \sigma_r$):
   $$E_1 = \frac{\sigma_1^2}{\sum_{i=1}^{r} \sigma_i^2}$$
   High $E_1$ (`60%–95%`) means the adapter collapsed into a single dominant steering direction; lower $E_1$ (`20%–40%` at $r=8$, where uniform is `12.5%`) indicates multiple independent rank directions are actively utilized across vulnerability classes.
3. **Residual-Stream Logit-Lens (`o_proj` & `down_proj` only):**
   For matrices where $d_{\text{out}} = d_{\text{model}}$, we normalize rows of $W_U$ and compute cosine alignment $W_U^{\text{norm}} u_1$ with the top left singular vector $u_1$, printing top (`+[...]`) and bottom (`-[...]`) vocabulary tokens.
   - **SVD Sign Ambiguity Caveat:** Because $(-u_1)\sigma_1(-v_1^T) = u_1\sigma_1 v_1^T$, the signs of `+` and `-` can flip arbitrarily. Interpret `+[...]` and `-[...]` as the **two opposite poles of one learned axis**, and focus primarily on the final layers (`31–35`), where residual directions align cleanly with output tokens.

### 6.3 Prompt-Level Probability vs. Logit Shifts (`compare_logits.py`): Bidirectional Semantic Steering & Schema Sharpening
Given a concrete endpoint probe, `compare_logits.py` compares the frozen base model against the LoRA-adapted model right after `STATUS:` (filtering out `0.00% → 0.00%` noise via `--min-prob`) and reports **both** $\Delta p = p_{\text{tuned}} - p_{\text{base}}$ and raw pre-softmax $\Delta z = z_{\text{tuned}} - z_{\text{base}}$.

Probing `adapters_v4_trace` (`--schema trace-first`) in **both polarities**—a vulnerable IDOR route (`get_doc`) and a hardened safe file route (`download_report` with `.resolve()` + `.is_relative_to()`)—demonstrates **symmetric, bidirectional semantic steering** rather than a constant class bias:

#### Vulnerable Probe (`get_doc` — missing `owner_id == user.id`)

| Token | Base → Tuned Prob | $\Delta p$ | $\Delta \text{logit}$ | Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| `' V'` (`VULNERABLE`) | `96.28% → 99.99%` | `+3.71%` | **`+9.48`** | Target schema token strongly amplified |
| `' Vulner'` | `0.24% → 0.00%` | `-0.23%` | **`+5.18`** | Semantic unsafe synonym boosted in logits, squeezed by softmax |
| `' UN'` / `' UNS'` | `0.06–0.08% → 0.00%` | `-0.07%` | **`+4.75` / `+3.98`** | Semantic unsafe synonyms boosted in logits, squeezed by softmax |
| `' SAFE'` | `2.37% → 0.00%` | `-2.37%` | **`-1.72`** | Opposite class genuinely suppressed in logit & prob space |
| `' NONE'` / `' None'` | `0.08–0.40% → 0.00%` | `-0.40%` | **`-1.83` / `-0.77`** | Safe/null tokens suppressed in logit & prob space |

#### Hardened Safe Probe (`files.py` — `Path.resolve()` + `is_relative_to()`)

| Token | Base → Tuned Prob | $\Delta p$ | $\Delta \text{logit}$ | Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| `' SAFE'` | `63.77% → 99.90%` | **`+36.13%`** | **`+8.64`** | Decisive calibration lift over hesitant base model (`63.8%`) |
| `'SAFE'` / `' safe'` | `0.04–0.07% → 0.00–0.01%` | `-0.06%` | **`+5.74` / `+4.50`** | Safe variants boosted in logits, outrun by canonical `' SAFE'` |
| `' OK'` / `' SEC'` | `0.01–0.02% → 0.00%` | `-0.02%` | **`+5.63` / `+4.82`** | Semantic safe/secure synonyms boosted in raw logit space |
| `' Vulner'` | `0.05% → 0.00%` | `-0.05%` | **`-8.63`** | Exact mirror suppression of the vulnerable concept pole |
| `'V'` | `0.01% → 0.00%` | `-0.01%` | **`-2.18`** | Suppresses non-spaced vulnerable prefix |
| `' None'` / `' **'` / `' UNKNOWN'` | `0.01–0.53% → 0.00%` | `-0.53%` | **`-1.91` / `-1.04` / `-0.62`** | Suppresses markdown bold (`**SAFE**`), null, and hedging |

#### Key Mechanistic Implications
1. **True bidirectional concept axis:** Rather than shifting a static output bias toward one label, the adapter reverses polarity cleanly depending on the security control verified in `TRACE`—pushing the entire *unsafe* synonym family (`' V'`, `' Vulner'`, `' UN'`, `' UNS'`) up on vulnerable code (`+4` to `+9.5` logits) and flipping to push the entire *safe* synonym family (`' SAFE'`, `'SAFE'`, `' OK'`, `' SEC'`, `' safe'`) up on hardened code (`+4.5` to `+8.64` logits) while suppressing `' Vulner'` by `-8.63`.
2. **Large calibration gain over base:** On the hardened file route, the base model was noticeably uncertain (`63.77%` `SAFE`), whereas LoRA sharpened confidence to **`99.90%` (`+36.13%`)** while eliminating markdown formatting (`' **' -1.04`) and hedging (`' UNKNOWN' -0.62`).
3. **$\Delta p$ vs. $\Delta \text{logit}$ separation:** Under `--sort-by prob`, softmax zero-sum competition reveals *schema sharpening* (canonical `' V'` and `' SAFE'` outrun capitalization/spacing variants like `' Vulner'`, `'SAFE'`, and `' safe'` by `3–4+` logits, squeezing them to `0.00%`). Under `--sort-by logit`, pre-softmax scores reveal the underlying *semantic concept shift*.

### 6.4 Inference-Time Scale Sensitivity (`alpha_sweep.py`)
`alpha_sweep.py` mutates `module.scale = alpha` across all `LoRALinear` layers in memory ($\alpha \in [0.0, \dots, 12.0]$) without retraining. Because $\alpha = 0.0$ recovers the exact frozen base model, sweeping $\alpha$ exposes whether an adapter learned the right direction at an insufficient magnitude (guiding whether to raise `scale` and halve `learning_rate` in `lora_config.yaml`).

---

## 7. Controlled Ablation Summary

All models evaluated greedily (`temp=0.0`) on the exact same **50 held-out endpoints** (`20` vulnerable / `30` safe):

| Run | Schema | Train (`VULN/SAFE`) | LoRA (`r, s, L`) | STATUS Acc | Vuln Recall | Safe FPR | F1 (`@0.50`) | ROC-AUC |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Frozen base (`none`) | `status-first` | — | — | `70.0%` | `70.0%` (`14/20`) | `30.0%` (`9/30`) | `0.651` | — |
| `v2_s8` (iter 240) | `status-first` | `190` (`40/60`) | `4, 8.0, 12` | `66.0%` | `20.0%` (`4/20`) | `3.3%` (`1/30`) | `0.320` | — |
| `v2_s8` (iter 360) | `status-first` | `190` (`40/60`) | `4, 8.0, 12` | `76.0%` | `60.0%` (`12/20`) | `13.3%` (`4/30`) | `0.667` | — |
| `v3_r8` (iter 150) | `status-first` | `228` (`50/50`) | `8, 8.0, 16` | `72.0%` | `50.0%` (`10/20`) | `13.3%` (`4/30`) | `0.545` | `0.7450` |
| **`v4_trace` (iter 150)** | **`trace-first`** | **`228` (`50/50`)** | **`8, 8.0, 16`** | **`86.0%`** | **`75.0%` (`15/20`)** | **`6.7%` (`2/30`)** | **`0.811`** | **`0.8467`** |

**Per-class breakdown (`v4_trace`):** `DESERIALIZATION` `5/5 (100%)`, `PATH_TRAVERSAL` `4/5 (80%)`, `AUTHZ_IDOR` `3/5 (60%)`, `SSRF` `3/5 (60%)`.

---

## 8. Systems Architecture for Practical Pre-Commit Use (`lora_audit/scanner.py`)

To make a 2 GB local model ergonomic in a `git commit` hook, `lora_audit/scanner.py` uses a four-stage funnel:

1. **Zero-MLX fast path (`< 0.2s`):** `mlx` and `mlx_lm` are lazily imported only if at least one uncached, non-ignored FastAPI route was modified in `git diff --cached --unified=0`. Commits touching tests, utilities, or docs exit immediately without loading weights.
2. **1-hop AST context enrichment:** Extracts each touched `@app.*` / `@router.*` handler together with module-level `UPPERCASE` constants, `APIRouter(...)` declarations (preserving router-wide `dependencies=[Depends(...)]`), and referenced same-file helper functions (≤ 25 lines).
3. **Content-hash cache (`.lora-audit-cache.json`):** Keyed by `sha256(adapter_fingerprint + extracted_context)` so amending or retrying commits skips already-audited routes.
4. **Class-scoped inline suppressions & exit policy:** Comments such as `# lora-audit: ignore[AUTHZ_IDOR] -- public catalog` suppress only the named class while still failing if another vulnerability class is introduced. `--fail-on vulnerable` exits `1` only on `[!!!] VULNERABLE`, keeping borderline `[???]` findings (`P_vuln > 0.05`) as non-blocking warnings.

---

## 9. Limitations & Future Directions

- **Single-file AST scope:** Cross-module authorization dependencies or SSRF validation helpers imported from other files are not yet resolved into the snippet context.
- **Narrow CWE coverage:** Currently covers 4 vulnerability classes; expanding to SQLi, SSTI, command injection, and JWT/crypto flaws follows the same contrastive-pair + hard-negative methodology.
- **Closing the remaining `AUTHZ_IDOR` / `SSRF` misses:** Inspecting the 5 missed validation `TRACE`s and structuring `TRACE` as a 2-step checklist (1. untrusted input → sink; 2. verify whether control prevents bypass) is the most direct path toward `90%+` recall on a 3B model.
- **Hybrid deployment:** Pairing deterministic sub-millisecond AST linters (Ruff/Bandit) for syntactic sinks (`pickle.loads`, `yaml.unsafe_load`) with this local LoRA for semantic/contextual checks (`AUTHZ_IDOR`, subtle `SSRF` bypasses) offers the best latency-to-recall tradeoff.

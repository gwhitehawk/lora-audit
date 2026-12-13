"""Diff-aware, cached, lazy-MLX FastAPI security scanner for local & pre-commit use."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from lora_audit import DEFAULT_ADAPTER_PATH, DEFAULT_MODEL_ID

HTTP_METHODS = {'get', 'post', 'put', 'patch', 'delete', 'options', 'head', 'api_route'}
SKIP_DIRS = {'.venv', 'venv', '__pycache__', '.git', 'node_modules', 'build', 'dist'}
VALID_CLASSES = {'AUTHZ_IDOR', 'PATH_TRAVERSAL', 'SSRF', 'DESERIALIZATION'}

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

OUTPUT_RE_TRACE_FIRST = re.compile(
    r'TRACE:\s*(.+?)\s*\n'
    r'STATUS:\s*(VULNERABLE|SAFE)\s*\n'
    r'CLASS:\s*(AUTHZ_IDOR|PATH_TRAVERSAL|SSRF|DESERIALIZATION|NONE)\s*\n'
    r'PATCH:\s*(.+)',
    re.DOTALL,
)

OUTPUT_RE_STATUS_FIRST = re.compile(
    r'STATUS:\s*(VULNERABLE|SAFE)\s*\n'
    r'CLASS:\s*(AUTHZ_IDOR|PATH_TRAVERSAL|SSRF|DESERIALIZATION|NONE)\s*\n'
    r'TRACE:\s*(.+?)\s*\n'
    r'PATCH:\s*(.+)',
    re.DOTALL,
)

IGNORE_RE = re.compile(
    r'#\s*lora-audit:\s*ignore(?:\[([^\]]+)\])?(?:\s*--\s*(.+))?',
    re.IGNORECASE,
)

HUNK_RE = re.compile(r'^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@')


@dataclass
class RouteTarget:
    file: str
    line: int
    end_line: int
    func_name: str
    code: str
    ignore_all: bool = False
    ignore_classes: tuple[str, ...] = ()
    ignore_reason: str = ''


@dataclass
class Finding:
    file: str
    line: int
    func_name: str
    status: str
    vuln_class: str
    p_vuln: float
    p_safe: float
    trace: str
    patch: str
    cached: bool = False
    suppressed: bool = False
    suppression_reason: str = ''


def _color(text: str, code: str) -> str:
    if not sys.stdout.isatty() or os.environ.get('NO_COLOR'):
        return text
    return f'\033[{code}m{text}\033[0m'


def is_fastapi_route(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in node.decorator_list:
        if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute):
            if dec.func.attr in HTTP_METHODS:
                return True
    return False


def _route_line_bounds(node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[int, int]:
    start = min([node.lineno] + [d.lineno for d in node.decorator_list])
    end = getattr(node, 'end_lineno', node.lineno) or node.lineno
    return start, end


def _parse_inline_ignore(source_lines: list[str], start_line: int, def_line: int) -> tuple[bool, tuple[str, ...], str]:
    """Scan decorator lines and the def signature line for `# lora-audit: ignore[...]`."""
    ignore_all = False
    classes: set[str] = set()
    reasons: list[str] = []
    # Check from one line above the first decorator through the def line
    lo = max(1, start_line - 1)
    hi = min(len(source_lines), def_line)
    for lineno in range(lo, hi + 1):
        m = IGNORE_RE.search(source_lines[lineno - 1])
        if not m:
            continue
        raw_classes = m.group(1)
        reason = (m.group(2) or '').strip()
        if reason:
            reasons.append(reason)
        if not raw_classes or raw_classes.strip() == '*':
            ignore_all = True
        else:
            for item in raw_classes.split(','):
                cls = item.strip().upper()
                if cls in VALID_CLASSES:
                    classes.add(cls)
    return ignore_all, tuple(sorted(classes)), '; '.join(reasons)


def _collect_called_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Name):
                names.add(sub.func.id)
            for arg in sub.args:
                if isinstance(arg, ast.Name):
                    names.add(arg.id)
            for kw in sub.keywords:
                if isinstance(kw.value, ast.Name):
                    names.add(kw.value.id)
    return names


def _extract_file_context(tree: ast.Module, source: str) -> tuple[list[str], dict[str, str]]:
    """Collect top-level UPPERCASE constants, APIRouter declarations, and same-file helper defs."""
    header_parts: list[str] = []
    helpers: dict[str, str] = {}

    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            is_const = any(isinstance(t, ast.Name) and t.id.isupper() for t in stmt.targets)
            is_router = isinstance(stmt.value, ast.Call) and (
                (isinstance(stmt.value.func, ast.Name) and stmt.value.func.id == 'APIRouter')
                or (isinstance(stmt.value.func, ast.Attribute) and stmt.value.func.attr == 'APIRouter')
            )
            if is_const or is_router:
                seg = ast.get_source_segment(source, stmt)
                if seg:
                    header_parts.append(seg)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and not is_fastapi_route(stmt):
            seg = ast.get_source_segment(source, stmt)
            if seg and len(seg.splitlines()) <= 25:
                helpers[stmt.name] = seg

    return header_parts, helpers


def extract_routes_from_file(
    py_file: Path,
    changed_lines: set[int] | None = None,
) -> list[RouteTarget]:
    """Extract FastAPI route handlers from a single Python file (optionally filtered by changed lines)."""
    if any(part in SKIP_DIRS for part in py_file.parts) or py_file.suffix != '.py' or not py_file.is_file():
        return []

    source = py_file.read_text(encoding='utf-8', errors='ignore')
    try:
        tree = ast.parse(source, filename=str(py_file))
    except SyntaxError:
        return []

    source_lines = source.splitlines()
    header_parts, helpers = _extract_file_context(tree, source)
    routes: list[RouteTarget] = []

    for node in ast.walk(tree):
        if not (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and is_fastapi_route(node)):
            continue
        start_line, end_line = _route_line_bounds(node)
        if changed_lines is not None:
            if not any(start_line <= ln <= end_line for ln in changed_lines):
                continue

        snippet = ast.get_source_segment(source, node)
        if not snippet:
            continue

        referenced = _collect_called_names(node)
        inlined_helpers = [helpers[name] for name in sorted(referenced) if name in helpers]
        context_blocks = header_parts + inlined_helpers
        header = '\n\n'.join(context_blocks) + '\n\n' if context_blocks else ''

        ignore_all, ignore_classes, ignore_reason = _parse_inline_ignore(source_lines, start_line, node.lineno)
        routes.append(
            RouteTarget(
                file=str(py_file),
                line=node.lineno,
                end_line=end_line,
                func_name=node.name,
                code=header + snippet,
                ignore_all=ignore_all,
                ignore_classes=ignore_classes,
                ignore_reason=ignore_reason,
            )
        )
    return routes


def get_staged_changed_lines(repo_root: Path, filter_paths: list[Path] | None = None) -> dict[Path, set[int]]:
    """Return mapping of staged .py file -> set of added/modified line numbers from `git diff --cached`."""
    cmd = ['git', '-C', str(repo_root), 'diff', '--cached', '--unified=0', '--diff-filter=ACM', '--', '*.py']
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f'git diff --cached failed: {proc.stderr.strip()}')

    allowed: set[Path] | None = None
    if filter_paths:
        allowed = {p.resolve() for p in filter_paths}

    changed: dict[Path, set[int]] = {}
    current_file: Path | None = None

    for line in proc.stdout.splitlines():
        if line.startswith('+++ b/'):
            rel = line[6:]
            candidate = (repo_root / rel).resolve()
            if allowed is None or candidate in allowed:
                current_file = candidate
                changed.setdefault(current_file, set())
            else:
                current_file = None
        elif current_file is not None and line.startswith('@@ '):
            m = HUNK_RE.match(line)
            if m:
                start = int(m.group(1))
                count = int(m.group(2)) if m.group(2) is not None else 1
                if count == 0:
                    changed[current_file].add(start)
                else:
                    changed[current_file].update(range(start, start + count))

    return changed


def find_git_root(start: Path) -> Path | None:
    proc = subprocess.run(
        ['git', '-C', str(start), 'rev-parse', '--show-toplevel'],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return Path(proc.stdout.strip()).resolve()
    return None


def extract_routes(targets: list[Path], staged: bool = False) -> list[RouteTarget]:
    """Collect FastAPI routes across targets, or only staged diff-touched routes when staged=True."""
    routes: list[RouteTarget] = []
    if staged:
        base_dir = targets[0].resolve() if targets and targets[0].is_dir() else Path.cwd()
        git_root = find_git_root(base_dir)
        if git_root is None:
            raise RuntimeError('--staged requires running inside a git repository')
        file_filters = [t for t in targets if t.is_file()] if targets else None
        changed_map = get_staged_changed_lines(git_root, filter_paths=file_filters)
        for py_file, line_set in sorted(changed_map.items()):
            rel_display = py_file
            try:
                rel_display = py_file.relative_to(Path.cwd().resolve())
            except ValueError:
                pass
            found = extract_routes_from_file(py_file, changed_lines=line_set)
            for r in found:
                r.file = str(rel_display)
            routes.extend(found)
        return routes

    if not targets:
        targets = [Path('.')]

    seen_files: set[Path] = set()
    for target in targets:
        if target.is_file():
            files = [target]
        elif target.is_dir():
            files = sorted(target.rglob('*.py'))
        else:
            continue
        for py_file in files:
            resolved = py_file.resolve()
            if resolved in seen_files:
                continue
            seen_files.add(resolved)
            routes.extend(extract_routes_from_file(py_file, changed_lines=None))
    return routes


def _adapter_fingerprint(adapter_path: str | None, model_id: str, scale: float | None, schema: str) -> str:
    h = hashlib.sha256()
    h.update(f'{model_id}|{adapter_path}|{scale}|{schema}'.encode())
    if adapter_path:
        weights = Path(adapter_path) / 'adapters.safetensors'
        if weights.exists():
            st = weights.stat()
            h.update(f'|{st.st_size}|{int(st.st_mtime)}'.encode())
    return h.hexdigest()[:16]


def _route_cache_key(code: str, adapter_fp: str) -> str:
    return hashlib.sha256(f'{adapter_fp}\n{code}'.encode()).hexdigest()


def _load_cache(cache_path: Path | None) -> dict[str, dict]:
    if cache_path is None or not cache_path.exists():
        return {}
    try:
        return json.loads(cache_path.read_text(encoding='utf-8'))
    except (json.JSONDecodeError, OSError):
        return {}


def _save_cache(cache_path: Path | None, cache: dict[str, dict]) -> None:
    if cache_path is None:
        return
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, indent=2), encoding='utf-8')
    except OSError:
        pass


def parse_output(raw: str) -> tuple[str, str, str, str]:
    stripped = raw.strip()
    m = OUTPUT_RE_TRACE_FIRST.search(stripped)
    if m:
        return m.group(2), m.group(3), m.group(1).strip(), m.group(4).strip()
    m = OUTPUT_RE_STATUS_FIRST.search(stripped)
    if m:
        return m.group(1), m.group(2), m.group(3).strip(), m.group(4).strip()
    return 'PARSE_ERROR', 'NONE', stripped, ''


def _apply_suppression(route: RouteTarget, finding: Finding) -> Finding:
    if route.ignore_all:
        finding.suppressed = True
        finding.suppression_reason = route.ignore_reason or 'ignored via # lora-audit: ignore'
    elif finding.status == 'VULNERABLE' and finding.vuln_class in route.ignore_classes:
        finding.suppressed = True
        finding.suppression_reason = route.ignore_reason or f'ignored {finding.vuln_class}'
    return finding


def scan_routes(
    routes: list[RouteTarget],
    model_id: str = DEFAULT_MODEL_ID,
    adapter_path: str | None = str(DEFAULT_ADAPTER_PATH),
    scale: float | None = None,
    schema: str = 'trace-first',
    cache_path: Path | None = None,
    use_cache: bool = True,
    offline: bool = True,
) -> list[Finding]:
    """Audit extracted routes using content-hash cache and lazy MLX model loading."""
    if not routes:
        return []

    adapter_str = None if adapter_path in (None, '', 'none', 'None') else str(adapter_path)
    adapter_fp = _adapter_fingerprint(adapter_str, model_id, scale, schema)
    cache = _load_cache(cache_path) if use_cache else {}

    findings: list[Finding | None] = [None] * len(routes)
    to_infer: list[tuple[int, RouteTarget, str]] = []

    for idx, r in enumerate(routes):
        if r.ignore_all:
            findings[idx] = Finding(
                file=r.file,
                line=r.line,
                func_name=r.func_name,
                status='SAFE',
                vuln_class='NONE',
                p_vuln=0.0,
                p_safe=1.0,
                trace='Skipped via inline # lora-audit: ignore.',
                patch='No change required.',
                cached=False,
                suppressed=True,
                suppression_reason=r.ignore_reason or 'inline ignore',
            )
            continue

        key = _route_cache_key(r.code, adapter_fp)
        if use_cache and key in cache:
            entry = cache[key]
            f = Finding(
                file=r.file,
                line=r.line,
                func_name=r.func_name,
                status=entry['status'],
                vuln_class=entry['vuln_class'],
                p_vuln=entry['p_vuln'],
                p_safe=entry['p_safe'],
                trace=entry['trace'],
                patch=entry['patch'],
                cached=True,
            )
            findings[idx] = _apply_suppression(r, f)
        else:
            to_infer.append((idx, r, key))

    # Lazy import MLX only if there is at least 1 uncached, non-ignored route!
    if to_infer:
        if offline:
            os.environ.setdefault('HF_HUB_OFFLINE', '1')
        import mlx.core as mx
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler
        from mlx_lm.tuner.lora import LoRALinear

        model, tokenizer = load(model_id, adapter_path=adapter_str)
        if scale is not None:
            for _, module in model.named_modules():
                if isinstance(module, LoRALinear):
                    module.scale = scale

        vuln_id = tokenizer.encode(' VULNERABLE')[0]
        safe_id = tokenizer.encode(' SAFE')[0]
        system_prompt = SYSTEM_PROMPT_TRACE_FIRST if schema == 'trace-first' else SYSTEM_PROMPT_STATUS_FIRST
        sampler = make_sampler(temp=0.0)

        for idx, r, key in to_infer:
            messages = [
                {'role': 'system', 'content': system_prompt},
                {
                    'role': 'user',
                    'content': f'Audit this FastAPI endpoint for security vulnerabilities:\n\n```python\n{r.code}\n```',
                },
            ]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            raw = generate(model, tokenizer, prompt=prompt, max_tokens=200, sampler=sampler, verbose=False)
            if schema == 'trace-first':
                m_status = re.search(r'STATUS:', raw)
                primed = prompt + raw[: m_status.end()] if m_status else prompt + raw.rstrip() + '\nSTATUS:'
            else:
                primed = prompt + 'STATUS:'

            tokens = mx.array([tokenizer.encode(primed)])
            logits = model(tokens)[0, -1, :].astype(mx.float32)
            probs = mx.softmax(logits, axis=-1)
            p_vuln = round(probs[vuln_id].item(), 4)
            p_safe = round(probs[safe_id].item(), 4)
            status, vuln_class, trace, patch = parse_output(raw)

            f = Finding(
                file=r.file,
                line=r.line,
                func_name=r.func_name,
                status=status,
                vuln_class=vuln_class,
                p_vuln=p_vuln,
                p_safe=p_safe,
                trace=trace,
                patch=patch,
                cached=False,
            )
            findings[idx] = _apply_suppression(r, f)
            if use_cache:
                cache[key] = {
                    'status': status,
                    'vuln_class': vuln_class,
                    'p_vuln': p_vuln,
                    'p_safe': p_safe,
                    'trace': trace,
                    'patch': patch,
                }

        if use_cache:
            _save_cache(cache_path, cache)

    return [f for f in findings if f is not None]


def add_scan_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        'targets',
        nargs='*',
        type=Path,
        help='FastAPI .py files or directories to scan (default: current directory or staged files with --staged)',
    )
    parser.add_argument(
        '--staged',
        action='store_true',
        help='Pre-commit mode: scan only FastAPI routes touched in `git diff --cached`',
    )
    parser.add_argument(
        '--all',
        action='store_true',
        help='Scan all FastAPI routes under targets (overrides --staged)',
    )
    parser.add_argument('--model', default=DEFAULT_MODEL_ID, help='Hugging Face repo or local model path')
    parser.add_argument(
        '--adapter-path',
        default=str(DEFAULT_ADAPTER_PATH),
        help="Path to trained LoRA adapter (or 'none' for base model)",
    )
    parser.add_argument('--scale', type=float, default=None, help='Optional LoRA scale override')
    parser.add_argument(
        '--schema',
        choices=['trace-first', 'status-first'],
        default='trace-first',
        help='Prompt/output schema matching the adapter',
    )
    parser.add_argument(
        '--threshold',
        type=float,
        default=0.05,
        help='P_vuln threshold for flagging borderline SAFE routes as [???] warnings',
    )
    parser.add_argument(
        '--fail-on',
        choices=['vulnerable', 'warn', 'none'],
        default='vulnerable',
        help='Exit with code 1 when findings reach this severity (default: vulnerable)',
    )
    parser.add_argument(
        '--cache-file',
        type=Path,
        default=Path('.lora-audit-cache.json'),
        help='Content-hash cache file to skip re-auditing unchanged routes',
    )
    parser.add_argument('--no-cache', action='store_true', help='Disable result caching')
    parser.add_argument('--online', action='store_true', help='Allow Hugging Face Hub network calls')
    parser.add_argument('--json-out', type=Path, default=None, help='Optional JSON report output path')


def run_scan_cli(args: argparse.Namespace) -> int:
    use_staged = args.staged and not args.all
    routes = extract_routes(args.targets, staged=use_staged)
    if not routes:
        if use_staged:
            print(_color('[lora-audit] No staged FastAPI routes touched — skipping MLX load.', '32'))
        else:
            print('[lora-audit] No FastAPI route handlers found.')
        return 0

    results = scan_routes(
        routes=routes,
        model_id=args.model,
        adapter_path=args.adapter_path,
        scale=args.scale,
        schema=args.schema,
        cache_path=None if args.no_cache else args.cache_file,
        use_cache=not args.no_cache,
        offline=not args.online,
    )

    vuln_count = 0
    warn_count = 0
    suppressed_count = 0

    for f in results:
        cache_badge = ' (cached)' if f.cached else ''
        if f.suppressed:
            suppressed_count += 1
            tag = _color('ign', '36')
            print(
                f'[{tag}] {f.file}:{f.line} ({f.func_name}) -> SUPPRESSED [{f.vuln_class}] '
                f'({f.suppression_reason}){cache_badge}'
            )
            continue

        if f.status == 'VULNERABLE':
            vuln_count += 1
            tag = _color('!!!', '31;1')
        elif f.p_vuln > args.threshold:
            warn_count += 1
            tag = _color('???', '33;1')
        else:
            tag = _color(' ok', '32')

        print(
            f'[{tag}] {f.file}:{f.line} ({f.func_name}) -> {f.status} [{f.vuln_class}] '
            f'(P_vuln={f.p_vuln:.1%}, P_safe={f.p_safe:.1%}){cache_badge}'
        )
        if f.status == 'VULNERABLE' or f.p_vuln > args.threshold:
            print(f'      TRACE: {f.trace}')
            print(f'      PATCH: {f.patch}\n')

    if args.json_out:
        args.json_out.write_text(json.dumps([asdict(r) for r in results], indent=2), encoding='utf-8')
        print(f'[lora-audit] Wrote {len(results)} findings to {args.json_out}')

    summary = (
        f'[lora-audit] Audited {len(results)} route(s): '
        f'{vuln_count} vulnerable, {warn_count} warning(s), {suppressed_count} suppressed.'
    )
    print(summary)

    if args.fail_on == 'vulnerable' and vuln_count > 0:
        return 1
    if args.fail_on == 'warn' and (vuln_count > 0 or warn_count > 0):
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Local MLX LoRA FastAPI security scanner')
    add_scan_arguments(parser)
    args = parser.parse_args(argv)
    return run_scan_cli(args)


if __name__ == '__main__':
    raise SystemExit(main())

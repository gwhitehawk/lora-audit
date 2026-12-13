"""Backwards-compatible CLI entrypoint for FastAPI security scanning.

Delegates to `lora_audit.scanner` (supports lazy MLX loading, `--staged`,
content-hash caching, inline `# lora-audit: ignore[CLASS]` comments, and
both `trace-first` and `status-first` adapters).
"""

from lora_audit.scanner import Finding, RouteTarget, extract_routes, main, scan_routes

__all__ = ['Finding', 'RouteTarget', 'extract_routes', 'scan_routes', 'main']

if __name__ == '__main__':
    raise SystemExit(main())

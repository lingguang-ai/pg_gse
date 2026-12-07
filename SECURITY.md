# Security Policy

## Supported Versions

| `pg_gse` Version | PostgreSQL Versions | Supported |
|---|---|---|
| `0.2.x` | 14, 15, 16, 17, 18 | ✅ Yes |
| `0.1.x` | 17, 18 | ❌ Upgrade to `0.2.x` |

## Reporting a Vulnerability

If you discover a security vulnerability (for example, memory safety issues in
the PostgreSQL FFI boundary, denial-of-service on malformed UTF-8/HTML input,
or privilege escalation via SPI / custom dictionary triggers):

1. **Do not** open a public GitHub issue.
2. Report privately via [GitHub Security Advisories](https://github.com/lingguang-ai/pg_gse/security/advisories/new) or contact the maintainer directly.
3. Include a minimal reproduction query or input string, PostgreSQL version, and `pg_gse` version.

We aim to acknowledge reports within 48 hours and release a fix promptly once confirmed.

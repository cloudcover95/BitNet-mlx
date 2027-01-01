# Security Policy — BitNet-mlx (`cloudcover95`)

## Local-First Execution Invariants
- **No Unattended Weight Downloads:** `model_pull` is locked to `false`. Conversion and quantization tools operate strictly on explicit, locally staged checkpoints.
- **Loopback Only:** Any local evaluation or telemetry harness binds exclusively to `127.0.0.1` (zero external binds, zero `docker.sock`).
- **Numerical & Memory Fail-Closed Gate:** 2-bit `I2_S` / `t5f` ternary packs fail closed on `NaN`/`Inf`, illegal `0b11` 2-bit lanes, `max_rel > 1e-6`, or `< 1.5x` block memory reduction.

## Verification
```bash
make gate
```

## Reporting Vulnerabilities
Report security issues privately via GitHub Security Advisories on `github.com/cloudcover95/BitNet-mlx`.

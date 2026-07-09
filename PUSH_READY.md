# Public Push-Ready Checklist

This directory is prepared as a source-first standalone runtime repository for a public,
long-term-maintained GitHub repo.

## Included

- `src/pi05_amd_runtime/` packaged runtime source
- `native/` C++/HIP source
- `scripts/` compatibility shims only
- pruned `reports/` runtime evidence and required small artifacts
- SO101 MuJoCo scene assets
- HF config/preprocessor metadata
- asset checksum manifest for excluded large weights

## Excluded

- virtual environments
- build outputs and generated `.so` files
- `__pycache__` and `.pyc`
- large HF safetensors:
  - `model.safetensors`
  - `vision_encoder_g47_runner.safetensors`
- generated prefix-LM slab BF16 cache under `reports/pi05_g267.../weights_bf16/`
- the historical 31GB `reports/` tree
- historical probe scripts outside the 18 compatibility shims

## Recommended Before Push

```bash
git init
git add .
git status --short
rg -n 'hf_[A-Za-z0-9]+' .
rg -n '/(home|Users)/' . --glob '!build/**' --glob '!**/__pycache__/**' --glob '!.git/**'
python -m compileall -q src
pi05-amd-runtime-audit --json-out reports/pi05_amd_runtime_scripts_boundary_audit_20260709.json
```

Expected source-tree status:

- no Hugging Face tokens in files
- no machine-local absolute paths in committed source/docs/reports
- migration audit passes
- no required `scripts/` artifact
- no file above GitHub's hard 100 MiB limit
- raw reports are path-sanitized before publication

Full deploy/completion audit additionally requires restoring the external model weights, restoring
or regenerating the prefix-LM slab BF16 cache, and building native outputs locally.

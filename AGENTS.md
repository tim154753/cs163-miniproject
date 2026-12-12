# Agent Rules

## Core Constraints
1. **Never** train on or modify `evaluation-scenes/dev.json`.
2. **Never** modify `mini-project-nav/code/onnx_policy.py` or `mini-project-nav/code/policy.py`.
3. **Coordinate & Unit Convention:** `dataset.py` uses `0.8 m` model units, while `export_onnx.py` requires raw meters with shape `[1, 5, 2]`.
4. **Always** explain your plan before editing files.

# Explanation & Token-Efficiency Rules
- After editing or creating code, provide a concise bullet-point summary (max 5 bullets) explaining:
  1. **What changed** (specific functions/tensors modified).
  2. **Why it matters** (how it affects training dynamics, coordinate frames, or closed-loop driving).
- Do NOT write line-by-line walkthroughs of boilerplate code (imports, argparse flags, file I/O) unless explicitly asked.
- Do NOT echo entire files back in chat; rely on editor diffs and summarize only the delta.

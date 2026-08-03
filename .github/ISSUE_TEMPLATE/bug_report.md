name: Bug report
about: Reproduce a failure running the FA-KeepLoRA reproduction
title: "[bug] "
labels: bug
assignees: ""

## What happened

<!-- A clear, concise description of the bug. -->

## How to reproduce

Paste the exact command(s) you ran.  Snippets are better than screenshots.

```bash
$ cd /mnt/diskone/dpo/fakeeplora
$ PYTHONPATH=. /home/rubin/anaconda3/envs/OpenRLHF/bin/python trainer/eval_strong_prompt.py \
      --model out/fa_keeplora_v3/fa_v3_merged \
      --test  data/raw/dpo_defects4j_full_eval_ast.jsonl \
      --output out/eval_real_full/fa_v3_strong.jsonl --limit 51
[error here]
```

## What I expected

## Environment

- OS / Linux distribution:
- Python version (`python --version`):
- CUDA version (`nvcc --version`):
- GPU model and memory (`nvidia-smi`):
- PyTorch + CUDA versions (`python -c "import torch; print(torch.__version__, torch.version.cuda)"`):
- transformers / peft / bitsandbytes versions:
- Defects4J env sourced? (`source /home/rubin/d4j_env.sh`)

## Logs

If applicable, attach the full last 50 lines of the relevant output and
a `python -c "..."` traceback.

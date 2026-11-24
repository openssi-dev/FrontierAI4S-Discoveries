#!/usr/bin/env bash
# Copy run B's resume state at every 5,000-step boundary (fork points for branch experiments).
# Order in train.py at a boundary: validate -> export checkpoints -> save_resume (atomic rename).
run=/workspace/research/runs/B-all-b32
out=/workspace/research/forks
while kill -0 "$1" 2>/dev/null; do
  step=$(/opt/glacier/bin/python - <<'PY'
import torch
s = torch.load('/workspace/research/runs/B-all-b32/last.ckpt', map_location='cpu', weights_only=False)
print(s['loop_state']['step'])
PY
)
  if [ $((step % 5000)) -eq 0 ] && [ ! -f "$out/B-step$(printf %07d "$step")-resume.ckpt" ]; then
    cp "$run/last.ckpt" "$out/.tmp-$step" && check=$(/opt/glacier/bin/python -c "
import torch
print(torch.load('$out/.tmp-$step', map_location='cpu', weights_only=False)['loop_state']['step'])") \
      && [ "$check" = "$step" ] && mv "$out/.tmp-$step" "$out/B-step$(printf %07d "$step")-resume.ckpt" && echo "grabbed $step"
  fi
  sleep 20
done

#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 3 ]]; then
    echo "Usage: $0 BATCH_PROFILES SEMANTIC_FEATURES OUTPUT_PACKAGE" >&2
    exit 2
fi
method=$(cd "$(dirname "$0")" && pwd)
train="$method/train"
batch="$1"
features="$2"
package="$3"
mkdir "$package"
cp "$method"/submission/{*.py,infer.sh,config.json,mean_calibration.json} "$package/"
export PYTHONPATH="$train${PYTHONPATH:+:$PYTHONPATH}"
python3 "$train/build_model.py" --data /workspace/data --contexts k562 jurkat hct116 hek293t \
    --output "$package" --batch-profiles "$batch"
python3 "$train/build_mixture.py" --data /workspace/data --package "$package" --batch-profiles "$batch"
python3 "$train/build_go.py" --package "$package"
python3 "$train/build_covariance.py" --package "$package"
python3 "$train/train_joint_context.py" --package "$package"
python3 "$train/train_covariance_angle.py" --package "$package"
python3 "$train/train_semantic_ridge.py" --package "$package" --features "$features"

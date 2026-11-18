#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

archive=data/CheXpert-v1.0-small.zip
dataset=data/CheXpert-v1.0-small
expected_bytes=11557753157
python_bin=${MEDEMBED_PYTHON:-.venv/bin/python}
mkdir -p data runs

if [[ ! -f "$dataset/train.csv" || ! -f "$dataset/valid.csv" ]]; then
    if [[ -n "${1:-}" ]]; then
        echo "Waiting for the existing download (PID $1)"
        while kill -0 "$1" 2>/dev/null; do
            sleep 30
        done
    fi
    downloaded=0
    if [[ -f "$archive" ]]; then
        downloaded=$(stat -c %s "$archive")
    fi
    if (( downloaded < expected_bytes )); then
        curl --fail --location --retry 8 --retry-delay 10 --continue-at - \
            https://download.cs.stanford.edu/deep/CheXpert-v1.0-small.zip \
            --output "$archive"
    fi

    echo "Checking archive integrity"
    "$python_bin" - "$archive" <<'PY'
import sys
import zipfile

with zipfile.ZipFile(sys.argv[1]) as archive:
    bad_member = archive.testzip()
    if bad_member is not None:
        raise SystemExit(f"Corrupt ZIP member: {bad_member}")
print("ZIP CRC check passed")
PY
    echo "Extracting CheXpert"
    "$python_bin" - "$archive" data <<'PY'
import sys
import zipfile

with zipfile.ZipFile(sys.argv[1]) as archive:
    archive.extractall(sys.argv[2])
PY
fi

for profile in pilot full; do
    if [[ -f "runs/$profile/timing.json" && -f "runs/$profile/summary.md" ]]; then
        echo "Already completed: $profile"
        continue
    fi
    echo "Running $profile"
    "$python_bin" -u medembed.py run --root "$dataset" \
        --output "runs/$profile" --profile "$profile" --device cpu
done

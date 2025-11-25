#!/bin/bash

REPO_ID="Turboyuuuu/pi05_ruler_500"
SOURCE_DIR="/data0/tengbo/openpi/checkpoints/pi05_full_ruler/pi05_ruler_500/20000"
TOKEN="ms-047e5c75-7b44-425f-9fd7-eb4d82aa43e6"
REMOTE_BASE="20000"

python ./scripts/upload_to_modelscope.py \
    --repo_id "$REPO_ID" \
    --source_dir "$SOURCE_DIR" \
    --token "$TOKEN" \
    --remote_base "$REMOTE_BASE"

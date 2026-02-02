# uv run scripts/compute_norm_stats.py --config-name pi05_tube

# uv run scripts/compute_norm_stats.py --config-name pi05_full_yellow_and_blue

# CUDA_VISIBLE_DEVICES=3 uv run scripts/compute_norm_stats.py --config-name pi05_full_ruler

CUDA_VISIBLE_DEVICES=0 uv run scripts/compute_norm_stats.py --config-name pi05_robotwin_place_dual_shoes
# CUDA_VISIBLE_DEVICES=0 uv run scripts/compute_norm_stats.py --config-name pi05_robotwin_place_object_scale
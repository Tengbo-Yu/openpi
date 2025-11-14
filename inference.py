from openpi.training import config as _config
from openpi.policies import policy_config
from openpi.shared import download
import numpy as np

config = _config.get_config("pi05_lora_chicken_package")
checkpoint_dir = download.maybe_download("/home/tengbo/openpi/checkpoints/pi05_lora_chicken_package/pi05_lora_chicken_package_1028/29999")

# Create a trained policy.
policy = policy_config.create_trained_policy(config, checkpoint_dir)

# Run inference on a dummy example.
example = {
    "observation/cam_mid": np.random.randint(256, size=(540, 960, 3), dtype=np.uint8),
    "observation/cam_right": np.random.randint(256, size=(540, 960, 3), dtype=np.uint8),
    "observation/cam_left": np.random.randint(256, size=(540, 960, 3), dtype=np.uint8),
    "observation/state": np.random.rand(19),
    "prompt": "do something",
}
action_chunk = policy.infer(example)["actions"]
print(action_chunk)
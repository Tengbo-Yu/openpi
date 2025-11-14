#!/usr/bin/env python3
"""
Simple example of running USB policy inference on Franka robots.

This example demonstrates the basic usage of the Franka inference system
with minimal configuration.
"""

import sys
import pathlib

# Add parent directory to path to import franka_real_inference
sys.path.append(str(pathlib.Path(__file__).parent.parent))

from franka_real_inference import USBPolicyInference
import logging


def main():
    """Simple example of USB policy inference."""
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    # Configuration
    checkpoint_dir = "/path/to/your/checkpoint"  # Update this path
    prompt = "insert the USB cable into the port"
    
    # Simple camera configuration (adjust device IDs as needed)
    camera_configs = {
        'base': {'device_id': 0, 'width': 640, 'height': 480, 'fps': 30},
        'mid': {'device_id': 1, 'width': 640, 'height': 480, 'fps': 30},
        'right': {'device_id': 2, 'width': 640, 'height': 480, 'fps': 30}
    }
    
    # Check if checkpoint exists
    if not pathlib.Path(checkpoint_dir).exists():
        print(f"Error: Checkpoint directory not found: {checkpoint_dir}")
        print("Please update the checkpoint_dir variable with the correct path.")
        return
    
    try:
        # Create inference system
        inference_system = USBPolicyInference(
            checkpoint_dir=checkpoint_dir,
            camera_configs=camera_configs,
            config_name="pi0_usb_low_mem_finetune",  # Specify config explicitly
            default_prompt=prompt,
            control_frequency=10.0  # Start with slower frequency for testing
        )
        
        print("Starting inference system...")
        print(f"Checkpoint: {checkpoint_dir}")
        print(f"Prompt: {prompt}")
        print("Press Ctrl+C to stop")
        
        # Run inference for 100 steps as a test
        inference_system.run_inference_loop(
            max_steps=100,
            save_trajectory=True
        )
        
    except KeyboardInterrupt:
        print("\nInference stopped by user.")
    except Exception as e:
        print(f"Error running inference: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

"""
Script to convert USB_plug dataset to LeRobot format with observation structure similar to Libero

Dataset structure:
- dataset_cam/: Contains videos from multiple camera angles (top, right, left, mid)
- robot_dataset/: Contains robot state data in pkl files

Output format (similar to Libero dataset):
- observation.image: Main camera view (specified by --main_cam)
- observation.image_[camera]: Additional camera views (specified by --other_cam)
- observation.state: Dual arm robot state (16 dimensions)
- actions: Dual arm joint angles (14 dimensions)
- task: Task description

Usage:
python data_convert.py --data_dir xxxx --output_name usb_plug_dataset --main_cam top --other_cam right left

Required arguments:
--main_cam: Main camera view (choose from: top, right, left, mid)

Optional arguments:
--other_cam: Additional camera views (choose from: top, right, left, mid)
--push_to_hub: Push to Hugging Face Hub
--fps: Set output dataset frame rate (default 10)
--image_size: Set image size (default 256)
"""

import os
import pickle
import cv2
import numpy as np
import glob
from pathlib import Path
import tyro
from typing import Optional, List
import shutil
from datetime import datetime

from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset


def extract_frames_from_video(video_path: str, target_fps: Optional[int] = None) -> list:
    """Extract frames from video file"""
    cap = cv2.VideoCapture(video_path)
    frames = []
    
    # Get video basic info
    original_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Calculate sampling interval
    if target_fps is None:
        frame_interval = 1
    else:
        frame_interval = max(1, int(original_fps / target_fps))
    
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_idx % frame_interval == 0:
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
        
        frame_idx += 1
    
    cap.release()
    return frames


def load_robot_data(pkl_path: str) -> dict:
    """Load robot state data"""
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    return data


def get_episode_files(data_dir: str, required_cameras: List[str]) -> list:
    """Get all episode file pairs with required cameras"""
    robot_files = glob.glob(os.path.join(data_dir, "robot_dataset", "*.pkl"))
    episodes = []
    
    for robot_file in robot_files:
        timestamp = Path(robot_file).stem  # Get filename without extension
        
        # Find corresponding video files
        video_files = {}
        for camera in ['top', 'mid', 'right', 'left']:
            video_pattern = os.path.join(data_dir, "dataset_cam", camera, f"{camera}_{timestamp}.avi")
            if os.path.exists(video_pattern):
                video_files[camera] = video_pattern
        
        # Check if all required cameras are available
        if all(camera in video_files for camera in required_cameras) and os.path.exists(robot_file):
            episodes.append({
                'timestamp': timestamp,
                'robot_data': robot_file,
                'videos': video_files
            })
    
    return sorted(episodes, key=lambda x: x['timestamp'])


def process_robot_state(robot_state: dict, frame_idx: int) -> tuple:
    """Process robot state data, extract state and action"""
    # Extract left and right arm positions, orientations, joint angles
    ee_pos_l = np.array(robot_state['ee_pos_l'][frame_idx])  # Left arm end effector position
    ee_ori_l = np.array(robot_state['ee_ori_l'][frame_idx])  # Left arm end effector orientation
    q_l = np.array(robot_state['q_l'][frame_idx])           # Left arm joint angles
    gripper_l = np.array(robot_state['gripper_l'][frame_idx]).reshape(-1)  # Left arm gripper
    
    ee_pos_r = np.array(robot_state['ee_pos_r'][frame_idx])  # Right arm end effector position
    ee_ori_r = np.array(robot_state['ee_ori_r'][frame_idx])  # Right arm end effector orientation
    q_r = np.array(robot_state['q_r'][frame_idx])           # Right arm joint angles
    gripper_r = np.array(robot_state['gripper_r'][frame_idx]).reshape(-1)  # Right arm gripper
    
    # Combine into state (current status) - includes complete state of both arms
    state = np.concatenate([
        ee_pos_l,     # 3 dimensions
        ee_ori_l,     # 4 dimensions (quaternion)
        gripper_l,    # 1 dimension
        ee_pos_r,     # 3 dimensions
        ee_ori_r,     # 4 dimensions (quaternion)  
        gripper_r     # 1 dimension
    ])  # Total 16 dimensions

    # For action, we can use joint angle changes or desired end effector positions
    # Here we use current joint angles as action (can be adjusted as needed)
    action = np.concatenate([
        q_l,          # Left arm 7 joints
        q_r           # Right arm 7 joints
    ])  # Total 14 dimensions
    
    return state.astype(np.float32), action.astype(np.float32)


def resize_image(image: np.ndarray, target_size: int) -> np.ndarray:
    """Resize image"""
    return cv2.resize(image, (target_size, target_size))


def main(
    data_dir: str,
    main_cam: str,
    other_cam: List[str] = None,
    output_name: str = None,
    fps: int = 10,
    image_size: int = 256,
    push_to_hub: bool = False,
    output_path: str = None,
):
    """Main conversion function"""
    
    # Validate camera options
    valid_cameras = ['top', 'right', 'left', 'mid']
    if main_cam not in valid_cameras:
        raise ValueError(f"main_cam must be one of {valid_cameras}, got: {main_cam}")
    
    # Set default other_cam if not provided
    if other_cam is None:
        other_cam = []
    
    # Validate other cameras
    for cam in other_cam:
        if cam not in valid_cameras:
            raise ValueError(f"other_cam must contain only {valid_cameras}, got: {cam}")
    
    # Remove duplicates and ensure main_cam is not in other_cam
    other_cam = [cam for cam in other_cam if cam != main_cam]
    all_cameras = [main_cam] + other_cam
    
    print(f"Starting USB_plug dataset conversion...")
    print(f"Data directory: {data_dir}")
    print(f"Output dataset name: {output_name}")
    print(f"Main camera: {main_cam}")
    print(f"Other cameras: {other_cam}")
    print(f"Target FPS: {fps}")
    print(f"Image size: {image_size}x{image_size}")
    
    # Clean up existing dataset
    # output_path = HF_LEROBOT_HOME / output_name
    output_path = Path(output_path+"/"+output_name)
    if output_path.exists():
        print(f"Cleaning existing dataset: {output_path}")
        shutil.rmtree(output_path)
    
    # Get all episode files with required cameras
    episodes = get_episode_files(data_dir, all_cameras)
    print(f"Found {len(episodes)} episodes with required cameras")
    
    if not episodes:
        print("Error: No matching episode files found!")
        return
    
    # Create dynamic features based on selected cameras
    features = {
        # Main camera is always observation.image
        "observation.image": {
            "dtype": "image",
            "shape": (image_size, image_size, 3),
            "names": ["height", "width", "channel"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (16,),  # Dual arm state: 2*(pos3 + ori4 + gripper1)
            "names": ["state"],
        },
        # Actions remain at top level like Libero
        "actions": {
            "dtype": "float32", 
            "shape": (14,),  # Dual arm joint angles: 2*7
            "names": ["actions"],
        },
    }
    
    # Add other cameras as additional observation fields
    for cam in other_cam:
        features[f"observation.image_{cam}"] = {
            "dtype": "image",
            "shape": (image_size, image_size, 3),
            "names": ["height", "width", "channel"],
        }
    
    # Create LeRobot dataset
    # Pack into observation structure like Libero dataset
    dataset = LeRobotDataset.create(
        repo_id=output_name,
        robot_type="franka",  # Dual arm robot
        fps=fps,
        features=features,
        image_writer_threads=4,
        image_writer_processes=2,
    )
    
    # Process each episode
    for ep_idx, episode in enumerate(episodes):
        print(f"Processing episode {ep_idx + 1}/{len(episodes)}: {episode['timestamp']}")
        
        # Load robot data
        robot_data = load_robot_data(episode['robot_data'])
        robot_state = robot_data['robot_state']
        
        # Get task description
        task_description = f"{robot_data.get('application', ['USB assembly'])[0]} - {robot_data.get('task', ['3C component assembly'])[0]}"
        
        # Extract video frames from all cameras
        video_frames = {}
        min_frames = float('inf')
        
        for camera, video_path in episode['videos'].items():
            frames = extract_frames_from_video(video_path, target_fps=fps)
            video_frames[camera] = frames
            min_frames = min(min_frames, len(frames))
            print(f"  {camera} camera: {len(frames)} frames")
        
        # Ensure all data lengths are consistent
        robot_state_length = len(robot_state['ee_pos_l'])
        actual_frames = min(min_frames, robot_state_length)
        
        print(f"  Actual frames to use: {actual_frames}")
        
        # Skip episode if missing any required camera (should not happen due to filtering)
        if not all(cam in video_frames for cam in all_cameras):
            print(f"  Skipping episode {episode['timestamp']} - missing required camera")
            continue
        
        # Add data for each frame
        for frame_idx in range(actual_frames):
            # Process robot state
            state, action = process_robot_state(robot_state, frame_idx)
            
            # Prepare frame data using flat keys as expected by LeRobot
            frame_data = {
                "actions": action,
                "task": task_description,
                # Add state with flat key
                "observation.state": state,
            }
            
            # Add images with flat keys (resized)
            # Main camera is always observation.image
            frame_data["observation.image"] = resize_image(
                video_frames[main_cam][frame_idx], image_size
            )
            
            # Add other selected cameras
            for cam in other_cam:
                if cam in video_frames:
                    frame_data[f"observation.image_{cam}"] = resize_image(
                        video_frames[cam][frame_idx], image_size
                    )
            
            # Add frame to dataset
            dataset.add_frame(frame_data)
        
        # Save episode
        dataset.save_episode()
        print(f"  Episode {ep_idx + 1} completed")
    
    print(f"\nDataset conversion completed!")
    print(f"Total episodes: {len(episodes)}")
    print(f"Saved to: {output_path}")
    
    # Optional: Push to Hugging Face Hub
    if push_to_hub:
        print("Pushing to Hugging Face Hub...")
        dataset.push_to_hub(
            tags=["usb_plug", "dual_arm", "manipulation"],
            private=False,
            push_videos=True,
            license="apache-2.0",
        )
        print("Push completed!")


if __name__ == "__main__":
    tyro.cli(main)
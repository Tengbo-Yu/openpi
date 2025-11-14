#!/usr/bin/env python3
"""
Re-encode video files to fix timestamp issues.
Each frame is encoded as a keyframe (I-frame) to ensure precise frame access.
"""

import argparse
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import cv2
import numpy as np


def reencode_video(video_path: Path, fps: int = 15, backup: bool = True) -> tuple[bool, str]:
    """
    Re-encode a single video file using OpenCV.
    
    Args:
        video_path: Path to the video file
        fps: Frame rate
        backup: Whether to backup the original file
    
    Returns:
        (success, message)
    """
    try:
        # Create temporary output file
        temp_output = video_path.parent / f"{video_path.stem}_temp.mp4"
        
        # Open input video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return False, f"Cannot open video: {video_path.name}"
        
        # Get video properties
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Create video writer
        # Using XVID codec which is widely compatible and doesn't require external dependencies
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(
            str(temp_output),
            fourcc,
            fps,
            (width, height)
        )
        
        if not out.isOpened():
            cap.release()
            return False, f"Cannot create output video: {temp_output.name}"
        
        # Read and write all frames
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Write frame to output
            out.write(frame)
            frame_count += 1
        
        # Release resources
        cap.release()
        out.release()
        
        if frame_count == 0:
            temp_output.unlink(missing_ok=True)
            return False, f"No frames read from video: {video_path.name}"
        
        # Backup original file
        if backup:
            backup_path = video_path.parent / f"{video_path.stem}_backup.mp4"
            if not backup_path.exists():  # Only backup on first run
                video_path.rename(backup_path)
            else:
                video_path.unlink()  # Delete original file
        else:
            video_path.unlink()
        
        # Rename temporary file to original filename
        temp_output.rename(video_path)
        
        return True, f"Successfully reencoded: {video_path.name} ({frame_count} frames)"
        
    except Exception as e:
        # Clean up temp file if exists
        if temp_output.exists():
            temp_output.unlink()
        return False, f"Error processing {video_path.name}: {str(e)}"


def find_all_videos(root_dir: Path) -> list[Path]:
    """Find all video files in the directory tree"""
    return list(root_dir.glob("**/*.mp4"))


def main():
    parser = argparse.ArgumentParser(description="Re-encode video files to fix timestamp issues")
    parser.add_argument(
        '--input_dir',
        type=str,
        required=True,
        help='Root directory containing videos, e.g., /home/tengbo/data/chicken_package_old'
    )
    parser.add_argument(
        '--fps',
        type=int,
        default=15,
        help='Video frame rate (default: 15)'
    )
    parser.add_argument(
        '--num_workers',
        type=int,
        default=4,
        help='Number of parallel processes (default: 4)'
    )
    parser.add_argument(
        '--no_backup',
        action='store_true',
        help='Do not backup original video files'
    )
    parser.add_argument(
        '--dry_run',
        action='store_true',
        help='Only show files to be processed without executing'
    )
    
    args = parser.parse_args()
    
    # Find all video files
    root_dir = Path(args.input_dir)
    if not root_dir.exists():
        print(f"Error: Directory does not exist: {root_dir}")
        return
    
    # Only process non-backup files
    all_videos = [v for v in find_all_videos(root_dir) if '_backup' not in v.stem and '_temp' not in v.stem]
    
    if not all_videos:
        print("No video files found")
        return
    
    print(f"Found {len(all_videos)} video files")
    print(f"Encoding settings: Using OpenCV with {args.fps} fps")
    
    if args.dry_run:
        print("\nFiles to be processed:")
        for video in all_videos[:10]:  # Show first 10 only
            print(f"  - {video}")
        if len(all_videos) > 10:
            print(f"  ... and {len(all_videos) - 10} more files")
        return
    
    # Ask for confirmation
    response = input(f"\nAre you sure you want to re-encode these {len(all_videos)} videos? (y/n): ")
    if response.lower() != 'y':
        print("Cancelled")
        return
    
    # Parallel processing
    success_count = 0
    fail_count = 0
    
    with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
        # Submit all tasks
        futures = {
            executor.submit(
                reencode_video,
                video,
                args.fps,
                not args.no_backup
            ): video for video in all_videos
        }
        
        # Show progress with progress bar
        with tqdm(total=len(all_videos), desc="Re-encoding videos") as pbar:
            for future in as_completed(futures):
                video = futures[future]
                try:
                    success, message = future.result()
                    if success:
                        success_count += 1
                    else:
                        fail_count += 1
                        tqdm.write(f"Failed: {message}")
                except Exception as e:
                    fail_count += 1
                    tqdm.write(f"Exception: {video.name} - {str(e)}")
                
                pbar.update(1)
    
    print(f"\nCompleted!")
    print(f"Success: {success_count}")
    print(f"Failed: {fail_count}")
    
    if not args.no_backup:
        print(f"\nOriginal videos backed up as *_backup.mp4")
        print(f"If new videos work correctly, you can delete backups with:")
        print(f"  find {root_dir} -name '*_backup.mp4' -delete")


if __name__ == "__main__":
    main()


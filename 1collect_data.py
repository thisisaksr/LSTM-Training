import cv2
import os
import json
import logging
from datetime import datetime
import uuid
import time
import numpy as np
from preprocess_data import initialize_mediapipe, extract_keypoints

# Setup logging
def setup_logging(log_dir, log_level):
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        filename=f"{log_dir}/collect_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
        level=getattr(logging, log_level),
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

# Generate unique filename to prevent overwriting
def get_unique_filename(directory, base_name, extension=".jpg"):
    index = 0
    while os.path.exists(os.path.join(directory, f"{base_name}_{index:03d}{extension}")):
        index += 1
    return os.path.join(directory, f"{base_name}_{index:03d}{extension}")

# Get unique sample folder inside gesture directory using UUID
def get_unique_sample_folder(gesture_dir, machine_id):
    unique_id = str(uuid.uuid4())[:8]
    folder_name = f"sample_{machine_id}_{unique_id}"
    sample_dir = os.path.join(gesture_dir, folder_name)
    return sample_dir

# Initialize camera with fallback
def initialize_camera(camera_url, camera_index, resolution):
    cap = cv2.VideoCapture(camera_url)
    if not cap.isOpened():
        logging.warning(f"Failed to open webcam at URL={camera_url}, trying camera_index={camera_index}")
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            logging.error(f"Failed to open webcam: URL={camera_url}, Index={camera_index}")
            print(f"Error: Could not open webcam (URL={camera_url}, Index={camera_index})")
            return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])
    return cap

# Load config
try:
    with open('config.json', 'r') as f:
        config = json.load(f)
except Exception as e:
    print(f"Error loading config.json: {str(e)}")
    exit(1)

data_config = config['data_collection']
log_config = config['logging']
gestures = list(data_config['gestures'].keys())
num_samples = data_config['num_samples_per_gesture']
frames_per_sample = data_config['frames_per_sample']
num_images = data_config['num_images_per_gesture']
dataset_base_dir = data_config['dataset_dir']
camera_index = data_config.get('camera_index', 0)
camera_url = data_config.get('url', '')
machine_id = data_config.get('machine_id', 'default_machine')
fps = data_config.get('fps', 30)
resolution = data_config.get('resolution', [640, 480])

# Validate frames_per_sample matches num_images_per_gesture
if frames_per_sample != num_images:
    logging.warning(f"Config mismatch: frames_per_sample ({frames_per_sample}) does not match num_images_per_gesture ({num_images}). Using frames_per_sample.")
    num_images = frames_per_sample

# Initialize logging
setup_logging(log_config['log_dir'], log_config['log_level'])
logging.info(f"Starting data collection in directory: {dataset_base_dir} on machine: {machine_id}")

# Create base gesture directories
for gesture in gestures:
    os.makedirs(os.path.join(dataset_base_dir, gesture), exist_ok=True)

# Initialize Mediapipe for validation
hands = initialize_mediapipe(config['preprocessing']['min_detection_confidence'])

try:
    # Create OpenCV window with resizable property
    cv2.namedWindow('Data Collection', cv2.WINDOW_NORMAL)
    # Set initial window size (960x720 for better visibility)
    window_width, window_height = 960, 720
    cv2.resizeWindow('Data Collection', window_width, window_height)

    for gesture_idx, gesture in enumerate(gestures):
        gesture_dir = os.path.join(dataset_base_dir, gesture)
        print(f"\nCollecting samples for gesture: {gesture} ({gesture_idx + 1}/{len(gestures)})")

        for sample_idx in range(num_samples):
            sample_dir = get_unique_sample_folder(gesture_dir, machine_id)
            os.makedirs(sample_dir, exist_ok=True)
            logging.info(f"Created sample directory: {sample_dir}")

            print(f"\nPreparing to collect sample {sample_idx + 1}/{num_samples} for gesture: {gesture}")
            print("Press 's' to start capturing, 'q' to move to next gesture")

            # Initialize camera before waiting for 's'
            cap = initialize_camera(camera_url, camera_index, resolution)
            if cap is None:
                cv2.destroyAllWindows()
                exit(1)

            # Show live camera feed while waiting for 's' or 'q'
            while True:
                ret, frame = cap.read()
                if not ret:
                    logging.warning("Failed to capture frame")
                    continue
                # Resize frame for display
                display_frame = cv2.resize(frame, (window_width, window_height), interpolation=cv2.INTER_LINEAR)
                cv2.putText(display_frame, f"Gesture: {gesture}, Sample: {sample_idx + 1}",
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(display_frame, "Press 's' to start, 'q' to skip", 
                           (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.imshow('Data Collection', display_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('s'):
                    break
                elif key == ord('q'):
                    logging.info(f"User chose to move to next gesture from {gesture}")
                    print(f"Skipping to next gesture.")
                    cap.release()
                    cv2.destroyAllWindows()
                    break

            if key == ord('q'):
                break  # Move to next gesture

            count = 0
            frame_time = 1.0 / fps
            while count < num_images:
                start_time = time.time()
                ret, frame = cap.read()
                if not ret:
                    logging.warning("Failed to capture frame")
                    continue
                # Save original frame at configured resolution
                save_path = get_unique_filename(sample_dir, f"{gesture}_frame")
                cv2.imwrite(save_path, frame)
                logging.info(f"Saved image: {save_path}")
                # Resize frame for display
                display_frame = cv2.resize(frame, (window_width, window_height), interpolation=cv2.INTER_LINEAR)
                cv2.putText(display_frame, f"Gesture: {gesture}, Sample: {sample_idx + 1}, Frame: {count + 1}/{num_images}",
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.imshow('Data Collection', display_frame)
                count += 1
                elapsed = time.time() - start_time
                time.sleep(max(0, frame_time - elapsed))
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print(f"\nStopped collecting sample for {gesture}. Move to next sample or gesture? (y/n)")
                    response = input().strip().lower()
                    if response == 'y':
                        logging.info(f"User chose to move to next sample or gesture from {gesture}, sample {sample_idx + 1}")
                        break
                    else:
                        logging.info("Data collection terminated by user")
                        cap.release()
                        cv2.destroyAllWindows()
                        exit()

            # Validate sample
            valid_frames = sum(1 for frame_file in os.listdir(sample_dir) if extract_keypoints(os.path.join(sample_dir, frame_file), hands) is not None)
            if valid_frames < num_images * 0.8:
                logging.warning(f"Sample {sample_dir} has only {valid_frames}/{num_images} valid frames. Discarding.")
                print(f"Warning: Sample has low valid frame count ({valid_frames}/{num_images}). Discarding.")
                os.system(f"rm -rf {sample_dir}")
                cap.release()
                cv2.destroyAllWindows()
                continue

            print(f"Collected {count} frames for sample {sample_idx + 1} of {gesture}")

            # Release camera after each sample
            cap.release()
            cv2.destroyAllWindows()

        # After finishing samples for a gesture, check if it was the last gesture
        if gesture_idx == len(gestures) - 1:
            logging.info("Completed data collection for all gestures. Exiting.")
            print("\nCompleted data collection for all gestures. Exiting.")
            break

except Exception as e:
    logging.error(f"Error during data collection: {str(e)}")
    print(f"Error: {str(e)}")
    raise
finally:
    # Ensure camera and windows are closed
    if 'cap' in locals() and cap is not None:
        cap.release()
    cv2.destroyAllWindows()
    hands.close()
    logging.info("Data collection completed")
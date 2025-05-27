import cv2
import os
import json
import logging
from datetime import datetime
import uuid  # Added for generating UUIDs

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
    # Create a unique folder name using machine_id and UUID
    unique_id = str(uuid.uuid4())[:8]  # Use first 8 characters of UUID for brevity
    folder_name = f"sample_{machine_id}_{unique_id}"
    sample_dir = os.path.join(gesture_dir, folder_name)
    return sample_dir

# Load config
try:
    with open('config.json', 'r') as f:
        config = json.load(f)
except Exception as e:
    print(f"Error loading config.json: {str(e)}")
    exit(1)

data_config = config['data_collection']
log_config = config['logging']
gestures = data_config['gestures']
num_samples = data_config['num_samples_per_gesture']
frames_per_sample = data_config['frames_per_sample']
num_images = data_config['num_images_per_gesture']  # Should match frames_per_sample
dataset_base_dir = data_config['dataset_dir']
camera_index = data_config.get('camera_index', 0)
camera_url = data_config.get('url', '')
machine_id = data_config.get('machine_id', 'default_machine')  # New: Machine-specific ID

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

# Initialize webcam
cap = cv2.VideoCapture(camera_index)
if not cap.isOpened():
    logging.error(f"Failed to open webcam: URL={camera_url}, Index={camera_index}")
    print(f"Error: Could not open webcam (URL={camera_url}, Index={camera_index})")
    exit(1)

try:
    for gesture in gestures:
        gesture_dir = os.path.join(dataset_base_dir, gesture)
        print(f"\nCollecting samples for gesture: {gesture}")
        
        for sample_idx in range(num_samples):
            # Create unique sample folder inside gesture directory
            sample_dir = get_unique_sample_folder(gesture_dir, machine_id)
            os.makedirs(sample_dir, exist_ok=True)
            logging.info(f"Created sample directory: {sample_dir}")

            print(f"\nPreparing to collect sample {sample_idx + 1}/{num_samples} for gesture: {gesture}")
            print("Press 's' to start capturing, 'q' to move to next gesture or exit")
            while True:
                ret, frame = cap.read()
                if not ret:
                    logging.warning("Failed to capture frame")
                    print("Warning: Failed to capture frame, trying again...")
                    continue
                cv2.putText(frame, f"Gesture: {gesture}, Sample: {sample_idx + 1} (Press 's' to start)", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.imshow('Data Collection', frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('s'):
                    break
                elif key == ord('q'):
                    logging.info(f"User chose to move to next gesture from {gesture}")
                    break

            if key == ord('q'):
                break  # Move to next gesture

            count = 0
            while count < num_images:
                ret, frame = cap.read()
                if not ret:
                    logging.warning("Failed to capture frame")
                    print("Warning: Failed to capture frame, trying again...")
                    continue
                cv2.putText(frame, f"Gesture: {gesture}, Sample: {sample_idx + 1}, Frame: {count + 1}/{num_images}", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.imshow('Data Collection', frame)
                save_path = get_unique_filename(sample_dir, f"{gesture}_frame")
                cv2.imwrite(save_path, frame)
                logging.info(f"Saved image: {save_path}")
                count += 1
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print(f"\nStop collecting sample for {gesture}. Move to next sample or gesture? (y/n)")
                    response = input().strip().lower()
                    if response == 'y':
                        logging.info(f"User chose to move to next sample or gesture from {gesture}, sample {sample_idx + 1}")
                        break
                    else:
                        logging.info("Data collection terminated by user")
                        print("Exiting data collection.")
                        cap.release()
                        cv2.destroyAllWindows()
                        exit()

            print(f"Collected {count} frames for sample {sample_idx + 1} of {gesture}")

except Exception as e:
    logging.error(f"Error during data collection: {str(e)}")
    print(f"Error: {str(e)}")
    raise
finally:
    cap.release()
    cv2.destroyAllWindows()
    logging.info("Data collection completed")
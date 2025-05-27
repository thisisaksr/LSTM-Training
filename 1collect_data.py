import cv2
import os
import json
import logging
from tqdm import tqdm
import time

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def load_config(config_path="config.json"):
    """Load configuration from JSON file."""
    try:
        with open(config_path, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        logging.error(f"Config file {config_path} not found.")
        raise
    except json.JSONDecodeError:
        logging.error(f"Invalid JSON format in {config_path}.")
        raise

def initialize_webcam(url):
    """Initialize webcam with error handling."""
    cap = cv2.VideoCapture(url)
    if not cap.isOpened():
        logging.error(f"Failed to open video stream at {url}")
        raise ValueError(f"Failed to open video stream at {url}")
    # Set frame rate to ensure consistent capture
    cap.set(cv2.CAP_PROP_FPS, 30)
    return cap

def display_message(frame, message, position=(10, 30), color=(0, 255, 0)):
    """Display a message on the frame."""
    cv2.putText(frame, message, position, cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

def collect_samples(cap, gesture, gesture_dir, num_samples, frames_per_sample):
    """Collect samples for a specific gesture, ensuring 10 frames per sample."""
    sample_count = 0
    print(f"Collecting {num_samples} samples of {frames_per_sample} frames each for {gesture}. Press 's' to start each sample, 'q' to quit.")
    
    while sample_count < num_samples:
        ret, frame = cap.read()
        if not ret:
            logging.warning("Error capturing frame. Retrying...")
            time.sleep(0.1)  # Brief pause to avoid overwhelming the camera
            continue
        
        # Display instructions
        display_message(frame, f"Gesture: {gesture} | Sample {sample_count+1}/{num_samples} | Press 's' to start, 'q' to quit")
        cv2.imshow("Capture", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("s"):
            sample_dir = os.path.join(gesture_dir, f"sample_{sample_count:04d}")
            os.makedirs(sample_dir, exist_ok=True)
            
            # Countdown for user preparation
            for i in range(3, 0, -1):
                ret, frame = cap.read()
                if ret:
                    display_message(frame, f"Starting in {i}...", color=(0, 0, 255))
                    cv2.imshow("Capture", frame)
                    cv2.waitKey(1000)
            
            # Capture exactly 10 frames at consistent intervals
            frames_captured = 0
            start_time = time.time()
            frame_interval = 1.0 / 30  # Target 30 FPS
            progress_bar = tqdm(total=frames_per_sample, desc=f"Sample {sample_count+1}", unit="frame")
            
            while frames_captured < frames_per_sample:
                elapsed = time.time() - start_time
                if elapsed >= frame_interval * frames_captured:
                    ret, frame = cap.read()
                    if ret:
                        frame_path = os.path.join(sample_dir, f"frame_{frames_captured:03d}.jpg")
                        cv2.imwrite(frame_path, frame)
                        logging.debug(f"Saved frame to {frame_path}")
                        frames_captured += 1
                        progress_bar.update(1)
                    else:
                        logging.warning(f"Failed to capture frame {frames_captured} for sample {sample_count}")
                # Avoid busy-waiting
                time.sleep(0.01)
            
            progress_bar.close()
            sample_count += 1
        elif key == ord("q"):
            logging.info("User requested to quit data collection.")
            break

def main():
    """Main function to collect dataset."""
    try:
        config = load_config()
        data_config = config["data_collection"]
        dataset_dir = data_config["dataset_dir"]
        gestures = data_config["gestures"]
        num_samples = data_config["num_samples_per_gesture"]  # Fixed to 1000 samples per gesture
        frames_per_sample = data_config["frames_per_sample"]  # Fixed to 10 frames per sample
        url = data_config["url"]

        # Create dataset directory
        os.makedirs(dataset_dir, exist_ok=True)
        logging.info(f"Dataset directory: {dataset_dir}")

        # Initialize webcam
        cap = initialize_webcam(url)
        logging.info("Webcam initialized successfully.")

        for gesture in gestures:
            gesture_dir = os.path.join(dataset_dir, gesture)
            os.makedirs(gesture_dir, exist_ok=True)
            logging.info(f"Collecting data for gesture: {gesture}")
            collect_samples(cap, gesture, gesture_dir, num_samples, frames_per_sample)

        logging.info("Data collection completed successfully.")
    except Exception as e:
        logging.error(f"Data collection failed: {str(e)}")
        raise
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
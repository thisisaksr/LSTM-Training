import cv2
import mediapipe as mp
import numpy as np
import os
import json
import logging
from tqdm import tqdm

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

def initialize_mediapipe(min_confidence):
    """Initialize Mediapipe Hands with specified confidence."""
    mp_hands = mp.solutions.hands
    return mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=min_confidence
    )

def extract_keypoints(image_path, hands):
    """Extract and normalize hand keypoints from an image."""
    try:
        image = cv2.imread(image_path)
        if image is None:
            logging.warning(f"Failed to load image: {image_path}")
            return None
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = hands.process(image_rgb)
        if results.multi_hand_landmarks:
            landmarks = results.multi_hand_landmarks[0].landmark
            keypoints = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
            wrist = keypoints[0]
            keypoints = keypoints - wrist
            return keypoints.flatten()  # Shape: (63,)
        logging.debug(f"No hand detected in {image_path}")
        return None
    except Exception as e:
        logging.error(f"Error processing {image_path}: {str(e)}")
        return None

def preprocess_dataset(config, hands):
    """Process dataset to extract keypoints and save them."""
    data_config = config["data_collection"]
    preprocess_config = config["preprocessing"]
    dataset_dir = data_config["dataset_dir"]
    output_dir = preprocess_config["processed_dataset_dir"]
    gestures = data_config["gestures"]
    min_confidence = preprocess_config["min_detection_confidence"]

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    logging.info(f"Output directory: {output_dir}")

    for gesture in gestures:
        gesture_dir = os.path.join(dataset_dir, gesture)
        output_gesture_dir = os.path.join(output_dir, gesture)
        os.makedirs(output_gesture_dir, exist_ok=True)
        if not os.path.exists(gesture_dir):
            logging.warning(f"Gesture directory {gesture_dir} does not exist. Skipping.")
            continue

        sample_dirs = sorted([d for d in os.listdir(gesture_dir) if os.path.isdir(os.path.join(gesture_dir, d))])
        for sample_dir in tqdm(sample_dirs, desc=f"Processing {gesture}", unit="sample"):
            sample_path = os.path.join(gesture_dir, sample_dir)
            output_sample_dir = os.path.join(output_gesture_dir, sample_dir)
            os.makedirs(output_sample_dir, exist_ok=True)
            frames = sorted([f for f in os.listdir(sample_path) if f.endswith(".jpg")])
            for frame in tqdm(frames, desc=f"Frames in {sample_dir}", leave=False, unit="frame"):
                keypoints = extract_keypoints(os.path.join(sample_path, frame), hands)
                if keypoints is not None:
                    output_path = os.path.join(output_sample_dir, frame.replace(".jpg", ".npy"))
                    np.save(output_path, keypoints)
                    logging.debug(f"Saved keypoints to {output_path}")
                else:
                    logging.warning(f"No hand detected in {os.path.join(sample_path, frame)}")

def main():
    """Main function to preprocess dataset."""
    try:
        config = load_config()
        hands = initialize_mediapipe(config["preprocessing"]["min_detection_confidence"])
        logging.info("Starting dataset preprocessing...")
        preprocess_dataset(config, hands)
        logging.info("Preprocessing completed successfully.")
    except Exception as e:
        logging.error(f"Preprocessing failed: {str(e)}")
        raise
    finally:
        hands.close()

if __name__ == "__main__":
    main()
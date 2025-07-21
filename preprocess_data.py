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
        static_image_mode=False,  # Use video mode for temporal consistency
        max_num_hands=1,
        min_detection_confidence=min_confidence,
        min_tracking_confidence=0.5
    )

def extract_keypoints_from_frame(frame, hands):
    """Extract and normalize hand keypoints from a single frame."""
    try:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)
        if results.multi_hand_landmarks:
            landmarks = results.multi_hand_landmarks[0].landmark
            keypoints = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
            wrist = keypoints[0]
            keypoints = keypoints - wrist  # Normalize relative to wrist
            return keypoints.flatten()  # Shape: (63,)
        return None
    except Exception as e:
        logging.error(f"Error processing frame: {str(e)}")
        return None

def preprocess_dataset(config, hands):
    """Process video dataset to extract keypoint sequences and save them."""
    data_config = config["data_collection"]
    preprocess_config = config["preprocessing"]
    dataset_dir = data_config["dataset_dir"]
    output_dir = preprocess_config["processed_dataset_dir"]
    gestures = data_config["gestures"]
    min_confidence = preprocess_config["min_detection_confidence"]
    default_sequence_length = preprocess_config["sequence_length"]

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

        # Get sequence length for this gesture
        sequence_length = gestures[gesture].get("sequence_length", default_sequence_length)
        logging.info(f"Processing gesture {gesture} with sequence length {sequence_length}")

        videos = sorted([f for f in os.listdir(gesture_dir) if f.endswith(".mp4")])
        for video in tqdm(videos, desc=f"Videos in {gesture}", unit="video"):
            video_path = os.path.join(gesture_dir, video)
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                logging.warning(f"Failed to open video: {video_path}")
                continue

            # Collect all keypoints from the video
            keypoints_list = []
            valid_frames = 0
            total_frames = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                keypoints = extract_keypoints_from_frame(frame, hands)
                if keypoints is not None:
                    keypoints_list.append(keypoints)
                    valid_frames += 1
                total_frames += 1

            cap.release()

            # Validate video quality
            if total_frames == 0 or (valid_frames / total_frames) < 0.5:
                logging.warning(f"Low hand detection rate ({valid_frames}/{total_frames}) in {video_path}. Skipping.")
                continue

            # Segment keypoints into sequences
            num_frames = len(keypoints_list)
            for start_idx in range(0, num_frames, sequence_length):
                sequence = keypoints_list[start_idx:start_idx + sequence_length]
                if len(sequence) == sequence_length:
                    sequence_array = np.array(sequence)  # Shape: (sequence_length, 63)
                    output_path = os.path.join(output_gesture_dir, f"{video.replace('.mp4', '')}_seq_{start_idx//sequence_length:03d}.npy")
                    np.save(output_path, sequence_array)
                    logging.debug(f"Saved keypoint sequence to {output_path}")
                else:
                    logging.debug(f"Skipping incomplete sequence at start_idx {start_idx} in {video_path}")

            logging.info(f"Processed video {video_path}: {valid_frames}/{total_frames} valid frames, saved {num_frames//sequence_length} sequences")

def main():
    """Main function to preprocess video dataset."""
    try:
        config = load_config()
        hands = initialize_mediapipe(config["preprocessing"]["min_detection_confidence"])
        logging.info("Starting video dataset preprocessing...")
        preprocess_dataset(config, hands)
        logging.info("Preprocessing completed successfully.")
    except Exception as e:
        logging.error(f"Preprocessing failed: {str(e)}")
        raise
    finally:
        hands.close()

if __name__ == "__main__":
    main()
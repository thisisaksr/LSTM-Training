import cv2
import mediapipe as mp
import numpy as np
import os
import json
import logging
import datetime
from tqdm import tqdm
from multiprocessing import Pool
import warnings
import tensorflow as tf

# Suppress TensorFlow and MediaPipe warnings
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TensorFlow logs
warnings.filterwarnings('ignore', category=UserWarning, module='mediapipe')

# Setup logging
logging.basicConfig(
    filename=f"logs/preprocess_data_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

def load_config(config_path="config.json"):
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
    mp_hands = mp.solutions.hands
    return mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=min_confidence
    )

def extract_keypoints(image_path, hands=None, resize_dim=(320, 240)):
    local_hands = hands
    if local_hands is None:
        local_hands = initialize_mediapipe(0.5)
    try:
        image = cv2.imread(image_path)
        if image is None:
            logging.warning(f"Failed to load image: {image_path}")
            return None
        # Resize image for faster processing
        image = cv2.resize(image, resize_dim, interpolation=cv2.INTER_AREA)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = local_hands.process(image_rgb)
        if results.multi_hand_landmarks:
            landmarks = results.multi_hand_landmarks[0].landmark
            keypoints = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
            wrist = keypoints[0]
            keypoints = keypoints - wrist
            hand_size = np.linalg.norm(keypoints[8])  # Index finger tip
            if hand_size > 0:
                keypoints = keypoints / hand_size
            return keypoints.flatten()
        logging.debug(f"No hand detected in {image_path}")
        return None
    except Exception as e:
        logging.error(f"Error processing {image_path}: {str(e)}")
        return None
    finally:
        if hands is None:
            local_hands.close()

def process_frame_batch(args):
    frame_pairs, resize_dim = args
    hands = initialize_mediapipe(0.5)
    results = []
    try:
        for image_path, output_path in frame_pairs:
            keypoints = extract_keypoints(image_path, hands, resize_dim)
            if keypoints is not None:
                try:
                    np.save(output_path, keypoints)
                    logging.debug(f"Saved keypoints to {output_path}")
                    results.append(True)
                except Exception as e:
                    logging.error(f"Error saving keypoints to {output_path}: {str(e)}")
                    results.append(False)
            else:
                results.append(False)
    finally:
        hands.close()
    return results

def preprocess_dataset(config, hands):
    data_config = config["data_collection"]
    preprocess_config = config["preprocessing"]
    dataset_dir = data_config["dataset_dir"]
    output_dir = preprocess_config["processed_dataset_dir"]
    gestures = data_config["gestures"]
    min_confidence = preprocess_config["min_detection_confidence"]
    resize_dim = (320, 240)  # Downscale for faster processing
    batch_size = 10  # Frames per batch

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
            frames = sorted([f for f in os.listdir(sample_path) if f.endswith(".jpg")])
            if not frames:
                logging.warning(f"No frames found in {sample_path}. Skipping.")
                continue
            valid_frames = sum(1 for frame in frames if extract_keypoints(os.path.join(sample_path, frame), hands) is not None)
            if valid_frames < len(frames) * 0.8:
                logging.warning(f"Sample {sample_path} has only {valid_frames}/{len(frames)} valid frames. Skipping.")
                continue
            output_sample_dir = os.path.join(output_gesture_dir, sample_dir)
            os.makedirs(output_sample_dir, exist_ok=True)

            # Prepare tasks as batches
            tasks = []
            frame_pairs = [(os.path.join(sample_path, frame), os.path.join(output_sample_dir, frame.replace(".jpg", ".npy"))) 
                           for frame in frames]
            for i in range(0, len(frame_pairs), batch_size):
                tasks.append((frame_pairs[i:i + batch_size], resize_dim))
            
            # Use limited processes to avoid CPU overload
            with Pool(processes=4) as pool:
                batch_results = pool.map(process_frame_batch, tasks)
            valid_counts = [count for batch in batch_results for count in batch]
            logging.info(f"Processed {sum(valid_counts)}/{len(frames)} frames in {sample_dir}")

def main():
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
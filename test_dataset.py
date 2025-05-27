import os
dataset_dir = "dynamic_dataset"
gestures = ["swipe_left", "swipe_right", "wave", "pinch"]
for gesture in gestures:
    gesture_dir = os.path.join(dataset_dir, gesture)
    samples = [d for d in os.listdir(gesture_dir) if os.path.isdir(os.path.join(gesture_dir, d))]
    print(f"{gesture}: {len(samples)} samples")
    for sample in samples:
        frames = [f for f in os.listdir(os.path.join(gesture_dir, sample)) if f.endswith(".jpg")]
        if len(frames) != 15:
            print(f"Warning: {gesture}/{sample} has {len(frames)} frames, expected 10")
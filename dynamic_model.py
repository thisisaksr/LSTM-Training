import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Conv1D,MaxPooling1D, Bidirectional, Attention
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
import os
import json
import logging
from datetime import datetime
from tqdm import tqdm  # Use standard tqdm

# Setup logging
def setup_logging(log_dir, log_level):
    """Configure logging with timestamped log file."""
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"train_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    logging.basicConfig(
        filename=log_file,
        level=getattr(logging, log_level.upper(), logging.INFO),  # Ensure valid log level
        format="%(asctime)s - %(levelname)s - %(message)s"
    )
    logging.info(f"Logging initialized at {log_file}")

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

def create_sequences(keypoint_dir, sequence_length, gestures):
    """Create sequences of keypoints for training."""
    sequences = []
    labels = []
    for gesture_idx, gesture in enumerate(gestures):
        gesture_dir = os.path.join(keypoint_dir, gesture)
        if not os.path.exists(gesture_dir):
            logging.warning(f"Gesture directory {gesture_dir} does not exist. Skipping.")
            continue
        sample_dirs = sorted([d for d in os.listdir(gesture_dir) if os.path.isdir(os.path.join(gesture_dir, d))])
        if not sample_dirs:
            logging.warning(f"No sample directories found in {gesture_dir}. Skipping.")
            continue
        for sample_dir in tqdm(sample_dirs, desc=f"Loading {gesture}", unit="sample"):
            sample_path = os.path.join(gesture_dir, sample_dir)
            keypoint_files = sorted([f for f in os.listdir(sample_path) if f.endswith(".npy")])
            if len(keypoint_files) < sequence_length:
                logging.warning(f"Sample {sample_path} has insufficient keypoints ({len(keypoint_files)}). Skipping.")
                continue
            try:
                seq = [np.load(os.path.join(sample_path, keypoint_files[i])) for i in range(sequence_length)]
                sequences.append(np.array(seq))
                labels.append(gesture_idx)
            except Exception as e:
                logging.error(f"Error loading keypoints in {sample_path}: {e}")
                continue
    if not sequences:
        logging.error("No valid sequences found. Exiting.")
        raise ValueError("No valid sequences found.")
    return np.array(sequences), np.array(labels)

def build_model(sequence_length, num_features, num_classes):
    model = Sequential([
        Conv1D(64, kernel_size=3, activation="relu", input_shape=(sequence_length, num_features)),
        MaxPooling1D(pool_size=2),
        Bidirectional(LSTM(128, return_sequences=True)),
        Dropout(0.3),
        Attention(),
        LSTM(64),
        Dropout(0.3),
        Dense(64, activation="relu"),
        Dense(num_classes, activation="softmax")
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def save_metrics(history, test_metrics, output_dir, gestures):
    """Save training history and test metrics."""
    os.makedirs(output_dir, exist_ok=True)
    history_dict = {
        key: [float(v) for v in values] for key, values in history.history.items()
    }
    history_dict["gestures"] = gestures
    with open(os.path.join(output_dir, "training_history.json"), "w") as f:
        json.dump(history_dict, f, indent=4)
    with open(os.path.join(output_dir, "test_metrics.json"), "w") as f:
        json.dump(test_metrics, f, indent=4)
    logging.info(f"Saved metrics to {output_dir}")

def main():
    """Main function to train the model."""
    try:
        config = load_config()
        preprocess_config = config["preprocessing"]
        train_config = config["training"]
        log_config = config["logging"]
        gestures = config["data_collection"]["gestures"]
        sequence_length = preprocess_config["sequence_length"]
        keypoint_dir = preprocess_config["processed_dataset_dir"]

        # Setup logging
        setup_logging(log_config["log_dir"], log_config["log_level"])

        # Create sequences
        logging.info("Creating sequences...")
        X, y = create_sequences(keypoint_dir, sequence_length, gestures)
        y = to_categorical(y, num_classes=len(gestures))

        # Split data
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, train_size=0.7, stratify=y.argmax(axis=1), random_state=42
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, train_size=0.5, stratify=y_temp.argmax(axis=1), random_state=42
        )
        logging.info(f"Data split: {len(X_train)} train, {len(X_val)} val, {len(X_test)} test sequences")

        # Build model
        model = build_model(sequence_length, 63, len(gestures))
        logging.info("Model built successfully.")

        # Callbacks
        os.makedirs("checkpoints", exist_ok=True)
        callbacks = [
            EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
            ModelCheckpoint(
                os.path.join("checkpoints", "lstm_model_{epoch:02d}_acc{val_accuracy:.4f}.keras"),
                monitor="val_accuracy", save_best_only=True, mode="max", verbose=1,
                save_weights_only=False
            ),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1)
        ]

        # Custom callback for F1 score, tqdm progress, and per-epoch metrics
        class ProgressAndMetrics(tf.keras.callbacks.Callback):
            def __init__(self):
                super().__init__()
                self.f1_scores = []

            def on_epoch_begin(self, epoch, logs=None):
                self.epoch_bar = tqdm(total=1, desc=f"Epoch {epoch+1}/{train_config['epochs']}", unit="epoch")

            def on_epoch_end(self, epoch, logs=None):
                self.epoch_bar.update(1)
                self.epoch_bar.close()
                y_val_pred = self.model.predict(X_val, verbose=0).argmax(axis=1)
                y_val_true = y_val.argmax(axis=1)
                f1 = f1_score(y_val_true, y_val_pred, average="macro", zero_division=0)
                precision = precision_score(y_val_true, y_val_pred, average="macro", zero_division=0)
                recall = recall_score(y_val_true, y_val_pred, average="macro", zero_division=0)
                self.f1_scores.append(float(f1))
                logs["f1"] = f1
                logs["val_precision"] = float(precision)
                logs["val_recall"] = float(recall)
                logging.info(f"Epoch {epoch+1}: F1 Score = {f1:.4f}, Precision = {precision:.4f}, Recall = {recall:.4f}")

            def on_train_end(self, logs=None):
                self.model.f1_scores = self.f1_scores  # Store for later use

        callbacks.append(ProgressAndMetrics())

        # Train model
        logging.info("Starting training...")
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=train_config["epochs"],
            batch_size=train_config["batch_size"],
            callbacks=callbacks,
            verbose=0  # Silent mode since tqdm handles progress
        )

        # Evaluate on test set
        y_pred = model.predict(X_test, verbose=0)
        y_true = y_test.argmax(axis=1)
        y_pred_classes = y_pred.argmax(axis=1)
        test_metrics = {
            "test_precision": float(precision_score(y_true, y_pred_classes, average="macro", zero_division=0)),
            "test_recall": float(recall_score(y_true, y_pred_classes, average="macro", zero_division=0)),
            "test_f1": float(f1_score(y_true, y_pred_classes, average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(y_true, y_pred_classes).tolist(),
            "gestures": gestures
        }

        # Save metrics and model
        history.history["val_f1"] = history.model.f1_scores  # Add F1 scores to history
        save_metrics(history, test_metrics, "metrics", gestures)
        model.save(train_config["model_save_path"])
        logging.info(f"Saved final model to {train_config['model_save_path']}")
        logging.info(f"Training completed. Final accuracy: {history.history['accuracy'][-1]:.4f}, "
                     f"Validation accuracy: {history.history['val_accuracy'][-1]:.4f}, "
                     f"Validation F1: {history.history['val_f1'][-1]:.4f}")

    except Exception as e:
        logging.error(f"Training failed: {e}")
        raise

if __name__ == "__main__":
    main()
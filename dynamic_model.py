import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Conv1D, MaxPooling1D, Bidirectional, BatchNormalization, Input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, matthews_corrcoef
import os
import json
import logging
from datetime import datetime
from tqdm import tqdm
import keras

# Suppress TensorFlow warnings
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

# Custom Self-Attention Layer
@keras.saving.register_keras_serializable()
class SelfAttention(tf.keras.layers.Layer):
    def __init__(self, units, **kwargs):
        super(SelfAttention, self).__init__(**kwargs)
        self.units = units
        self.W = None
        self.V = None

    def build(self, input_shape):
        self.W = self.add_weight(
            name='W',
            shape=(input_shape[-1], self.units),
            initializer='glorot_uniform',
            trainable=True
        )
        self.V = self.add_weight(
            name='V',
            shape=(self.units, 1),
            initializer='glorot_uniform',
            trainable=True
        )
        super(SelfAttention, self).build(input_shape)

    def call(self, inputs):
        score = tf.keras.activations.tanh(tf.matmul(inputs, self.W))
        score = tf.matmul(score, self.V)
        attention_weights = tf.nn.softmax(score, axis=1)
        context_vector = attention_weights * inputs
        return context_vector

    def get_config(self):
        config = super(SelfAttention, self).get_config()
        config.update({"units": self.units})
        return config

# Setup logging
def setup_logging(log_dir, log_level):
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"train_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    logging.basicConfig(
        filename=log_file,
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s - %(levelname)s - %(message)s"
    )
    logging.info(f"Logging initialized at {log_file}")
    return log_file

def load_config(config_path="config.json"):
    try:
        with open(config_path, "r") as f:
            config = json.load(f)
        if not config.get("preprocessing", {}).get("sequence_length", 0) > 0:
            raise ValueError("Sequence length must be positive")
        if not config.get("data_collection", {}).get("gestures"):
            raise ValueError("No gestures defined in config")
        return config
    except FileNotFoundError:
        logging.error(f"Config file {config_path} not found.")
        raise
    except json.JSONDecodeError:
        logging.error(f"Invalid JSON format in {config_path}.")
        raise
    except ValueError as e:
        logging.error(f"Config validation error: {str(e)}")
        raise

def augment_keypoints(keypoints, noise_scale=0.01):
    noise = np.random.normal(0, noise_scale, keypoints.shape)
    return keypoints + noise

def create_sequences(config, keypoint_dir, default_sequence_length, gestures):
    sequence_groups = {}
    for gesture_idx, gesture in enumerate(gestures):
        gesture_dir = os.path.join(keypoint_dir, gesture)
        if not os.path.exists(gesture_dir):
            logging.warning(f"Gesture directory {gesture_dir} does not exist. Skipping.")
            continue
        sequence_length = config["data_collection"]["gestures"][gesture].get("sequence_length", default_sequence_length)
        min_frames = 1 if config["data_collection"]["gestures"][gesture]["gesture_type"] == "static" else 20
        if sequence_length not in sequence_groups:
            sequence_groups[sequence_length] = {"sequences": [], "labels": [], "gesture_indices": set()}
        keypoint_files = sorted([f for f in os.listdir(gesture_dir) if f.endswith(".npy")])
        if not keypoint_files:
            logging.warning(f"No keypoint files found in {gesture_dir}. Skipping.")
            continue
        for keypoint_file in tqdm(keypoint_files, desc=f"Loading {gesture}", unit="file"):
            file_path = os.path.join(gesture_dir, keypoint_file)
            try:
                keypoints = np.load(file_path)
                if keypoints.shape[0] < sequence_length:
                    logging.warning(f"File {file_path} has {keypoints.shape[0]} frames, less than {sequence_length}. Skipping.")
                    continue
                keypoints = augment_keypoints(keypoints, noise_scale=0.01)
                sequence_groups[sequence_length]["sequences"].append(keypoints)
                sequence_groups[sequence_length]["labels"].append(gesture_idx)
                sequence_groups[sequence_length]["gesture_indices"].add(gesture_idx)
            except Exception as e:
                logging.error(f"Error loading keypoints in {file_path}: {str(e)}")
                continue
    if not sequence_groups:
        logging.error("No valid sequences found. Exiting.")
        raise ValueError("No valid sequences found.")
    for seq_len in sequence_groups:
        sequences = sequence_groups[seq_len]["sequences"]
        labels = sequence_groups[seq_len]["labels"]
        if len(sequences) != len(labels):
            logging.error(f"Mismatch in sequences ({len(sequences)}) and labels ({len(labels)}) for sequence length {seq_len}")
            raise ValueError(f"Mismatch in sequences and labels for sequence length {seq_len}")
        sequence_groups[seq_len]["sequences"] = np.array(sequences)
        sequence_groups[seq_len]["labels"] = np.array(labels)
        sequence_groups[seq_len]["gestures"] = [gestures[i] for i in sorted(sequence_groups[seq_len]["gesture_indices"])]
        logging.info(f"Created {len(sequence_groups[seq_len]['sequences'])} sequences for sequence length {seq_len} across {len(sequence_groups[seq_len]['gestures'])} gestures")
    return sequence_groups

def build_model(sequence_length, num_features, num_classes):
    if sequence_length < 1 or num_features < 1 or num_classes < 1:
        raise ValueError("Invalid model parameters: sequence_length, num_features, and num_classes must be positive")
    
    use_conv = sequence_length >= 3
    conv_kernel_size = 1 if sequence_length == 1 else 3
    
    layers = [Input(shape=(sequence_length, num_features))]
    if use_conv:
        layers.extend([
            Conv1D(64, kernel_size=conv_kernel_size, activation="relu"),
            BatchNormalization(),
            MaxPooling1D(pool_size=2) if sequence_length >= 4 else tf.keras.layers.Lambda(lambda x: x),
        ])
    layers.extend([
        Bidirectional(LSTM(64, return_sequences=True)),
        Dropout(0.3),
        SelfAttention(units=64),
        LSTM(32),
        Dropout(0.3),
        Dense(32, activation="relu"),
        BatchNormalization(),
        Dense(num_classes, activation="softmax")
    ])
    
    model = Sequential(layers)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    model_summary = []
    model.summary(print_fn=lambda x: model_summary.append(x))
    logging.info("\nModel Summary:\n" + "\n".join(model_summary))
    return model

def compute_metrics(y_true, y_pred, gestures, present_gestures):
    y_true_classes = y_true.argmax(axis=1) if y_true.ndim > 1 else y_true
    y_pred_classes = y_pred.argmax(axis=1) if y_pred.ndim > 1 else y_pred
    num_classes = len(gestures)
    cm = confusion_matrix(y_true_classes, y_pred_classes, labels=range(num_classes))
    precision = precision_score(y_true_classes, y_pred_classes, average=None, labels=range(num_classes), zero_division=0)
    recall = recall_score(y_true_classes, y_pred_classes, average=None, labels=range(num_classes), zero_division=0)
    f1 = f1_score(y_true_classes, y_pred_classes, average=None, labels=range(num_classes), zero_division=0)
    specificity = []
    for i in range(num_classes):
        tn = cm.sum() - (cm[i, :].sum() + cm[:, i].sum() - cm[i, i])
        fp = cm[:, i].sum() - cm[i, i]
        specificity.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)
    auc = 0.0
    if len(np.unique(y_true_classes)) > 1:
        try:
            auc = roc_auc_score(y_true, y_pred, multi_class="ovr") if y_pred.ndim > 1 else 0.0
        except ValueError as e:
            logging.warning(f"ROC AUC score could not be computed: {str(e)}")
    return {
        "precision_macro": float(precision_score(y_true_classes, y_pred_classes, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true_classes, y_pred_classes, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true_classes, y_pred_classes, average="macro", zero_division=0)),
        "precision_micro": float(precision_score(y_true_classes, y_pred_classes, average="micro", zero_division=0)),
        "recall_micro": float(recall_score(y_true_classes, y_pred_classes, average="micro", zero_division=0)),
        "f1_micro": float(f1_score(y_true_classes, y_pred_classes, average="micro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true_classes, y_pred_classes, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true_classes, y_pred_classes, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true_classes, y_pred_classes, average="weighted", zero_division=0)),
        "specificity_macro": float(np.mean(specificity)),
        "balanced_accuracy": float(np.mean(recall_score(y_true_classes, y_pred_classes, average=None, zero_division=0))),
        "mcc": float(matthews_corrcoef(y_true_classes, y_pred_classes)),
        "auc": float(auc),
        "confusion_matrix": cm.tolist(),
        "per_class_precision": {gestures[i]: float(precision[i]) for i in range(num_classes)},
        "per_class_recall": {gestures[i]: float(recall[i]) for i in range(num_classes)},
        "per_class_f1": {gestures[i]: float(f1[i]) for i in range(num_classes)},
        "per_class_specificity": {gestures[i]: float(specificity[i]) for i in range(num_classes)}
    }

def save_metrics(metrics, output_dir, sequence_length, metric_type, gestures, epoch=None):
    os.makedirs(output_dir, exist_ok=True)
    metrics_file = os.path.join(output_dir, f"metrics_seq{sequence_length}.json")
    all_metrics = {}
    if os.path.exists(metrics_file):
        with open(metrics_file, "r") as f:
            all_metrics = json.load(f)
    
    if metric_type == "training":
        all_metrics.setdefault("training", {"loss": [], "accuracy": [], "gestures": gestures})
        all_metrics["training"]["loss"].append(float(metrics.get("loss", 0.0)))
        all_metrics["training"]["accuracy"].append(float(metrics.get("accuracy", 0.0)))
    elif metric_type == "validation":
        all_metrics.setdefault("validation", {"gestures": gestures})
        for key, value in metrics.items():
            if key.startswith("val_"):
                all_metrics["validation"].setdefault(key, []).append(value if isinstance(value, (list, dict)) else float(value))
    elif metric_type == "test":
        all_metrics["test"] = {k: v if isinstance(v, (list, dict)) else float(v) for k, v in metrics.items()}
        all_metrics["test"]["gestures"] = gestures
    
    with open(metrics_file, "w") as f:
        json.dump(all_metrics, f, indent=4)
    logging.info(f"Saved {metric_type} metrics for sequence length {sequence_length} to {metrics_file}")

def main():
    try:
        config = load_config()
        preprocess_config = config["preprocessing"]
        train_config = config["training"]
        log_config = config["logging"]
        gestures = list(config["data_collection"]["gestures"].keys())
        default_sequence_length = preprocess_config["sequence_length"]
        keypoint_dir = preprocess_config["processed_dataset_dir"]

        # Setup logging
        setup_logging(log_config["log_dir"], log_config["log_level"])

        # Create sequences
        logging.info("Creating sequences...")
        sequence_groups = create_sequences(config, keypoint_dir, default_sequence_length, gestures)

        # Train models for each sequence length
        for sequence_length in sequence_groups:
            X = sequence_groups[sequence_length]["sequences"]
            y = sequence_groups[sequence_length]["labels"]
            present_gestures = sequence_groups[sequence_length]["gestures"]
            y = to_categorical(y, num_classes=len(gestures))

            # Ensure at least two classes
            unique_classes = len(np.unique(y.argmax(axis=1)))
            if unique_classes < 2:
                logging.warning(f"Only {unique_classes} class(es) found for sequence length {sequence_length}. Skipping.")
                continue

            # Split data
            X_train, X_temp, y_train, y_temp = train_test_split(
                X, y, train_size=0.8, stratify=y.argmax(axis=1), random_state=42
            )
            X_val, X_test, y_val, y_test = train_test_split(
                X_temp, y_temp, train_size=0.5, stratify=y_temp.argmax(axis=1), random_state=42
            )
            if len(X_train) != len(y_train) or len(X_val) != len(y_val) or len(X_test) != len(y_test):
                logging.error("Cardinality mismatch in data splits")
                raise ValueError("Cardinality mismatch in data splits")
            logging.info(f"Data split for sequence length {sequence_length}: {len(X_train)} train, {len(X_val)} val, {len(X_test)} test sequences")

            # Build model
            model = build_model(sequence_length, 63, len(gestures))
            logging.info(f"Built model for sequence length {sequence_length}")

            # Callbacks
            os.makedirs("checkpoints", exist_ok=True)
            callbacks = [
                EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
                ModelCheckpoint(
                    os.path.join("checkpoints", f"lstm_model_seq{sequence_length}" + "_{epoch:02d}_acc{val_accuracy:.4f}.keras"),
                    monitor="val_accuracy", save_best_only=True, mode="max", verbose=1
                ),
                ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1)
            ]

            # Custom callback for validation metrics and progress
            class ProgressAndMetrics(tf.keras.callbacks.Callback):
                def __init__(self, output_dir, gestures, present_gestures):
                    super().__init__()
                    self.output_dir = output_dir
                    self.gestures = gestures
                    self.present_gestures = present_gestures
                    self.compute_validation_metrics = len(np.unique(y_val.argmax(axis=1))) > 1

                def on_epoch_begin(self, epoch, logs=None):
                    self.epoch_bar = tqdm(total=1, desc=f"Epoch {epoch+1}/{train_config['epochs']}", unit="epoch")

                def on_epoch_end(self, epoch, logs=None):
                    self.epoch_bar.update(1)
                    self.epoch_bar.close()
                    save_metrics(logs, self.output_dir, sequence_length, "training", self.gestures, epoch)
                    if self.compute_validation_metrics:
                        y_val_pred = self.model.predict(X_val, verbose=0)
                        val_metrics = compute_metrics(y_val, y_val_pred, self.gestures, self.present_gestures)
                        logs.update({f"val_{k}": v for k, v in val_metrics.items()})
                        logging.info(f"Epoch {epoch+1}: F1 Macro = {val_metrics['f1_macro']:.4f}, "
                                     f"Precision Macro = {val_metrics['precision_macro']:.4f}, "
                                     f"Recall Macro = {val_metrics['recall_macro']:.4f}")
                        save_metrics(val_metrics, self.output_dir, sequence_length, "validation", self.gestures, epoch)

            callbacks.append(ProgressAndMetrics("metric", gestures, present_gestures))

            # Train model
            logging.info(f"Starting training for sequence length {sequence_length}...")
            history = model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=train_config["epochs"],
                batch_size=train_config["batch_size"],
                callbacks=callbacks,
                verbose=0
            )

            # Evaluate on test set
            y_pred = model.predict(X_test, verbose=0)
            test_metrics = compute_metrics(y_test, y_pred, gestures, present_gestures)
            save_metrics(test_metrics, "metric", sequence_length, "test", gestures)
            model.save(f"{train_config['model_save_path'].replace('.keras', f'_seq{sequence_length}.keras')}")
            logging.info(f"Saved model and test metrics for sequence length {sequence_length}")

    except Exception as e:
        logging.error(f"Training failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()
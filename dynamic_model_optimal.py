import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["ABSL_LOGGING_LEVEL"] = "ERROR"
os.environ["TF_CUDNN_DETERMINISTIC"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import tensorflow as tf
tf.get_logger().setLevel("ERROR")
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Conv1D, MaxPooling1D, Bidirectional, BatchNormalization, Input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, Callback
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, matthews_corrcoef
import json
import logging
from datetime import datetime
from tqdm import tqdm
import keras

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
        if not config.get("training", {}).get("model_save_path"):
            raise ValueError("No model save path defined in config")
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

def create_sequences(config, keypoint_dir, sequence_length, gestures):
    sequences = []
    labels = []
    for gesture_idx, gesture in enumerate(gestures):
        gesture_dir = os.path.join(keypoint_dir, gesture)
        if not os.path.exists(gesture_dir):
            logging.warning(f"Gesture directory {gesture_dir} does not exist. Skipping.")
            continue
        keypoint_files = sorted([f for f in os.listdir(gesture_dir) if f.endswith(".npy")])
        if not keypoint_files:
            logging.warning(f"No keypoint files found in {gesture_dir}. Skipping.")
            continue
        for keypoint_file in tqdm(keypoint_files, desc=f"Loading {gesture}", unit="file"):
            file_path = os.path.join(gesture_dir, keypoint_file)
            try:
                keypoints = np.load(file_path)
                if keypoints.shape[0] != sequence_length:
                    logging.warning(f"File {file_path} has {keypoints.shape[0]} frames, expected {sequence_length}. Skipping.")
                    continue
                keypoints = augment_keypoints(keypoints, noise_scale=0.01)
                sequences.append(keypoints)
                labels.append(gesture_idx)
            except Exception as e:
                logging.error(f"Error loading keypoints in {file_path}: {str(e)}")
                continue
    if not sequences:
        logging.error("No valid sequences found. Exiting.")
        raise ValueError("No valid sequences found.")
    sequences = np.array(sequences)
    labels = np.array(labels)
    if len(sequences) != len(labels):
        logging.error(f"Mismatch in sequences ({len(sequences)}) and labels ({len(labels)})")
        raise ValueError("Mismatch in sequences and labels")
    logging.info(f"Created {len(sequences)} sequences for sequence length {sequence_length} across {len(gestures)} gestures")
    return sequences, labels, gestures

def build_model(sequence_length, num_features, num_classes):
    if sequence_length < 1 or num_features < 1 or num_classes < 1:
        raise ValueError("Invalid model parameters: sequence_length, num_features, and num_classes must be positive")
    
    layers = [
        Input(shape=(sequence_length, num_features)),
        Conv1D(64, kernel_size=3, activation="relu"),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Bidirectional(LSTM(64, return_sequences=True)),
        Dropout(0.3),
        SelfAttention(units=64),
        LSTM(32),
        Dropout(0.3),
        Dense(32, activation="relu"),
        BatchNormalization(),
        Dense(num_classes, activation="softmax")
    ]
    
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

def compute_metrics(y_true, y_pred, gestures):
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
    metrics = {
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
        "per_class_specificity": {gestures[i]: float(specificity[i]) for i in range(num_classes)},
        "y_true": y_true.tolist(),
        "y_pred": y_pred.tolist()
    }
    return metrics

def save_metrics(metrics, output_dir, sequence_length, metric_type, gestures, epoch=None, model_save_path=None):
    os.makedirs(output_dir, exist_ok=True)
    metrics_file = os.path.join(output_dir, f"metrics_seq{sequence_length}.json")
    all_metrics = {}
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    if os.path.exists(metrics_file):
        try:
            with open(metrics_file, "r") as f:
                all_metrics = json.load(f)
        except json.JSONDecodeError:
            logging.warning(f"Corrupted metrics file {metrics_file}. Starting fresh.")

    all_metrics.setdefault("sequence_length", sequence_length)
    all_metrics.setdefault("model_save_path", model_save_path)
    all_metrics.setdefault("gestures", gestures)
    all_metrics.setdefault("training", {"epochs": [], "metrics": []})
    all_metrics.setdefault("validation", {"epochs": [], "metrics": []})
    all_metrics.setdefault("test", {})

    def serialize_metrics(metrics_dict):
        serialized = {}
        for k, v in metrics_dict.items():
            if isinstance(v, (np.floating, np.integer)):
                serialized[k] = float(v)
            elif isinstance(v, dict):
                serialized[k] = {kk: float(vv) if isinstance(vv, (np.floating, np.integer)) else vv for kk, vv in v.items()}
            elif isinstance(v, list):
                serialized[k] = [float(vv) if isinstance(vv, (np.floating, np.integer)) else vv for vv in v]
            else:
                serialized[k] = v
        return serialized

    if metric_type == "training":
        all_metrics["training"]["epochs"].append({
            "epoch": epoch + 1,
            "timestamp": timestamp,
            "metrics": serialize_metrics({
                "loss": metrics.get("loss", 0.0),
                "accuracy": metrics.get("accuracy", 0.0)
            })
        })
    elif metric_type == "validation":
        all_metrics["validation"]["epochs"].append({
            "epoch": epoch + 1,
            "timestamp": timestamp,
            "metrics": serialize_metrics(metrics)
        })
    elif metric_type == "test":
        all_metrics["test"] = {
            "timestamp": timestamp,
            "metrics": serialize_metrics(metrics)
        }

    try:
        with open(metrics_file, "w") as f:
            json.dump(all_metrics, f, indent=4)
        logging.info(f"Saved {metric_type} metrics for sequence length {sequence_length} to {metrics_file}")
    except Exception as e:
        logging.error(f"Failed to save metrics to {metrics_file}: {str(e)}")

class CustomModelCheckpoint(Callback):
    def __init__(self, filepath, monitor='val_opt_score', save_best_only=True, mode='min', verbose=1):
        super(CustomModelCheckpoint, self).__init__()
        self.filepath = filepath
        self.monitor = monitor
        self.save_best_only = save_best_only
        self.mode = mode
        self.verbose = verbose
        self.best_score = float('inf') if mode == 'min' else -float('inf')
        self.best_weights = None
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        val_loss = logs.get('val_loss', float('inf'))
        val_accuracy = logs.get('val_accuracy', 0.0)
        current_score = val_loss + (1.0 - val_accuracy)

        if self.mode == 'min' and (not self.save_best_only or current_score < self.best_score):
            self.best_score = current_score
            self.best_weights = self.model.get_weights()
            if self.verbose:
                logging.info(f"Epoch {epoch + 1}: {self.monitor} improved to {current_score:.4f}, saving model to {self.filepath}")
            self.model.save(self.filepath)
        elif self.mode == 'max' and (not self.save_best_only or current_score > self.best_score):
            self.best_score = current_score
            self.best_weights = self.model.get_weights()
            if self.verbose:
                logging.info(f"Epoch {epoch + 1}: {self.monitor} improved to {current_score:.4f}, saving model to {self.filepath}")
            self.model.save(self.filepath)

    def on_train_end(self, logs=None):
        if self.save_best_only and self.best_weights is not None:
            self.model.set_weights(self.best_weights)

def main():
    try:
        config = load_config()
        preprocess_config = config["preprocessing"]
        train_config = config["training"]
        log_config = config["logging"]
        gestures = list(config["data_collection"]["gestures"].keys())
        sequence_length = preprocess_config["sequence_length"]
        keypoint_dir = preprocess_config["processed_dataset_dir"]

        setup_logging(log_config["log_dir"], log_config["log_level"])
        os.makedirs("checkpoints", exist_ok=True)
        os.makedirs("models", exist_ok=True)
        os.makedirs("metric", exist_ok=True)
        os.makedirs("plots", exist_ok=True)
        logging.info("Creating sequences...")
        sequences, labels, gestures = create_sequences(config, keypoint_dir, sequence_length, gestures)

        X = sequences
        y = labels
        y = to_categorical(y, num_classes=len(gestures))

        unique_classes = len(np.unique(y.argmax(axis=1)))
        if unique_classes < 2:
            logging.warning(f"Only {unique_classes} class(es) found. Skipping.")
            return

        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, train_size=0.8, stratify=y.argmax(axis=1), random_state=42
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, train_size=0.5, stratify=y_temp.argmax(axis=1), random_state=42
        )
        if len(np.unique(y_val.argmax(axis=1))) < 2 or len(np.unique(y_test.argmax(axis=1))) < 2:
            logging.error("Validation or test set has only one class. Aborting.")
            raise ValueError("Validation or test set has only one class")
        if len(X_train) != len(y_train) or len(X_val) != len(y_val) or len(X_test) != len(y_test):
            logging.error("Cardinality mismatch in data splits")
            raise ValueError("Cardinality mismatch in data splits")
        logging.info(f"Data split: {len(X_train)} train, {len(X_val)} val, {len(X_test)} test sequences")

        model_save_path = train_config["model_save_path"]
        checkpoint_path = os.path.join("checkpoints", f"lstm_model_seq{sequence_length}_opt.keras")
        if os.path.exists(checkpoint_path):
            logging.info(f"Loading existing model from {checkpoint_path}")
            model = load_model(checkpoint_path, custom_objects={"SelfAttention": SelfAttention})
            start_epoch = len([e for e in json.load(open(f"metric/metrics_seq{sequence_length}.json", "r"))["training"]["epochs"]]) + 1
        else:
            model = build_model(sequence_length, 63, len(gestures))
            start_epoch = 1
            logging.info(f"Built new model for sequence length {sequence_length}")

        callbacks = [
            EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
            CustomModelCheckpoint(
                checkpoint_path,
                monitor="val_opt_score",
                save_best_only=True,
                mode="min",
                verbose=1
            ),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1)
        ]

        class ProgressAndMetrics(tf.keras.callbacks.Callback):
            def __init__(self, output_dir, gestures):
                super().__init__()
                self.output_dir = output_dir
                self.gestures = gestures
                self.compute_validation_metrics = len(np.unique(y_val.argmax(axis=1))) > 1
                if not self.compute_validation_metrics:
                    logging.warning("Validation metrics cannot be computed: insufficient unique classes in y_val")

            def on_epoch_begin(self, epoch, logs=None):
                self.epoch_bar = tqdm(total=1, desc=f"Epoch {epoch+1}/{train_config['epochs']}", unit="epoch")

            def on_epoch_end(self, epoch, logs=None):
                self.epoch_bar.update(1)
                self.epoch_bar.set_postfix({
                    'loss': f"{logs.get('loss', 0.0):.4f}",
                    'accuracy': f"{logs.get('accuracy', 0.0):.4f}"
                })
                self.epoch_bar.close()

                save_metrics(logs, self.output_dir, sequence_length, "training", self.gestures, epoch, model_save_path)

                if self.compute_validation_metrics:
                    y_val_pred = self.model.predict(X_val, verbose=0)
                    val_metrics = compute_metrics(y_val, y_val_pred, self.gestures)
                    val_metrics["val_loss"] = float(logs.get("val_loss", 0.0))
                    val_metrics["val_accuracy"] = float(logs.get("val_accuracy", 0.0))
                    val_metrics["val_opt_score"] = float(val_metrics["val_loss"] + (1.0 - val_metrics["val_accuracy"]))
                    logs.update({k: v for k, v in val_metrics.items()})

                    print(f"Epoch {epoch+1} Metrics:")
                    print(f"  Training Loss: {logs.get('loss', 0.0):.4f}, Training Accuracy: {logs.get('accuracy', 0.0):.4f}")
                    print(f"  Validation Loss: {val_metrics['val_loss']:.4f}, Validation Accuracy: {val_metrics['val_accuracy']:.4f}")
                    print(f"  F1 Macro: {val_metrics['f1_macro']:.4f}, Precision Macro: {val_metrics['precision_macro']:.4f}, "
                          f"Recall Macro: {val_metrics['recall_macro']:.4f}, AUC: {val_metrics['auc']:.4f}")

                    save_metrics(val_metrics, self.output_dir, sequence_length, "validation", self.gestures, epoch, model_save_path)
                else:
                    logging.warning(f"Epoch {epoch+1}: Skipping validation metrics due to insufficient data")

        callbacks.append(ProgressAndMetrics("metric", gestures))

        logging.info(f"Starting training for sequence length {sequence_length} from epoch {start_epoch}...")
        model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=train_config["epochs"],
            initial_epoch=start_epoch - 1,
            batch_size=train_config["batch_size"],
            callbacks=callbacks,
            verbose=0
        )

        y_pred = model.predict(X_test, verbose=0)
        test_metrics = compute_metrics(y_test, y_pred, gestures)
        test_metrics["val_loss"] = float(model.evaluate(X_test, y_test, verbose=0)[0])
        test_metrics["val_accuracy"] = float(model.evaluate(X_test, y_test, verbose=0)[1])
        test_metrics["val_opt_score"] = float(test_metrics["val_loss"] + (1.0 - test_metrics["val_accuracy"]))
        save_metrics(test_metrics, "metric", sequence_length, "test", gestures, model_save_path=model_save_path)
        model.save(model_save_path)
        logging.info(f"Saved final model for sequence length {sequence_length} to {model_save_path}")

    except KeyboardInterrupt:
        logging.info("Training interrupted by user. Saving current state...")
        if 'model' in locals():
            model.save(model_save_path)
            logging.info(f"Model saved to {model_save_path}")
        raise
    except Exception as e:
        logging.error(f"Training failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()
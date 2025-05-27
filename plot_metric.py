import json
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support
import logging

# Setup logging
def setup_logging(log_dir):
    """Configure logging with timestamped log file."""
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "plot_metrics.log")
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )
    logging.info(f"Logging initialized at {log_file}")

def load_metrics(history_path="metrics/training_history.json", test_path="metrics/test_metrics.json"):
    """Load training history and test metrics from JSON files."""
    try:
        with open(history_path, "r") as f:
            history = json.load(f)
        with open(test_path, "r") as f:
            test_metrics = json.load(f)
        return history, test_metrics
    except FileNotFoundError as e:
        logging.error(f"Metrics file not found: {e}")
        raise
    except json.JSONDecodeError as e:
        logging.error(f"Invalid JSON format: {e}")
        raise

def plot_training_metrics(history, output_dir):
    """Plot training and validation metrics over epochs."""
    epochs = range(1, len(history["loss"]) + 1)
    
    # Plot Training and Validation Loss
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history["loss"], label="Training Loss", color="blue")
    plt.plot(epochs, history["val_loss"], label="Validation Loss", color="orange")
    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, "training_validation_loss.png"))
    plt.close()
    logging.info("Saved training and validation loss plot")

    # Plot Training and Validation Accuracy
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history["accuracy"], label="Training Accuracy", color="blue")
    plt.plot(epochs, history["val_accuracy"], label="Validation Accuracy", color="orange")
    plt.title("Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, "training_validation_accuracy.png"))
    plt.close()
    logging.info("Saved training and validation accuracy plot")

    # Plot Validation Metrics (F1, Precision, Recall)
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history["val_f1"], label="Validation F1 Score", color="green")
    plt.plot(epochs, history["val_precision"], label="Validation Precision", color="purple")
    plt.plot(epochs, history["val_recall"], label="Validation Recall", color="red")
    plt.title("Validation Metrics")
    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, "validation_metrics.png"))
    plt.close()
    logging.info("Saved validation metrics plot")

def plot_test_metrics(test_metrics, output_dir):
    """Plot test set precision, recall, and F1 score."""
    metrics = ["Precision", "Recall", "F1 Score"]
    values = [test_metrics["test_precision"], test_metrics["test_recall"], test_metrics["test_f1"]]
    
    plt.figure(figsize=(8, 6))
    plt.bar(metrics, values, color=["blue", "orange", "green"])
    plt.title("Test Set Metrics")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    for i, v in enumerate(values):
        plt.text(i, v + 0.02, f"{v:.4f}", ha="center")
    plt.savefig(os.path.join(output_dir, "test_metrics.png"))
    plt.close()
    logging.info("Saved test metrics plot")

def plot_confusion_matrix(test_metrics, output_dir):
    """Plot confusion matrix as a heatmap."""
    cm = np.array(test_metrics["confusion_matrix"])
    gestures = test_metrics["gestures"]
    
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(label="Count")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks(range(len(gestures)), gestures, rotation=45, ha="right")
    plt.yticks(range(len(gestures)), gestures)
    
    # Add text annotations
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha="center", va="center", color="black")
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"))
    plt.close()
    logging.info("Saved confusion matrix plot")

def plot_per_class_metrics(test_metrics, output_dir):
    """Plot per-class precision, recall, and F1 scores."""
    cm = np.array(test_metrics["confusion_matrix"])
    gestures = test_metrics["gestures"]
    n_classes = len(gestures)
    
    # Compute per-class metrics
    precision, recall, f1, _ = precision_recall_fscore_support(
        np.argmax(cm, axis=1), np.argmax(cm, axis=0), average=None, zero_division=0
    )
    
    x = np.arange(n_classes)
    width = 0.25
    
    plt.figure(figsize=(12, 6))
    plt.bar(x - width, precision, width, label="Precision", color="blue")
    plt.bar(x, recall, width, label="Recall", color="orange")
    plt.bar(x + width, f1, width, label="F1 Score", color="green")
    
    plt.title("Per-Class Metrics")
    plt.xlabel("Gesture")
    plt.ylabel("Score")
    plt.xticks(x, gestures, rotation=45, ha="right")
    plt.legend()
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "per_class_metrics.png"))
    plt.close()
    logging.info("Saved per-class metrics plot")

def main():
    """Main function to generate all plots."""
    try:
        setup_logging("logs")
        history, test_metrics = load_metrics()
        
        # Create output directory for plots
        output_dir = "plots"
        os.makedirs(output_dir, exist_ok=True)
        
        # Generate plots
        plot_training_metrics(history, output_dir)
        plot_test_metrics(test_metrics, output_dir)
        plot_confusion_matrix(test_metrics, output_dir)
        plot_per_class_metrics(test_metrics, output_dir)
        
        logging.info("All plots generated successfully")
        
    except Exception as e:
        logging.error(f"Failed to generate plots: {e}")
        raise

if __name__ == "__main__":
    main()
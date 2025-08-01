import json
import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import roc_curve, auc
from datetime import datetime

# Set Seaborn style for better visuals
sns.set(style="whitegrid")

def load_metrics(metrics_file):
    """Load metrics from a JSON file."""
    try:
        with open(metrics_file, 'r') as f:
            metrics = json.load(f)
        return metrics
    except FileNotFoundError:
        print(f"Error: Metrics file {metrics_file} not found.")
        raise
    except json.JSONDecodeError:
        print(f"Error: Invalid JSON format in {metrics_file}.")
        raise

def plot_loss(metrics, sequence_length, output_dir):
    """Plot training and validation loss over epochs."""
    epochs = [entry['epoch'] for entry in metrics['training']['epochs']]
    train_loss = [entry['metrics']['loss'] for entry in metrics['training']['epochs']]
    val_loss = [entry['metrics']['val_loss'] for entry in metrics['validation']['epochs']]

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_loss, label='Training Loss', marker='o')
    plt.plot(epochs, val_loss, label='Validation Loss', marker='o')
    plt.title(f'Training and Validation Loss (Sequence Length: {sequence_length})')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    output_path = os.path.join(output_dir, f'loss_seq{sequence_length}.png')
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"Saved loss plot to {output_path}")

def plot_accuracy(metrics, sequence_length, output_dir):
    """Plot training and validation accuracy over epochs."""
    epochs = [entry['epoch'] for entry in metrics['training']['epochs']]
    train_accuracy = [entry['metrics']['accuracy'] for entry in metrics['training']['epochs']]
    val_accuracy = [entry['metrics']['val_accuracy'] for entry in metrics['validation']['epochs']]

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_accuracy, label='Training Accuracy', marker='o')
    plt.plot(epochs, val_accuracy, label='Validation Accuracy', marker='o')
    plt.title(f'Training and Validation Accuracy (Sequence Length: {sequence_length})')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    output_path = os.path.join(output_dir, f'accuracy_seq{sequence_length}.png')
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"Saved accuracy plot to {output_path}")

def plot_validation_metrics(metrics, sequence_length, output_dir):
    """Plot validation metrics (F1, Precision, Recall, AUC) over epochs."""
    epochs = [entry['epoch'] for entry in metrics['validation']['epochs']]
    f1_macro = [entry['metrics']['f1_macro'] for entry in metrics['validation']['epochs']]
    precision_macro = [entry['metrics']['precision_macro'] for entry in metrics['validation']['epochs']]
    recall_macro = [entry['metrics']['recall_macro'] for entry in metrics['validation']['epochs']]
    auc = [entry['metrics']['auc'] for entry in metrics['validation']['epochs']]

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, f1_macro, label='F1 Macro', marker='o')
    plt.plot(epochs, precision_macro, label='Precision Macro', marker='o')
    plt.plot(epochs, recall_macro, label='Recall Macro', marker='o')
    plt.plot(epochs, auc, label='AUC', marker='o')
    plt.title(f'Validation Metrics (Sequence Length: {sequence_length})')
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(True)
    output_path = os.path.join(output_dir, f'validation_metrics_seq{sequence_length}.png')
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"Saved validation metrics plot to {output_path}")

def plot_confusion_matrix(metrics, sequence_length, output_dir, split='test'):
    """Plot confusion matrix for the specified split (validation or test)."""
    gestures = metrics['gestures']
    if split == 'validation':
        cm = np.array(metrics['validation']['epochs'][-1]['metrics']['confusion_matrix'])
        title = f'Validation Confusion Matrix (Last Epoch, Sequence Length: {sequence_length})'
    else:
        cm = np.array(metrics['test']['metrics']['confusion_matrix'])
        title = f'Test Confusion Matrix (Sequence Length: {sequence_length})'

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=gestures, yticklabels=gestures)
    plt.title(title)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    output_path = os.path.join(output_dir, f'confusion_matrix_seq{sequence_length}_{split}.png')
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"Saved {split} confusion matrix plot to {output_path}")

def plot_roc_curve(metrics, sequence_length, output_dir):
    """Plot ROC curve for the test set."""
    y_true = np.array(metrics['test']['metrics']['y_true'])
    y_pred = np.array(metrics['test']['metrics']['y_pred'])
    gestures = metrics['gestures']
    n_classes = len(gestures)

    plt.figure(figsize=(10, 8))
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_true[:, i], y_pred[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'{gestures[i]} (AUC = {roc_auc:.2f})')

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'Test ROC Curve (Sequence Length: {sequence_length})')
    plt.legend(loc='lower right')
    plt.grid(True)
    output_path = os.path.join(output_dir, f'roc_curve_seq{sequence_length}.png')
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"Saved ROC curve plot to {output_path}")

def plot_combined_metrics(metrics, sequence_length, output_dir):
    """Plot combined training and validation metrics in subplots."""
    epochs = [entry['epoch'] for entry in metrics['training']['epochs']]
    train_loss = [entry['metrics']['loss'] for entry in metrics['training']['epochs']]
    val_loss = [entry['metrics']['val_loss'] for entry in metrics['validation']['epochs']]
    train_accuracy = [entry['metrics']['accuracy'] for entry in metrics['training']['epochs']]
    val_accuracy = [entry['metrics']['val_accuracy'] for entry in metrics['validation']['epochs']]
    f1_macro = [entry['metrics']['f1_macro'] for entry in metrics['validation']['epochs']]
    precision_macro = [entry['metrics']['precision_macro'] for entry in metrics['validation']['epochs']]
    recall_macro = [entry['metrics']['recall_macro'] for entry in metrics['validation']['epochs']]
    auc = [entry['metrics']['auc'] for entry in metrics['validation']['epochs']]

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 12))

    # Loss
    ax1.plot(epochs, train_loss, label='Training Loss', marker='o')
    ax1.plot(epochs, val_loss, label='Validation Loss', marker='o')
    ax1.set_title(f'Loss (Sequence Length: {sequence_length})')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)

    # Accuracy
    ax2.plot(epochs, train_accuracy, label='Training Accuracy', marker='o')
    ax2.plot(epochs, val_accuracy, label='Validation Accuracy', marker='o')
    ax2.set_title(f'Accuracy (Sequence Length: {sequence_length})')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True)

    # Validation Metrics
    ax3.plot(epochs, f1_macro, label='F1 Macro', marker='o')
    ax3.plot(epochs, precision_macro, label='Precision Macro', marker='o')
    ax3.plot(epochs, recall_macro, label='Recall Macro', marker='o')
    ax3.plot(epochs, auc, label='AUC', marker='o')
    ax3.set_title(f'Validation Metrics (Sequence Length: {sequence_length})')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Score')
    ax3.legend()
    ax3.grid(True)

    plt.tight_layout()
    output_path = os.path.join(output_dir, f'combined_metrics_seq{sequence_length}.png')
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"Saved combined metrics plot to {output_path}")

def main():
    sequence_length = 10  # Adjust if needed for other sequence lengths
    metrics_file = f'metric/metrics_seq{sequence_length}.json'
    output_dir = 'plots'
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading metrics from {metrics_file}...")
    metrics = load_metrics(metrics_file)

    print("Generating plots...")
    plot_loss(metrics, sequence_length, output_dir)
    plot_accuracy(metrics, sequence_length, output_dir)
    plot_validation_metrics(metrics, sequence_length, output_dir)
    plot_confusion_matrix(metrics, sequence_length, output_dir, split='validation')
    plot_confusion_matrix(metrics, sequence_length, output_dir, split='test')
    plot_roc_curve(metrics, sequence_length, output_dir)
    plot_combined_metrics(metrics, sequence_length, output_dir)
    print("All plots generated successfully.")

if __name__ == "__main__":
    main()
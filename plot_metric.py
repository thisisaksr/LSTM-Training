import json
import os
import matplotlib.pyplot as plt
from glob import glob

def plot_metrics(metric_dir="metric"):
    os.makedirs(metric_dir, exist_ok=True)
    metric_files = glob(os.path.join(metric_dir, "metrics_seq*.json"))
    
    for metric_file in metric_files:
        seq_length = metric_file.split("metrics_seq")[1].split(".json")[0]
        with open(metric_file, "r") as f:
            metrics = json.load(f)
        
        # Plot Training and Validation Loss
        plt.figure(figsize=(10, 6))
        if "training" in metrics and "loss" in metrics["training"]:
            plt.plot(metrics["training"]["loss"], label="Training Loss")
        if "validation" in metrics and "val_loss" in metrics["validation"]:
            plt.plot(metrics["validation"]["val_loss"], label="Validation Loss")
        plt.title(f"Loss vs Epochs (Sequence Length {seq_length})")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(metric_dir, f"loss_seq{seq_length}.png"))
        plt.close()

        # Plot Training and Validation Accuracy
        plt.figure(figsize=(10, 6))
        if "training" in metrics and "accuracy" in metrics["training"]:
            plt.plot(metrics["training"]["accuracy"], label="Training Accuracy")
        if "validation" in metrics and "val_accuracy" in metrics["validation"]:
            plt.plot(metrics["validation"]["val_accuracy"], label="Validation Accuracy")
        plt.title(f"Accuracy vs Epochs (Sequence Length {seq_length})")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(metric_dir, f"accuracy_seq{seq_length}.png"))
        plt.close()

        # Plot Validation F1 Macro Score
        plt.figure(figsize=(10, 6))
        if "validation" in metrics and "val_f1_macro" in metrics["validation"]:
            plt.plot(metrics["validation"]["val_f1_macro"], label="Validation F1 Macro")
        plt.title(f"F1 Macro Score vs Epochs (Sequence Length {seq_length})")
        plt.xlabel("Epoch")
        plt.ylabel("F1 Macro Score")
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(metric_dir, f"f1_macro_seq{seq_length}.png"))
        plt.close()

        print(f"Generated plots for sequence length {seq_length} in {metric_dir}")

if __name__ == "__main__":
    plot_metrics()
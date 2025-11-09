import re
import matplotlib.pyplot as plt
import os

def parse_output_file(filename):
    """Parse output file and extract train/test losses and accuracies."""
    train_losses = []
    test_losses = []
    train_accuracies = []
    test_accuracies = []

    with open(filename, 'r') as f:
        lines = f.readlines()

    for line in lines:
        if line.startswith('Train set:'):
            # Extract loss and accuracy from train line using reGex
            match = re.search(r'Average loss: ([\d.]+), Accuracy: (\d+)/(\d+) \((\d+)%\)', line)
            if match:
                # Groups 2 and 3 are raw numbers
                train_losses.append(float(match.group(1)))
                train_accuracies.append(float(match.group(4)))

        elif line.startswith('Test set:'):
            # Extract loss and accuracy from test line using reGex
            match = re.search(r'Average loss: ([\d.]+), Accuracy: (\d+)/(\d+) \((\d+)%\)', line)
            if match:
                test_losses.append(float(match.group(1)))
                test_accuracies.append(float(match.group(4)))

    return train_losses, test_losses, train_accuracies, test_accuracies

def plot_metrics(train_losses, test_losses, train_accuracies, test_accuracies, mode):
    """Create combined plot with loss and accuracy."""
    epochs = range(1, len(train_losses) + 1)

    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # Plot loss
    ax1.plot(epochs, train_losses, label='Train Loss', marker='o', markersize=3)
    ax1.plot(epochs, test_losses, label='Test Loss', marker='s', markersize=3)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title(f'Loss per Epoch (Step {mode})')
    ax1.legend()

    # Plot accuracy
    ax2.plot(epochs, train_accuracies, label='Train Accuracy', marker='o', markersize=3)
    ax2.plot(epochs, test_accuracies, label='Test Accuracy', marker='s', markersize=3)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title(f'Accuracy per Epoch (Step {mode})')
    ax2.legend()

    # Create plots directory if doesn't exist
    os.makedirs('plots', exist_ok=True)

    # Save figure
    plt.savefig(f'plots/metrics_step_{mode}.png', dpi=100)
    plt.close()
    print(f"Saved plots/metrics_step_{mode}.png")

if __name__ == '__main__':
    for step in range(1, 6):
        filename = f'output_step_{step}.txt'
        if os.path.exists(filename):
            train_losses, test_losses, train_accuracies, test_accuracies = parse_output_file(filename)
            if train_losses:
                plot_metrics(train_losses, test_losses, train_accuracies, test_accuracies, step)
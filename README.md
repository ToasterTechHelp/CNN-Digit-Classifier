# CNN Digit Classifier
This project trains and tests a CNN digit classifier, developed as part of CAP 5415 – Computer Vision (Programming Assignment 2).

## Overview

This repo contains my solution for CAP 5415 Programming Assignment 2. The goal is to implement and compare five progressively richer convolutional neural network configurations for MNIST digit classification using PyTorch. The progression follows the assignment brief:

1. **Step 1** – Single 100-neuron fully connected hidden layer with sigmoid activation, trained for 60 epochs using SGD (lr 0.1, batch size 10, no regularization).
2. **Step 2** – Add two convolution + pooling blocks (40 kernels, 5×5 kernels, stride 1, 2×2 pooling) ahead of the FC layer, keep sigmoid activations and original training hyperparameters.
3. **Step 3** – Reuse the Step 2 topology but switch activations to ReLU and reduce the learning rate to 0.03.
4. **Step 4** – Add a second fully connected 100-neuron layer on top of Step 3’s network; keep the Step 3 hyperparameters.
5. **Step 5** – Expand both FC layers to 1000 neurons, introduce Dropout(p=0.5) for regularization, and train for 40 epochs.

Each training run is triggered through `train_evaluate_CNN.py` by passing the `--mode` flag (1‒5) and the trace is saved to `output.txt` as required.

## Project Layout

- `src/pa2/ConvNet.py` – Model definitions for the five assignment modes.
- `src/pa2/train_evaluate_CNN.py` – Training/evaluation loop, data loading, CLI flags.
- `src/pa2/plot_from_output.py` – Utility to visualize the logged metrics.

## Running With Poetry

1. Ensure Poetry is installed (`pipx install poetry` or per Poetry docs).
2. Install dependencies: `poetry install` (uses `pyproject.toml` to pull `torch`, `torchvision`, `matplotlib`, etc., via the lock file).
3. Select a step:
   ```bash
   poetry run python -m src.pa2.train_evaluate_CNN --mode 3
   ```
   Adjust CLI flags such as `--learning_rate`, `--num_epochs`, or `--batch_size` as needed. Generated logs/plots land under `src/pa2/output_step_*.txt` and `src/pa2/plots/`.

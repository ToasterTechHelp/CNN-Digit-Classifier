import time
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvNet(nn.Module):
    def __init__(self, mode):
        super(ConvNet, self).__init__()

        # Define various layers here, such as in the tutorial example
        # Layers for step 1
        self.fc1 = nn.Linear(28 * 28, 100)
        self.fc2 = nn.Linear(100, 10)

        # Layers for step 2 and 3
        self.conv1 = nn.Conv2d(1, 40, kernel_size=5, stride=1)
        self.conv2 = nn.Conv2d(40, 40, kernel_size=5, stride=1)
        self.fc3 = nn.Linear(640, 10)

        # Layers for step 4
        self.fc4 = nn.Linear(640, 100)
        self.fc5 = nn.Linear(100, 10)

        # Layers for step 5
        self.fc6 = nn.Linear(640, 1000)
        self.fc7 = nn.Linear(1000, 10)
        self.dropout = nn.Dropout(p=0.5)

        self.sigmoid = nn.Sigmoid()
        self.relu = nn.ReLU()

        # This will select the forward pass function based on mode for the ConvNet.
        # Based on the question, you have 5 modes available for step 1 to 5.
        # During creation of each ConvNet model, you will assign one of the valid mode.
        # This will fix the forward function (and the network graph) for the entire training/testing
        if mode == 1:
            self.forward = self.model_1
        elif mode == 2:
            self.forward = self.model_2
        elif mode == 3:
            self.forward = self.model_3
        elif mode == 4:
            self.forward = self.model_4
        elif mode == 5:
            self.forward = self.model_5
        else:
            print("Invalid mode ", mode, "selected. Select between 1-5")
            exit(0)

    # Baseline model. step 1
    def model_1(self, X):
        # ======================================================================
        # One fully connected layer.
        #
        # ----------------- YOUR CODE HERE ----------------------

        X = X.view(-1, 28 * 28)

        X = self.fc1(X)
        X = self.sigmoid(X)
        X = self.fc2(X)

        return X

    # Use two convolutional layers.
    def model_2(self, X):
        # ======================================================================
        # Two convolutional layers + one fully connnected layer.
        #
        # ----------------- YOUR CODE HERE ----------------------
        X = F.max_pool2d(self.sigmoid(self.conv1(X)), 2)
        X = F.max_pool2d(self.sigmoid(self.conv2(X)), 2)

        X = X.view(-1, self.num_flat_features(X))

        X = self.fc3(X)

        return X

    # Replace sigmoid with ReLU.
    def model_3(self, X):
        # ======================================================================
        # Two convolutional layers + one fully connected layer, with ReLU.
        #
        # ----------------- YOUR CODE HERE ----------------------
        X = F.max_pool2d(self.relu(self.conv1(X)), 2)
        X = F.max_pool2d(self.relu(self.conv2(X)), 2)

        X = X.view(-1, self.num_flat_features(X))

        X = self.fc3(X)

        return X

    # Add one extra fully connected layer.
    def model_4(self, X):
        # ======================================================================
        # Two convolutional layers + two fully connected layers, with ReLU.
        #
        # ----------------- YOUR CODE HERE ----------------------
        X = F.max_pool2d(self.relu(self.conv1(X)), 2)
        X = F.max_pool2d(self.relu(self.conv2(X)), 2)

        X = X.view(-1, self.num_flat_features(X))

        X = self.fc4(X)
        X = self.relu(X)
        X = self.fc5(X)

        return X

    # Use Dropout now.
    def model_5(self, X):
        # ======================================================================
        # Two convolutional layers + two fully connected layers, with ReLU.
        # and  + Dropout.
        #
        # ----------------- YOUR CODE HERE ----------------------
        X = F.max_pool2d(self.relu(self.conv1(X)), 2)
        X = F.max_pool2d(self.relu(self.conv2(X)), 2)

        X = X.view(-1, self.num_flat_features(X))

        X = self.fc6(X)
        X = self.relu(X)
        X = self.dropout(X)
        X = self.fc7(X)

        return X

    def num_flat_features(self, x):
        size = x.size()[1:]
        num_features = 1
        for s in size:
            num_features *= s
        return num_features

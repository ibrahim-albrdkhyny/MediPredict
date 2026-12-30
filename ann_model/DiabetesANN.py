import torch
import torch.nn as nn

class DiabetesANN(nn.Module):

    def __init__(self):
        super(DiabetesANN, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(8, 1)
        )

    def forward(self, x):
        return self.network(x)
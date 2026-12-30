"""Train and save the MediPredict ANN using project-root paths."""
import copy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset
import torch.nn as nn

from ann_model.DiabetesANN import DiabetesANN

DATA_PATH = ROOT / "preprocessing" / "saved" / "processed_data.npz"
WEIGHTS_PATH = ROOT / "model_training" / "diabetes_model.pth"
SEED = 42
torch.manual_seed(SEED)


def train_model(epochs: int = 500, learning_rate: float = 0.001,batch_size: int=32) -> tuple[DiabetesANN, list[float], list[float]]:
    data = np.load(DATA_PATH)
    x_train = torch.tensor(data["X_train_smote"], dtype=torch.float32)
    y_train = torch.tensor(data["y_train_smote"], dtype=torch.float32).reshape(-1, 1)
    x_val = torch.tensor(data["X_val"], dtype=torch.float32)
    y_val = torch.tensor(data["y_val"], dtype=torch.float32).reshape(-1, 1)

    train_dataset=TensorDataset(x_train,y_train)
    train_loader=DataLoader(dataset=train_dataset,batch_size=batch_size,shuffle=True)
    val_dataset=TensorDataset(x_val,y_val)
    val_loader=DataLoader(dataset=val_dataset,batch_size=batch_size,shuffle=False)

    model = DiabetesANN()
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-3)
    train_history, val_history = [], []
    best_val_loss = float("inf")
    best_epoch = 0
    counter = 0
    patience=20
    best_weights=None

    for i in range(epochs):
        print('#'*20 + f"Training for Epoch {i+1}" + '#'*20)
        runing_loss = 0.0
        model.train()
        for batch_x,batch_y in train_loader:
            output = model(batch_x)
            loss = criterion(output, batch_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            runing_loss+=loss.item()*len(batch_x)

        train_history.append(float(runing_loss/len(train_dataset)))
        print(f"Training loss: {train_history[-1]}" + " # " + "start validation")

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for batc_x_v,batch_y_v in val_loader:
                val_output=model(batc_x_v)
                val_loss_sum+=criterion(val_output,batch_y_v).item()*len(batc_x_v)
        val_loss = val_loss_sum/len(val_dataset)
        val_history.append(float(val_loss))

        print(f"Validation loss: {val_loss}")

        if val_loss<best_val_loss:
            best_val_loss=val_loss
            best_epoch=i+1
            best_weights=copy.deepcopy(model.state_dict())
            counter=0
        else:
            counter+=1
            if counter>=patience:
                print("Early stopping triggered at epoch ", i+1)
                break
    if best_weights is not None:
        model.load_state_dict(best_weights)
        print(f"Loaded best model weights from epoch {best_epoch}")
    print("#"*20 + f"Training completed at epoch {best_epoch} with validation loss {best_val_loss}" + "#"*20)
    WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), WEIGHTS_PATH)
    return model, train_history, val_history


if __name__ == "__main__":
    train_model()
    print(f"Training completed. Model saved to {WEIGHTS_PATH}")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import os
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(7560,1024),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(1024,512),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(512,256),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(256,128),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(128,11)
        )

    def forward(self, x):
        return self.model(x)
    

data = np.load("hog_features.npz")

x_test = data["x_test"]
y_test = data["y_test"]

x_test = torch.tensor(x_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.long)

test_dataset = TensorDataset(x_test, y_test)

test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

# Load the trained model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MLP().to(device)
model.load_state_dict(torch.load("best_model.pth"))
model.eval()

# Evaluate the model on the test set

criterion = nn.CrossEntropyLoss()
test_loss = 0.0
test_correct = 0
test_total = 0

all_predictions = []
all_labels = []

with torch.no_grad():
    for x_batch, y_batch in test_loader:
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)

        outputs = model(x_batch)
        loss = criterion(outputs, y_batch)

        test_loss += loss.item() * x_batch.size(0)
        _, predicted = torch.max(outputs.data, 1)
        test_total += y_batch.size(0)
        test_correct += (predicted == y_batch).sum().item()

        all_predictions.extend(predicted.cpu().numpy())
        all_labels.extend(y_batch.cpu().numpy())

test_loss /= test_total
test_accuracy = test_correct / test_total

print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}")

# confusion matrix
class_names = os.listdir(os.path.join("data_10_class", "test")) + ["background"]


cm = confusion_matrix(all_labels, all_predictions)

plt.figure(figsize=(10, 8))
plt.imshow(cm, cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.colorbar()
plt.xticks(ticks=np.arange(len(class_names)), labels=class_names, rotation=45)
plt.yticks(ticks=np.arange(len(class_names)), labels=class_names)

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i, j], ha="center", va="center", color="red")
        
plt.savefig("confusion_matrix.png")

#classification report

report = classification_report(all_labels, all_predictions, target_names=class_names)
print("Classification Report:")
print(report)
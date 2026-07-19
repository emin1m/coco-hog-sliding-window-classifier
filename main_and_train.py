# Read the input files 
# 10 class from coco dataset

import os
import json

import cv2
import numpy as np


dataset_path = "data_10_class"

splits = ["train", "val", "test"]

iou_threshold = 0.1

def calculate_iou(box1,box2):
    x1,y1,w1,h1 = box1
    x2,y2,w2,h2 = box2

    box1_x2 = x1 + w1
    box1_y2 = y1 + h1

    box2_x2 = x2 + w2
    box2_y2 = y2 + h2

    inter_x1 = max(x1,x2)
    inter_y1 = max(y1,y2)
    inter_x2 = min(box1_x2,box2_x2)
    inter_y2 = min(box1_y2,box2_y2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)

    intersection = inter_w * inter_h

    box1_area = w1 * h1
    box2_area = w2 * h2

    union = box1_area + box2_area - intersection
    
    if union == 0:
        return 0
    
    return intersection / union

# HOG Description parameters
class_names = os.listdir(os.path.join(dataset_path, "train")) + ["background"]
class_to_index = {class_name: index for index, class_name in enumerate(class_names)}

x_train,y_train,x_val,y_val,x_test,y_test = [],[],[],[],[],[] 

for split in splits:
    split_path = os.path.join(dataset_path, split)

    classes = os.listdir(split_path)

    for class_name in classes:
        class_path = os.path.join(split_path,class_name)
        image_path = os.path.join(class_path,"images")
        annotation_path = os.path.join(class_path,"annotations.json")

        with open(annotation_path, "r") as f:
            annotation_data = json.load(f)
        
        images = annotation_data["images"]
        annotations = annotation_data["annotations"]

        for image in images:
            file_name = image["file_name"]
            image_id = image["id"]

            width = image["width"]
            height = image["height"]

            image = os.path.join(image_path, file_name)

            image = cv2.imread(image)

            gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) # Convert the image to grayscale

            resized_image = cv2.resize(gray_image, (256, 256)) # Resize the image to 256x256

            scale_x = 256/width
            scale_y = 256/height

            resized_bbox = [] # Resize the bounding boxes according to the new size yani 256x256

            for annotation in annotations:
                if annotation["image_id"] == image_id:
                    bbox = annotation["bbox"]
                    x, y, w, h = bbox

                    new_x = int(x * scale_x)
                    new_y = int(y * scale_y)
                    new_w = int(w * scale_x)
                    new_h = int(h * scale_y)

                    resized_bbox.append([new_x, new_y, new_w, new_h])
            
            # Slide part, create 9 windows from each image, each windows is 128x128 stride is 64 

            window_size = 128
            stride = 64

            windows = []
            window_boxes = []

            for y in range(0,256 - window_size +1, stride):
                for x in range(0,256 - window_size +1, stride):
                    window = resized_image[y:y+window_size, x:x+window_size]
                    windows.append(window)

                    window_box = [x,y,window_size,window_size]
                    window_boxes.append(window_box)
        

            # We need to calculate IOU and assing label to each window, if IOU > X then label is 1 else 0 we need to pick X carefully,

            labeled_windows = []
            labeled_window_boxes = []
            window_labels = []

            for i in range(len(windows)):
                window = windows[i]
                window_box = window_boxes[i]

                matched_objects = []

                for bbox in resized_bbox:
                    iou = calculate_iou(window_box, bbox)

                    if iou >= iou_threshold:
                        matched_objects.append(bbox)
                
                if len(matched_objects) == 0:
                    label = "background"
                
                elif len(matched_objects) == 1:
                    label = class_name
                else:
                    continue

                labeled_windows.append(window)
                labeled_window_boxes.append(window_box)
                window_labels.append(label)
            


            # Extract HOG Features
            # Each window is 128x128 is divided into two 64x128 parts
            # Total 7560 
            hog = cv2.HOGDescriptor(_winSize=(64,128),_blockSize=(16,16),_blockStride=(8,8),_cellSize=(8,8),_nbins=9)

            for i in range(len(labeled_windows)):
                window = labeled_windows[i]
                label = window_labels[i]

                left_part = window[:, 0:64]
                right_part = window[:, 64:128]

                left_hog = hog.compute(left_part)
                right_hog = hog.compute(right_part)

                feature = np.concatenate((left_hog, right_hog), axis=0) # to sum up the features of both parts
                feature = feature.flatten()

                label_index = class_to_index[label]

                if split == "train":
                    x_train.append(feature)
                    y_train.append(label_index)
                elif split == "val":
                    x_val.append(feature)
                    y_val.append(label_index)
                elif split == "test":
                    x_test.append(feature)
                    y_test.append(label_index)


x_train = np.array(x_train)
y_train = np.array(y_train)
x_val = np.array(x_val)
y_val = np.array(y_val)
x_test = np.array(x_test)
y_test = np.array(y_test)

print("x_train shape:", x_train.shape)
print("y_train shape:", y_train.shape)

np.savez("hog_features.npz", x_train=x_train, y_train=y_train, x_val=x_val, y_val=y_val, x_test=x_test, y_test=y_test)
print("HOG features saved to hog_features.npz")


import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
import os
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt


data = np.load("hog_features.npz")

x_train = data["x_train"]
y_train = data["y_train"]

x_val = data["x_val"]
y_val = data["y_val"]

x_test = data["x_test"]
y_test = data["y_test"]

#convert arrays to tensors

x_train_tensor = torch.tensor(x_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.long) # cross entropy loss expects as long type  

x_val_tensor = torch.tensor(x_val, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val, dtype=torch.long)

x_test_tensor = torch.tensor(x_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)


# Create dataloaders

batch_size = 64

train_dataset = TensorDataset(x_train_tensor, y_train_tensor)
val_dataset = TensorDataset(x_val_tensor, y_val_tensor)
test_dataset = TensorDataset(x_test_tensor, y_test_tensor)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


import torch.nn as nn

class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(7560,256),
            nn.BatchNorm1d(256),
            nn.ReLU(),


            nn.Linear(256,128),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.Linear(128,11)

         
        )


    def forward(self, x):
        return self.model(x)
    

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = MLP().to(device)
num_classes = 11
class_counts = torch.bincount(y_train_tensor)
class_Weights = 1.0 / class_counts.float()
class_Weights = class_Weights / class_Weights.sum() * num_classes
criterion = nn.CrossEntropyLoss(weight=class_Weights.to(device))
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

print("Training on device:", device)

num_epochs = 50

early_stopping_patience = 5
best_val_loss = float('inf')
eary_stopping_counter = 0

train_losses = []
val_losses = []

train_accuracies = []
val_accuracies = []

for epoch in range(num_epochs):
    model.train()

    train_loss = 0.0
    train_correct = 0
    train_total = 0

    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * X_batch.size(0)

        _, predicted = torch.max(outputs, 1)
        train_total += y_batch.size(0)
        train_correct += (predicted == y_batch).sum().item()

    train_loss /= len(train_loader.dataset)
    train_accuracy = 100 * train_correct / train_total


    # Validation part

    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)

            val_loss += loss.item() * X_batch.size(0)

            _, predicted = torch.max(outputs, 1)
            val_total += y_batch.size(0)
            val_correct += (predicted == y_batch).sum().item()

    val_loss /= len(val_loader.dataset)
    val_accuracy = 100 * val_correct / val_total
    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accuracies.append(train_accuracy)
    val_accuracies.append(val_accuracy)
    
    print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss:.4f}, Train Accuracy: {train_accuracy:.2f}%, Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.2f}%")

    # Early stopping
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        eary_stopping_counter = 0
        torch.save(model.state_dict(), "best_model.pth")
    else:
        eary_stopping_counter += 1
        if eary_stopping_counter >= early_stopping_patience:
            print("Early stopping triggered.")
            break



print("Training completed. Best model saved as 'best_model.pth'. Testing the model on the test set...")

epochs = range(1, len(train_losses) + 1)
plt.figure()
plt.plot(epochs, train_losses, label='Train Loss')
plt.plot(epochs, val_losses, label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training and Validation Loss')
plt.legend()
plt.grid()
plt.savefig("loss_plot.png")

plt.figure()
plt.plot(epochs, train_accuracies, label='Train Accuracy')
plt.plot(epochs, val_accuracies, label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Training and Validation Accuracy')
plt.legend()
plt.grid()
plt.savefig("accuracy_plot.png")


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

        

        



                    

# Read the input files 
# 10 class from coco dataset

import os
import json

import cv2
import numpy as np


dataset_path = "data_10_class"

splits = ["train", "val", "test"]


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
            iou_threshold = 0.1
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




        

        



                    

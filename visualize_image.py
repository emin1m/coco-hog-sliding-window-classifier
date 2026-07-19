import os
import cv2
import numpy as np
import torch.nn as nn
import torch    

dataset_path = "data_10_class"
feature_path = "hog_features.npz"
model_path = "best_model.pth"

image_path =  "data_10_class/test/airplane/images/000000075466.jpg"


output_path = "test_visualization.jpg"

class_names = ['airplane','bus','cat','dining_table','giraffe','motorcycle','person','pizza','train','truck','background']

background_index = class_names.index("background")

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

model.load_state_dict(torch.load(model_path,map_location=device))

model.eval()

hog = cv2.HOGDescriptor(_winSize=(64,128),_blockSize=(16,16),_blockStride=(8,8),_cellSize=(8,8),_nbins=9)

original_image = cv2.imread(image_path)

display_image = cv2.resize(original_image,(256,256))

gray_image = cv2.cvtColor(original_image,cv2.COLOR_BGR2GRAY)

resized_image = cv2.resize(gray_image,(256,256))

# Create 9 windows and predict 

window_size = 128
stride = 64

threshold = 0.3

for y in range(0,256 - window_size +1, stride):
    for x in range(0,256- window_size +1, stride):

        window = resized_image[y:y + window_size,x:x+window_size]

        left_part = window[:,0:64]
        right_part = window[:,64:128]

        left_hog= hog.compute(left_part)
        right_part= hog.compute(right_part)

        feature = np.concatenate((left_hog,right_part),axis=0)

        feature = feature.flatten().astype(np.float32)

        feature_tensor = torch.tensor(feature,dtype=torch.float32)

        feature_tensor = feature_tensor.unsqueeze(0)

        feature_tensor = feature_tensor.to(device)


        with torch.no_grad():
            output = model(feature_tensor)
            probabilities = torch.softmax(output,dim=1)
            confidence, predicted_index = torch.max(probabilities,1)
        
        predicted_index = predicted_index.item()
        confidence = confidence.item()

        predicted_class = class_names[predicted_index]

        if predicted_index != background_index and confidence > threshold:
            cv2.rectangle(display_image,
                          (x,y),
                          (x+window_size,y+window_size),(0,255,0),2)

            text = predicted_class + " " + str(round(confidence,2))

            cv2.putText(display_image,text,(x,y+18),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,0),2)

            print("Detected:",predicted_class,"Confidence:",round(confidence,4),"Box:",[x,y,window_size,window_size])


cv2.imwrite(output_path,display_image)

print("Saved")
from src.utils import plot_accuracy_loss
from src.engine import predict
from pathlib import Path
from PIL import Image
from torchvision import transforms
from src.model import SimpleBinaryClassifier, vgg16_transfer_learning

import numpy as np 
import cv2
import torch

if __name__ == '__main__':
    
    BASE_PATH = Path('./')
    TEST_DATA_DIRECTORY = BASE_PATH / 'data/test_set/test_set/cats'    
    FILES = list(TEST_DATA_DIRECTORY.glob('*.jpg'))    
    IMAGE = FILES[810]
    
    # Create transforms
    data_transform = transforms.Compose([
        # Resize the images to 224x224
        transforms.Resize(size=(224, 224)),
        # Turn the image into a torch.Tensor
        transforms.ToTensor(), # this also converts all pixel values from 0 to 255 to be between 0.0 and 1.0 
        # Normalize
        transforms.Normalize(mean = [0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])
        ])
    
    # SBC = SimpleBinaryClassifier()
    SBC = vgg16_transfer_learning()
    state_dict = torch.load(BASE_PATH / 'models/imclfv2-0.pth')
    SBC.load_state_dict(state_dict)
    
    class_dict = {0: 'Cat', 1: 'Dog'}
    im, label = predict(SBC, IMAGE, data_transform, class_dict, True)
    
    
    # data = np.load('imclfv1-0-metrics.npz')
    # plot_accuracy_loss(data['train_acc'], data['test_acc'], 'Accuracy')
    # plot_accuracy_loss(data['train_loss'], data['test_loss'], 'Loss')

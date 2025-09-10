import torch.nn as nn
from torchinfo import summary
from torchvision import models

class SimpleBinaryClassifier(nn.Module):
    '''
    Performs binary classification using convolutional layers
    '''
    def __init__(self):
        super(SimpleBinaryClassifier, self).__init__()
        # starting with image size 3, 224, 224 (C, H, W)
        self.conv1 = nn.Sequential(
            nn.Conv2d(
                in_channels=3,
                out_channels=8,
                kernel_size=3,
                stride=1,
                padding=1
            ), # (8, 224, 224) <---- (w_in + 2*padding - dilation*(kernel_size - 1) - 1) / stride + 1 = (224 + 2 - 3)/1 + 1 = 224
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),  #(8, 112, 112) <----
            nn.Dropout()
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(
                in_channels=8,
                out_channels=16,
                kernel_size=3,
                stride=1,
                padding=1
            ), # (16, 112, 112) <--- (112 + 4 - 5)/1 + 1 = 112
            nn.ReLU(),            
            nn.MaxPool2d(kernel_size=2), # (16, 56, 56)
            nn.Dropout(0.5)
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(
                in_channels=16,
                out_channels=32,
                kernel_size=3,
                stride=1,
                padding=1
            ), # (32, 56, 56) <--- (56 + 4 - 5)/1 + 1 = 56
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2), # (32, 28, 28)
            nn.Dropout(0.5)
        )
        
        self.fc1 = nn.Sequential(nn.Linear(32*28*28, 1), # binary classifier ----> 1 output
                                 nn.Sigmoid()
        )
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        # flatten the output of conv2 to (batch_size, C*H*W=64*28*28)
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        return x
    
def vgg16_transfer_learning():
    # Get VGG16 model from torchvision models
    model = models.vgg16(pretrained=True)
    # Freeze model parameters
    for params in model.parameters():
        params.requires_grad = False
    # Update average pooling and classifier block
    model.avgpool = nn.AdaptiveAvgPool2d(output_size=(1,1))
    model.classifier = nn.Sequential(nn.Flatten(),
                                    nn.Linear(512, 128),
                                    nn.ReLU(),
                                    nn.Dropout(0.2),
                                    nn.Linear(128, 1),
                                    nn.Sigmoid()) # as we are solving a binary classification (cats & dogs)
    return model
    
    
if __name__ == '__main__':
    # model = SimpleBinaryClassifier()
    model = vgg16_transfer_learning()
    print(summary(model, (1, 3, 224, 224)))
        
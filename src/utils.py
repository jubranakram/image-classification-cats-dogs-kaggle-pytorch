import torch
import matplotlib.pyplot as plt
from pathlib import Path

def save_model(model: torch.nn.Module, model_name: str, BASE_PATH: Path = Path('./')):
    '''
    Saves PyTorch model to models directory
    
    Inputs:
    
    model:      model to save
    model_name: model filename
    BASE_PATH:  directory where models subdirectory resides
    '''
    
    assert model_name.endswith(".pth") or model_name.endswith(".pt"), "model_name should end with '.pt' or '.pth'"
    model_save_to = BASE_PATH / f'models/{model_name}'
    
    # save the model's state_dict()
    torch.save(model.state_dict(), model_save_to)
    print('Model saved successfully')
    
def plot_accuracy_loss(train_data, valid_data, title):
    '''
    Plots epochs versus accuracy/loss
    '''
    
    training_data, validation_data = len(train_data), len(valid_data)
    print(training_data)
    num_epochs = training_data
    if num_epochs == 0:
        num_epochs = validation_data
        if num_epochs == 0:
            return
    epochs = list(range(num_epochs))
    if training_data:
        plt.plot(epochs, train_data, '-sk', markerfacecolor='g', alpha=0.3, label='Training')
    if validation_data:
        plt.plot(epochs, valid_data, '-sk', markerfacecolor='b', alpha=0.3, label='Validation')
    plt.legend()
    plt.grid()
    plt.xlabel('Epochs')
    plt.ylabel(title)
    plt.show()
    
def plot_inference(image, label):
    plt.imshow(image)
    plt.xticks([])
    plt.yticks([])
    plt.title(f'Prediction: {label.capitalize()}')
    plt.show()
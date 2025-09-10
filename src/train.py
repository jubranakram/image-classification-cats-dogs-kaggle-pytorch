import torch 
import data_setup, engine, model, utils 

import argparse
import numpy as np

from torchvision import transforms
from pathlib import Path



torch.manual_seed(42)


if __name__ == '__main__':
    
    # Create the parser
    parser = argparse.ArgumentParser(description='Input Parameters')

    # Add arguments
    parser.add_argument('--batch_size', type=int, help='Batch Size')
    parser.add_argument('--learning_rate', type=float, help='Learning Rate')
    parser.add_argument('--num_epochs', type=int, help='Number of Epochs')
    parser.add_argument('--train_dir', type=str, help='Train Directory')
    parser.add_argument('--test_dir', type=str, help='Test Directory')
    parser.add_argument('--model_name', type=str, help='Model filename')
    parser.add_argument('--verbose', action='store_true', help='Output verbosity')

    # Parse the arguments
    args = parser.parse_args()
    # Setup hyperparameters
    NUM_EPOCHS = 20
    BATCH_SIZE = 32    
    LEARNING_RATE = 0.001
    
    if args.num_epochs:
        NUM_EPOCHS = args.num_epochs
        
    if args.batch_size:
        BATCH_SIZE = args.batch_size 
        
    if args.learning_rate:
        LEARNING_RATE = args.learning_rate
        
    BASE_DIRECTORY = Path('./')
    
    DATA_DIRECTORY = BASE_DIRECTORY / 'data'

    # Setup directories
    train_dir = "training_set/training_set"
    test_dir = "test_set/test_set"
    
    if args.train_dir:
        train_dir = args.train_dir
        
    if args.test_dir:
        test_dir = args.test_dir
        
    if args.model_name:
        model_name = args.model_name
    else:
        model_name = '01-trained-model.pth'
        
    save_model_after_epochs = 10
        
    TRAINING_DATA_DIRECTORY = DATA_DIRECTORY / train_dir
    TEST_DATA_DIRECTORY = DATA_DIRECTORY / test_dir

    # Setup target device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f'Training device: {device}')

    # Create transforms
    data_transform = transforms.Compose([
        # Resize the images to 224x224
        transforms.Resize(size=(224, 224)),
        # Turn the image into a torch.Tensor
        transforms.ToTensor(), # this also converts all pixel values from 0 to 255 to be between 0.0 and 1.0 
        # Normalize
        transforms.Normalize(mean = [0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])
        ])

    # Create DataLoaders with help from data_setup.py
    train_dl = data_setup.get_data_loaders(TRAINING_DATA_DIRECTORY, -1, BATCH_SIZE)
    validation_dl = data_setup.get_data_loaders(TEST_DATA_DIRECTORY, 800, BATCH_SIZE)
        
    # Create model with help from model_builder.py
    # SBC = model.SimpleBinaryClassifier().to(device)
    SBC = model.vgg16_transfer_learning().to(device)

    # Set loss and optimizer
    loss_fn = torch.nn.BCELoss()
    optimizer = torch.optim.Adam(SBC.parameters(),
                                lr=LEARNING_RATE, weight_decay=1e-5)

    # Start training with help from engine.py
    accuracy_loss_metrics = engine.train(model=SBC,
                                         train_dataloader=train_dl,
                                         validation_dataloader=validation_dl,
                                         optimizer=optimizer,
                                         loss_fn=loss_fn,                
                                         epochs=NUM_EPOCHS,
                                         save_model_after_epochs=save_model_after_epochs, 
                                         model_name=model_name,
                                         device=device,
                                         BASE_PATH=BASE_DIRECTORY)

    model_metrics_filename = model_name.split('.pth')[0] + '-metrics.npz'
    np.savez(model_metrics_filename, **accuracy_loss_metrics)
    
    utils.plot_accuracy_loss(accuracy_loss_metrics['train_acc'],
                             accuracy_loss_metrics['test_acc'],
                             'Accuracy')
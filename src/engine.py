import torch 
import cv2
import matplotlib.pyplot as plt
from PIL import Image
from tqdm.auto import tqdm
from typing import Dict, List, Tuple 
from pathlib import Path
from src.utils import save_model, plot_inference
from torchvision import transforms

def train_step(model: torch.nn.Module, 
               dataloader: torch.utils.data.DataLoader, 
               loss_fn: torch.nn.Module, 
               optimizer: torch.optim.Optimizer,
               device: torch.device) -> Tuple[float, float]:
    
    '''
    Trains a PyTorch model for a single epoch.
    
    Inputs:
    
        model: A PyTorch model to be trained.
        dataloader: A DataLoader instance for the model to be trained on.
        loss_fn: A PyTorch loss function to minimize.
        optimizer: A PyTorch optimizer to help minimize the loss function.
        device: A target device to compute on (e.g. "cuda" or "cpu").
    
    '''


    # Put model in train mode
    model.train()

    # Setup train loss and train accuracy values
    train_loss, train_acc = 0, 0

    # Loop through data loader data batches
    for batch, (X, y) in enumerate(dataloader):
        # Send data to target device
        X, y = X.to(device), y.to(device)

        # 1. Forward pass
        y_pred = model(X)

        # 2. Calculate  and accumulate loss
        loss = loss_fn(y_pred, y)
        train_loss += loss.item() 

        # 3. Optimizer zero grad
        optimizer.zero_grad()

        # 4. Loss backward
        loss.backward()

        # 5. Optimizer step
        optimizer.step()

        # Calculate and accumulate accuracy metric across all batches
        y_pred_class = y_pred > 0.5
        train_acc += (y_pred_class == y).sum().item()/len(y_pred)

    # Adjust metrics to get average loss and accuracy per batch 
    train_loss = train_loss / len(dataloader)
    train_acc = train_acc / len(dataloader)
    return train_loss, train_acc

def test_step(model: torch.nn.Module, 
              dataloader: torch.utils.data.DataLoader, 
              loss_fn: torch.nn.Module,
              device: torch.device) -> Tuple[float, float]:
    '''
        Trains a PyTorch model for a single epoch.
        
        Inputs:
        
            model: A PyTorch model to be trained.
            dataloader: A DataLoader instance for the model to be trained on.
            loss_fn: A PyTorch loss function to minimize.
            optimizer: A PyTorch optimizer to help minimize the loss function.
            device: A target device to compute on (e.g. "cuda" or "cpu").
        
    '''
    # Put model in eval mode
    model.eval() 

    # Setup test loss and test accuracy values
    test_loss, test_acc = 0, 0

    # Turn on inference context manager
    with torch.inference_mode():
        # Loop through DataLoader batches
        for batch, (X, y) in enumerate(dataloader):
            # Send data to target device
            X, y = X.to(device), y.to(device)

            # 1. Forward pass
            y_preds = model(X)

            # 2. Calculate and accumulate loss
            loss = loss_fn(y_preds, y)
            test_loss += loss.item()

            # Calculate and accumulate accuracy
            test_pred_labels = y_preds > 0.5
            test_acc += ((test_pred_labels == y).sum().item()/len(test_pred_labels))

    # Adjust metrics to get average loss and accuracy per batch 
    test_loss = test_loss / len(dataloader)
    test_acc = test_acc / len(dataloader)
    return test_loss, test_acc

def predict(model: torch.nn.Module,
            image: Path,
            transform: transforms,
            class_dict: Dict,
            plot: bool) -> Tuple[Path, str]:
    '''
        Makes inference using the trained model
        
        Inputs:
        
            model: A trained PyTorch model for making inference.
            image: Image path
            transform:  Data transforms to be applied to the image
            class_dict: Dictionary mapping the output to class label
            plot: Flag whether to plot the image and prediction result            
        
    '''
    # Put model in eval mode
    model.eval()   

    # Turn on inference context manager
    with torch.inference_mode():
        im = cv2.cvtColor(cv2.imread(image), cv2.COLOR_BGR2RGB)
        im_transformed = Image.fromarray(im)
        im_transformed = transform(im_transformed)
        # Now the image has dimensions (C, H, W) - 
        # for the model we need to convert this to (B, C, H, W)
        im_transformed = im_transformed.unsqueeze(0)
        # Make inference
        y_pred = model(im_transformed)
        # Output label
        print((y_pred > 0.5).int())
        label = class_dict.get((y_pred > 0.5).int().item())
        
    if plot:
        
        plot_inference(im, label)
        
        
    return image, label

def train(model: torch.nn.Module, 
          train_dataloader: torch.utils.data.DataLoader, 
          validation_dataloader: torch.utils.data.DataLoader, 
          optimizer: torch.optim.Optimizer,
          loss_fn: torch.nn.Module,
          epochs: int,
          save_model_after_epochs: int, 
          model_name: str,         
          device: torch.device,
          BASE_PATH: Path=Path('./')) -> Dict[str, List]:
    '''
        Trains and tests PyTorch model for the number of epochs.
        
        Inputs:
        
            model:                  A PyTorch model to be trained.
            train_dataloader:       A DataLoader instance for the model to be trained on.
            validation_dataloader:  A DataLoader instance for the model to be tested on.
            optimizer:              A PyTorch optimizer to help minimize the loss function.
            loss_fn:                A PyTorch loss function to minimize.
            epochs:                 Number of epochs used for training
            save_mode_after_epochs: Save model after number of specified epochs, default = -1 (save model only at the end of epochs)
            model_name:             Name of model filename
            device:                 A target device to compute on (e.g. "cuda" or "cpu").
            BASE_PATH:              Location containing models directory
        
    '''
  
    # Create empty results dictionary
    results = {"train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": []
    }

    # Loop through training and testing steps for a number of epochs
    for epoch in tqdm(range(epochs)):
        train_loss, train_acc = train_step(model=model,
                                            dataloader=train_dataloader,
                                            loss_fn=loss_fn,
                                            optimizer=optimizer,
                                            device=device)
        test_loss, test_acc = test_step(model=model,
            dataloader=validation_dataloader,
            loss_fn=loss_fn,
            device=device)

        
        # Update results dictionary
        results["train_loss"].append(train_loss)
        results["train_acc"].append(train_acc)
        results["test_loss"].append(test_loss)
        results["test_acc"].append(test_acc)
        
        if save_model_after_epochs > 0:                
            
            if epoch % save_model_after_epochs == 0:            
                # Print out what's happening
                print(
                    f"Epoch: {epoch+1} | "
                    f"train_loss: {train_loss:.4f} | "
                    f"train_acc: {train_acc:.4f} | "
                    f"test_loss: {test_loss:.4f} | "
                    f"test_acc: {test_acc:.4f}"
                )
                
                if test_loss <= train_loss:
                    save_model(model, model_name, BASE_PATH)
                    print(f'Model successfully saved at epoch {epoch + 1}')
                    
        else:
            # if save_model_after_epoch is not a positive number, only display loss/accuracy metrics after every 10 epochs
            if epoch % 10 == 0:            
                # Print out what's happening
                print(
                    f"Epoch: {epoch+1} | "
                    f"train_loss: {train_loss:.4f} | "
                    f"train_acc: {train_acc:.4f} | "
                    f"test_loss: {test_loss:.4f} | "
                    f"test_acc: {test_acc:.4f}"
                )
                
    # Save model at the end of training is save_model_after_epoch is not a positive number            
    if save_model_after_epochs <= 0:
        save_model(model, model_name, BASE_PATH)
        print(f'Model successfully saved at epoch {epoch + 1}')     
        

    # Return the filled results at the end of the epochs
    return results
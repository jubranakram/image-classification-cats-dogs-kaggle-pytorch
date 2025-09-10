import zipfile
import glob
import cv2
import torch

from pathlib import Path

from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms

from PIL import Image

from random import shuffle, seed

seed(42)

class CatDogDataset(Dataset):
    """
    Create a custom Cat-Dog Dataset
    """
    def __init__(self, directory: Path, num_files: int = -1):
        CATS_DIRECTORY = directory / 'cats'
        DOGS_DIRECTORY = directory / 'dogs'
        cats = list(CATS_DIRECTORY.rglob('*.jpg'))
        dogs = list(DOGS_DIRECTORY.rglob('*.jpg'))
        print(f'Total number of Cat files in this set: {len(cats)}')
        print(f'Total number of Dog files in this set: {len(dogs)}')
        self.fpaths = cats[:num_files] + dogs[:num_files]
        
        self.data_transform = transforms.Compose([
            # Resize the images to 224x224
            transforms.Resize(size=(224, 224)),
            # Horizontal flip
            transforms.RandomHorizontalFlip(),
            # Turn the image into a torch.Tensor
            transforms.ToTensor(), # this also converts all pixel values from 0 to 255 to be between 0.0 and 1.0 
            # Normalize
            transforms.Normalize(mean = [0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])
        ])
        shuffle(self.fpaths)
        self.targets =[fpath.as_posix().split('/')[-1].startswith('dog') for fpath in self.fpaths] 
        
    def __len__(self):
        return len(self.fpaths )
    
    def __getitem__(self, ix):
        f = self.fpaths[ix]
        target = self.targets[ix]
        im = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
        im = Image.fromarray(im)
        im = self.data_transform(im)
        return im, torch.tensor([target]).float()

def unzip_file(zip_path, extract_to):
    """
    Unzips a zip file to the specified directory.
    
    Inputs:

    zip_path: Path to the zip file
    extract_to: Directory to extract files to
    """
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
        print(f"Extracted all files to {extract_to}")
        
def unzip_data(zip_path, extract_to):
    try:
        unzip_file(zip_path, extract_to)
    except Exception as e:
        raise e
    
def get_data_loaders(directory: Path, num_files: int = -1, batch_size: int = 32):
    '''
    Get custom dataset and data loaders
    
    Inputs:
    
    directory:  Training, validation or test directory
    num_files:  Number of files to be read from the data directory
    batch_size: Batch size for the data loader
    
    '''
    data = CatDogDataset(directory, num_files)
    return DataLoader(data, batch_size, shuffle=True, drop_last = True)

if __name__ == '__main__':
    
    UNZIP_DATA = 0
    CUSTOM_DATASET = 1    
    BASE_PATH = Path('./')
    ZIP_FILENAME = 'cat-and-dog.zip'
    DATA_DIRECTORY = BASE_PATH / 'data'
    TRAINING_DATA_DIRECTORY = DATA_DIRECTORY / 'training_set/training_set'
    TEST_DATA_DIRECTORY = DATA_DIRECTORY / 'test_set/test_set'
    BATCH_SIZE = 32
    # extract from zip to data directory
    if UNZIP_DATA:        
        zip_path = BASE_PATH / ZIP_FILENAME
        extract_to = DATA_DIRECTORY
        unzip_file(zip_path, extract_to)
    # create custom dataset
    if CUSTOM_DATASET:
        # Data loaders
        train_dl = get_data_loaders(TRAINING_DATA_DIRECTORY, -1, BATCH_SIZE)
        validation_dl = get_data_loaders(TEST_DATA_DIRECTORY, 500, BATCH_SIZE)
        
        
        
        
        
        
        
        # dataset = CatDogDataset(DATA_DIRECTORY, 500)         
        cat_data = DATA_DIRECTORY / 'training_set/training_set/dogs'
        cat_files = list(cat_data.rglob('*.jpg'))
        im = cv2.cvtColor(cv2.imread(cat_files[0]), cv2.COLOR_BGR2RGB)
        im = Image.fromarray(im)      
        # im = torch.from_numpy(im).permute(2, 0, 1).float()
        # im = torch.permute(im, (2, 0, 1))
        # print(len(list(cat_data.rglob('*.jpg'))))#.as_posix().split('/')[-1].startswith('cat'))
        print(im.size)
        data_transform = transforms.Compose([
            # Resize the images to 224x224
            transforms.Resize(size=(224, 224)),
            # Turn the image into a torch.Tensor
            transforms.ToTensor(), # this also converts all pixel values from 0 to 255 to be between 0.0 and 1.0 
            # Normalize
            transforms.Normalize(mean = [0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])
            
        ])
        
        im_transformed = data_transform(im)
        print(type(im_transformed))
        print(im_transformed.shape)
        print(im_transformed.dtype)
    
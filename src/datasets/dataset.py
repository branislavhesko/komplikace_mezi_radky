import pandas as pd
import torch.utils.data as data


class Dataset(data.Dataset):
    
    def __init__(self, file_list: list[str]):
        self.file_list = file_list
        
    def __len__(self):
        return len(self.file_list)
    
    def __getitem__(self, index):
        file = self.file_list[index]
        dataset = pd.read_parquet(file)
        
        
def get_dataloaders(paths: str | list[str]):
    pass
from __future__ import annotations
import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
import torchaudio
from torch import Tensor
from tqdm import tqdm
import torch.nn as nn


# --- Copy this function from their code ---
def pad_random(x: np.ndarray, max_len: int = 64600):
    """
    Pads or crops a 1D numpy array to a fixed length.
    - If x_len >= max_len: returns a random crop of max_len.
    - If x_len < max_len: tiles (repeats) x until it reaches max_len.
    """
    x_len = x.shape[0]
    
    # if duration is already long enough
    if x_len >= max_len:
        # Take a random segment
        stt = np.random.randint(x_len - max_len + 1) # +1 to include the last possible start
        return x[stt:stt + max_len]

    # if too short, tile (repeat)
    num_repeats = int(max_len / x_len) + 1
    padded_x = np.tile(x, (num_repeats))[:max_len]
    return padded_x
# --- End of copied function ---


from typing import Any, Tuple

class DeepFakeDataset(Dataset):
    def __init__(self, audio_dir: str, label_file_path: str, label_transform = None):
        self.labels_df = pd.read_csv(label_file_path)
        self.audio_dir = audio_dir
        self.label_transform = label_transform
        
        # --- Add these ---
        self.target_sample_rate = 16000  # Based on the AASIST model
        self.target_length = 64600       # Based on their pad function
        
        # --- REMOVED self.resampler from here ---
        # Do not initialize the resampler here!

    def __len__(self) -> int:
        return len(self.labels_df)
    
    def __getitem__(self, index) -> Tuple[Tensor, Any]:
        # Get filename and label
        file_name = self.labels_df.iloc[index, 0]
        label = self.labels_df.iloc[index, 1] 

        # Load audio
        file_path = os.path.join(self.audio_dir, file_name)
        waveform, sample_rate = torchaudio.load(file_path)

        # --- Apply AASIST pre-processing ---
        
        # 1. Resample to 16kHz if necessary
        if sample_rate != self.target_sample_rate:
            # --- FIX: Create the resampler on-the-fly ---
            resampler = torchaudio.transforms.Resample(
                orig_freq=sample_rate,
                new_freq=self.target_sample_rate
            )
            waveform = resampler(waveform)
            # --- End of fix ---

        # 2. Convert to mono
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0)
        
        # 3. Squeeze to 1D tensor
        waveform = waveform.squeeze() # Shape: [time]

        # 4. Convert to numpy for padding
        waveform_np = waveform.numpy()

        # 5. Apply their exact padding/cropping logic
        waveform_padded_np = pad_random(waveform_np, self.target_length)
        
        # 6. Convert back to a float tensor
        final_waveform_tensor = torch.from_numpy(waveform_padded_np).float()
        
        # --- End of pre-processing ---

        if self.label_transform:
            label = self.label_transform(label)
        
        final_label = torch.tensor(label).long() 

        return final_waveform_tensor, final_label

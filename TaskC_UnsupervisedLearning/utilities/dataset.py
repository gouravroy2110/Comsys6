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
import random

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

# --- 1. Custom Transform: Gaussian Noise ---
class AddGaussianNoise(object):
    def __init__(self, min_snr_db=10, max_snr_db=30, p=0.5):
        self.min_snr_db = min_snr_db
        self.max_snr_db = max_snr_db
        self.p = p

    def __call__(self, waveform):
        if random.random() > self.p:
            return waveform
        
        signal_power = waveform.pow(2).mean()
        if signal_power == 0:
            return waveform

        snr_db = random.uniform(self.min_snr_db, self.max_snr_db)
        snr = 10 ** (snr_db / 10)
        
        noise_power = signal_power / snr
        noise = torch.randn_like(waveform) * torch.sqrt(noise_power)
        return waveform + noise

# --- 2. Custom Transform: Speed Perturbation ---
class SpeedPerturb(object):
    def __init__(self, sample_rate, p=0.5):
        self.sample_rate = sample_rate
        self.p = p
        # Speed factors: 0.9x (slower/deeper) to 1.1x (faster/higher)
        self.speeds = [0.9, 1.0, 1.1] 

    def __call__(self, waveform):
        if random.random() > self.p:
            return waveform
        
        speed = random.choice(self.speeds)
        if speed == 1.0:
            return waveform

        # Resample acts as speed perturbation (changes duration + pitch)
        new_sr = int(self.sample_rate * speed)
        resampler = torchaudio.transforms.Resample(orig_freq=self.sample_rate, new_freq=new_sr)
        return resampler(waveform)

# --- 3. The Full Robust Dataset ---
class SpeakerDataset(Dataset):
    def __init__(self, csv_path: str, audio_dir: str, label_map: dict = None, eval_mode=False):
        self.df = pd.read_csv(csv_path)
        self.audio_dir = audio_dir
        self.eval_mode = eval_mode
        self.sample_rate = 16000
        self.n_mels = 80
        self.target_len = 48000  # 3 seconds * 16000 Hz

        # --- FEATURE EXTRACTION ---
        self.compute_mfcc = torchaudio.transforms.MFCC(
            sample_rate=self.sample_rate,
            n_mfcc=self.n_mels,
            melkwargs={"n_fft": 400, "win_length": 400, "hop_length": 160, "n_mels": 80}
        )

        # --- AUGMENTATIONS (Waveform Level) ---
        self.add_noise = AddGaussianNoise(min_snr_db=15, max_snr_db=35, p=0.5)
        self.speed_perturb = SpeedPerturb(self.sample_rate, p=0.5)

        # --- AUGMENTATIONS (Spectrogram Level) ---
        self.time_mask = torchaudio.transforms.TimeMasking(time_mask_param=15)
        self.freq_mask = torchaudio.transforms.FrequencyMasking(freq_mask_param=15)

        # --- NORMALIZATION ---
        # Instance Norm 1D (treats 80 features as channels)
        self.instance_norm = nn.InstanceNorm1d(self.n_mels)

        # --- LABELS ---
        self.label_map = label_map
        if not self.eval_mode and self.label_map is None:
            self.unique_labels = sorted(self.df['target'].unique())
            self.label_map = {lbl: i for i, lbl in enumerate(self.unique_labels)}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        filename = row['filename']
        filepath = os.path.join(self.audio_dir, filename)
        
        # 1. LOAD
        try:
            waveform, sr = torchaudio.load(filepath)
        except:
            # Fallback for bad files
            waveform = torch.zeros(1, self.target_len)
            sr = self.sample_rate

        # 2. RESAMPLE
        if sr != self.sample_rate:
            resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)

        # 3. AUGMENT WAVEFORM (Train Only)
        if not self.eval_mode:
            # A. Speed Perturb (Changes length!)
            waveform = self.speed_perturb(waveform)
            # B. Add Noise
            waveform = self.add_noise(waveform)

        # 4. FIX LENGTH (Crucial after speed perturb)
        # Pad or Crop to exactly 3 seconds
        curr_len = waveform.shape[1]
        if curr_len < self.target_len:
            pad_amt = self.target_len - curr_len
            waveform = torch.nn.functional.pad(waveform, (0, pad_amt))
        elif curr_len > self.target_len:
            start = random.randint(0, curr_len - self.target_len)
            waveform = waveform[:, start:start+self.target_len]

        # 5. COMPUTE MFCC
        mfcc = self.compute_mfcc(waveform) # [1, 80, 301]

        # 6. INSTANCE NORMALIZATION (Always)
        # Normalize the 80 channels to have mean=0, std=1
        mfcc = self.instance_norm(mfcc)

        # 7. SPEC AUGMENT (Train Only)
        if not self.eval_mode:
            mfcc = self.time_mask(mfcc)
            mfcc = self.freq_mask(mfcc)

        mfcc = mfcc.squeeze(0) # Final shape: [80, 301]

        if self.eval_mode:
            return mfcc, filename
        else:
            label_str = row['target']
            label_idx = self.label_map[label_str]
            return mfcc, torch.tensor(label_idx, dtype=torch.long)
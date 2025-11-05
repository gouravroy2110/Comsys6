from __future__ import annotations
import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torchaudio
from torch import Tensor
from tqdm import tqdm
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
    
def train_aasist(model: aasist_model, train_loader: DataLoader, loss_function, optimizer):
    size_dataset = len(train_loader.dataset)
    print(f"The size of the Dataset loaded: {size_dataset}")

    model.train() # Set the model to training mode (e.g., enables dropout)
    
    total_loss = 0.0

    for batch_idx, (waveform_batch, label_batch) in enumerate(tqdm(train_loader, desc="Training AASIST")):
        waveform_batch, label_batch = waveform_batch.to(device), label_batch.to(device)
        
        optimizer.zero_grad()
        
        # 2. Get predictions
        # The model returns (last_hidden, output_logits)
        # We only need the 'output_logits' for the loss.
        _ , pred_logits = model(waveform_batch) 
        
        # 3. Calculate loss
        loss = loss_function(pred_logits, label_batch)

        # --- BACKWARD PASS ---
        # 4. Compute gradients
        loss.backward()
        
        # 5. Update weights (will only update the out_layer)
        optimizer.step()
        
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"Average Training Loss: {avg_loss:.4f}")

def test_aasist(model: aasist_model, loss_function, val_loader: DataLoader) -> tuple:
    """
    Evaluates the model on the validation set.
    
    Returns:
        - avg_loss (float): Average validation loss.
        - y_pred (torch.Tensor): All predicted class indices (on CPU).
        - y_true (torch.Tensor): All true labels (on CPU).
    """
    model.eval()  # Set model to evaluation mode (disables dropout, etc.)
    val_size = len(val_loader.dataset)
    print(f"The size of the validation set: {val_size}")

    all_preds = []
    all_labels = []
    
    test_loss = 0.0
    
    with torch.no_grad(): # Disable gradient calculation
        for wave, label in tqdm(val_loader, desc="Validating"):
            wave, label = wave.to(device), label.to(device)
            
            # --- Forward Pass ---
            # Model returns (features, logits)
            _ , pred_logits = model(wave) 

            # --- Calculate Loss ---
            loss = loss_function(pred_logits, label)
            test_loss += loss.item()

            # --- Store Predictions and Labels ---
            # Get the predicted class index (highest logit)
            predicted_class = pred_logits.argmax(dim=1)
            
            all_preds.append(predicted_class.cpu())
            all_labels.append(label.cpu())

    # Calculate average loss
    avg_loss = test_loss / len(val_loader)
    
    # Concatenate all batches into single tensors
    y_pred = torch.cat(all_preds)
    y_true = torch.cat(all_labels)

    return avg_loss, y_pred, y_true

def get_report(y_true: torch.Tensor, y_pred: torch.Tensor):
    """
    Prints a full classification report and confusion matrix.
    
    Returns:
        - macro_f1 (float): The macro F1 score, for model checkpointing.
    """
    
    # Note: Your class labels are 0, 1, 2, 3
    target_names = ['Class 0 (Real)', 'Class 1 (RealDist)', 'Class 2 (Fake)', 'Class 3 (FakeDist)']
    
    # Calculate Macro F1 Score (as required by the hackathon)
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    
    # Get the full classification report as a string
    report = classification_report(y_true, y_pred, target_names=target_names, zero_division=0)
    
    # Get the confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    print("\n--- Validation Report ---")
    print(f"Macro F1 Score: {macro_f1:.4f}")
    print("\nClassification Report:")
    print(report)
    print("Confusion Matrix:")
    print(cm)
    print("-------------------------\n")
    
    return macro_f1

def run_epochs(model: aasist_model, 
               train_loader: DataLoader,  
               loss_function, 
               optimizer, 
               scheduler,
               out_dir,
               num_epochs: int = 10,
               start_epoch: int = 0,
               model_prefix: str = "",
               val_loader: DataLoader = None):
    """
    Main training and validation loop.
    Saves the best model based on validation macro F1 score.
    """
    
    best_macro_f1 = 0.0  # Track the best F1 score
    
    # Assumes train_aasist is defined in your script
    # from your previous prompt
    
    for epoch in range(start_epoch, start_epoch + num_epochs):
        print(f"--- Epoch {epoch+1}/{start_epoch + num_epochs} ---")
        
        # --- 1. Training ---
        # (This function should print its own average training loss)
        train_aasist(model, train_loader, loss_function, optimizer)

        scheduler.step()

        if val_loader is not None:
            # --- 2. Validation ---
            avg_val_loss, y_pred, y_true = test_aasist(model, loss_function, val_loader)
            
            print(f"Average Validation Loss: {avg_val_loss:.4f}")
            
            # --- 3. Reporting ---
            # This function prints the F1, report, and matrix
            current_macro_f1 = get_report(y_true, y_pred)
            
            # --- 4. Checkpointing ---
            if current_macro_f1 > best_macro_f1:
                best_macro_f1 = current_macro_f1
                print(f"🎉 New best model! Macro F1: {best_macro_f1:.4f}")
                print("Saving model to 'best_model.pth'...")
                torch.save(model.state_dict(), os.path.join(out_dir,f"{model_prefix}best_model_epoch{epoch+1}.pth"))
        else:
            torch.save(model.state_dict(), os.path.join(out_dir,f"{model_prefix}_model_epoch{epoch+1}.pth"))
        
    print("Training complete.")
    if val_loader is not None:
        print(f"Best Macro F1 achieved: {best_macro_f1:.4f}")
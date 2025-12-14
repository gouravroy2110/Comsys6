import os
import torch
from torch import nn
from pathlib import Path
import sys


from TaskA_DeepfakeDetection.AASIST import Model as aasist
from TaskB_Gender_DeepfakeDetection.SSL_AASIST import Model as ssl_aasist

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def main():
    model_config = {
    "first_conv": 128,
    "filts": [70, [1, 32], [32, 32], [32, 64], [64, 64]],
    "gat_dims": [64, 32],
    "pool_ratios": [0.5, 0.7, 0.5, 0.5],
    "temperatures": [2.0, 2.0, 100.0, 100.0]
}

    aasist_model = aasist(model_config,4)
    ssl_aasist_model = ssl_aasist(device,4)

    params_aasist = sum(p.numel() for p in aasist_model.parameters())
    params_ssl = sum(p.numel() for p in ssl_aasist_model.parameters())
    trainable_params_ssl_aasist = sum(p.numel() for p in ssl_aasist_model.parameters() if p.requires_grad)

    print(f"AASIST params: {params_aasist}")
    print(f"Total SSL_AASIST params: {params_ssl}")
    print(f"Trainable SSL_AASIST params: {trainable_params_ssl_aasist}")



if __name__ == "__main__":
    main()
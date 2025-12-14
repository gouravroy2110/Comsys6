# Train_and_Test.py
import torch
from torch.utils.data import DataLoader
from torch import nn
from tqdm import tqdm
from pathlib import Path
from datetime import datetime
from sklearn.metrics import f1_score
from logger import (
    setup_logger,get_report
)


def train_model(model: nn.Module, train_loader: DataLoader, loss_function, optimizer,device,logger):
    size_dataset = len(train_loader.dataset)
    logger.info(f"The size of training dataset is: {size_dataset}")

    model.train()
    train_loss = 0
    y_pred = []
    y_true = []
    for idx, (num_batch,label_batch) in enumerate(tqdm(train_loader, desc="Training FeedForward Model")):
        num_batch, label_batch = num_batch.to(device), label_batch.to(device)

        optimizer.zero_grad()

        pred_logits = model(num_batch)
        loss = loss_function(pred_logits,label_batch)

        # calculate all the gradients
        loss.backward()

        # apply the gradients
        optimizer.step()

        train_loss += loss.item()
        pred_class = pred_logits.argmax(dim=1)
        y_pred.append(pred_class.cpu())
        y_true.append(label_batch.cpu())

    y_pred = torch.cat(y_pred)
    y_true = torch.cat(y_true)

    avg_loss = train_loss / len(train_loader)
    logger.info(f"Avg Training Loss: {avg_loss:.4f}")    
    return train_loss, y_pred, y_true


def test_model(model: nn.Module, test_loader: DataLoader, loss_function,device,logger = None):
    if logger:
        logger.info(f"Size of test dataset: {len(test_loader.dataset)}")
    else:
        print(f"Size of test dataset: {len(test_loader.dataset)}")
    model.eval()

    test_loss = 0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for idx, (num_batch,label_batch) in enumerate(tqdm(test_loader)):
            num_batch, label_batch = num_batch.to(device), label_batch.to(device)

            pred_logits = model(num_batch)
            loss = loss_function(pred_logits,label_batch)

            test_loss += loss.item()
            pred_class = pred_logits.argmax(dim=1)
            all_preds.append(pred_class.cpu())
            all_labels.append(label_batch.cpu())

    avg_loss = test_loss / len(test_loader)
    y_pred = torch.cat(all_preds)
    y_true = torch.cat(all_labels)

    return avg_loss, y_pred, y_true


def run_epochs(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    loss_function,
    optimizer,
    model_out_dir: Path,
    log_dir: Path,
    device,
    pretrained_wts_path: Path =  None,
    load_model_func = None,
    target_names: list[str] = None,
    start_epoch: int = 0,
    num_epochs: int = 10,
    model_prefix: str = "",
    scheduler=None,
    save_all: bool = False,
    external_logging: bool = True,
    console_verbosity: str = "all",
    f1_average: str = 'macro',
    log_name: str = ""
):
    """
    Trains and validates a PyTorch model over multiple epochs with optional logging and model checkpointing.

    Args:
        model (nn.Module): The PyTorch model to be trained.
        train_loader (DataLoader): DataLoader for the training dataset.
        val_loader (DataLoader): DataLoader for the validation dataset.
        loss_function: Loss function used for optimization.
        optimizer: Optimizer used to update model parameters.
        model_out_dir (Path): Directory to save model checkpoints.
        log_dir (Path): Directory to store log files.
        device: Device on which computation will be performed (e.g., 'cuda' or 'cpu').
        target_names (list[str], optional): Class names for detailed classification report. Defaults to None.
        start_epoch (int, optional): Starting epoch index. Useful for resuming training. Defaults to 0.
        num_epochs (int, optional): Total number of epochs to run. Defaults to 10.
        model_prefix (str, optional): Prefix for saved model filenames. Defaults to "".
        scheduler (optional): Learning rate scheduler. If provided, called after each epoch.
        save_all (bool, optional): If True, saves model after every epoch. If False, saves only when validation F1 improves. Defaults to False.
        external_logging (bool, optional): If True, enables logging to file. Defaults to True.
        console_verbosity (str, optional): Console logging level. Accepts "none", "all", or defaults to "info". Defaults to "all".
        f1_average (str, optional): Averaging method for F1 score. Accepts 'macro', 'micro', 'weighted', etc. Defaults to 'macro'.
        log_name (str, optional): Custom name for the log file. If empty, defaults to "training.log".

    Returns:
        tuple: A pair of dictionaries:
            - train_history (dict): Contains lists of training loss and F1 scores per epoch.
            - val_history (dict): Contains lists of validation loss and F1 scores per epoch.
    """

    # Initialize logger conditionally
    if log_name:
        logger = setup_logger(log_dir,enable_file=external_logging,console_verbosity=console_verbosity,log_name=log_name)
    else: logger = setup_logger(log_dir,enable_file=external_logging,console_verbosity=console_verbosity)
        
    

    logger.info("-" * 20 + " Starting Training " + "-" * 20)

    train_history = {"loss": [], "f1": []}
    val_history = {"loss": [], "f1": []}
    best_val_f1 = 0

    for epoch in range(start_epoch, start_epoch + num_epochs):
        logger.info(f"--- Epoch {epoch+1}/{start_epoch + num_epochs} ---")

        avg_train_loss, y_pred, y_true = train_model(model=model,
                                     train_loader=train_loader,
                                     loss_function=loss_function,
                                     optimizer=optimizer,
                                     device=device,logger=logger
        )

        train_f1 = f1_score(y_true, y_pred, zero_division=0, average=f1_average)
        train_history["loss"].append(avg_train_loss)
        train_history["f1"].append(train_f1)
        logger.info(f"Train f1: {train_f1}")

        if scheduler:
            scheduler.step()

        # Validation
        avg_val_loss, test_pred, test_true = test_model(
            model=model,
            test_loader=val_loader,
            loss_function=loss_function,
            device=device, logger=logger
        )
        val_f1, msg = get_report(test_true,test_pred,f1_average,target_names=target_names)
        val_history["loss"].append(avg_val_loss)
        val_history["f1"].append(val_f1)
        logger.debug(msg)
        logger.info(f"Valdiation f1: {val_f1}")
        logger.info(f"Validation Loss: {avg_val_loss:.4f}")


        should_save = save_all or val_f1 > best_val_f1

        if should_save:
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                logger.info(f"🎉 New best model! {f1_average.capitalize()} F1: {best_val_f1:.4f}")

            filename = f"{model_prefix}_epoch{epoch+1}.pth" if model_prefix else f"model_epoch{epoch+1}.pth"
            save_path = model_out_dir / filename
            torch.save(model.state_dict(), save_path)
            logger.info(f"Model saved to {save_path}")


    logger.info("Training Complete.")
    return train_history, val_history

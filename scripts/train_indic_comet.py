"""
Train Indic-COMET by fine-tuning COMET-DA on IndicMT-Eval MQM data.
Following the same approach as the AI4Bharat paper.
"""
import sys
sys.path.insert(0, "/tmp/indicmt_eval/COMET")

from comet import load_from_checkpoint
import pandas as pd
import torch
import pytorch_lightning as ptl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

def main():
    # Path to cached COMET-DA checkpoint
    comet_da_path = "/home/cccp/25m0803/.cache/huggingface/hub/models--Unbabel--wmt22-comet-da/snapshots/2760a223ac957f30acfb18c8aa649b01cf1d75f2/checkpoints/model.ckpt"
    
    print("Loading COMET-DA checkpoint...")
    model = load_from_checkpoint(comet_da_path)
    print("Model loaded successfully")
    
    # Load training and validation data
    train_df = pd.read_csv("data/indic_comet_train.csv")
    val_df = pd.read_csv("data/indic_comet_val.csv")
    
    # Convert to list of dicts (COMET format)
    train_data = train_df.to_dict("records")
    val_data = val_df.to_dict("records")
    
    print(f"Train samples: {len(train_data)}")
    print(f"Val samples: {len(val_data)}")
    
    # Prepare data using model's internal methods
    train_dataset = model.prepare_sample(train_data, stage="fit")
    
    # Set training hyperparameters (from the paper)
    model.hparams.learning_rate = 1.5e-5
    model.hparams.encoder_learning_rate = 1.0e-6
    model.hparams.layerwise_decay = 0.95
    model.hparams.nr_frozen_epochs = 0.3
    model.hparams.batch_size = 16
    model.hparams.train_data = ["data/indic_comet_train.csv"]
    model.hparams.validation_data = ["data/indic_comet_val.csv"]
    
    # Callbacks
    early_stop = EarlyStopping(
        monitor="val_kendall",
        patience=3,
        mode="max"
    )
    
    checkpoint_cb = ModelCheckpoint(
        dirpath="data/indic_comet_ckpt/checkpoints",
        filename="indic-comet-{epoch}-{val_kendall:.3f}",
        monitor="val_kendall",
        mode="max",
        save_top_k=1
    )
    
    # Trainer
    trainer = ptl.Trainer(
        max_epochs=10,
        accelerator="gpu",
        devices=1,
        callbacks=[early_stop, checkpoint_cb],
        default_root_dir="data/indic_comet_ckpt"
    )
    
    # Train
    print("Starting training...")
    trainer.fit(model)
    
    print(f"\nBest checkpoint: {checkpoint_cb.best_model_path}")
    print(f"Best val_kendall: {checkpoint_cb.best_model_score}")

if __name__ == "__main__":
    main()

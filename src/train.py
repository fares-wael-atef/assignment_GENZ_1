"""
train.py
────────
Training utilities for the AE and VAE models.

Provides:
  - train_ae  : fits a plain Autoencoder on one anatomical class
  - train_vae : fits a Variational Autoencoder on one anatomical class

Both functions accept pre-built tf.data pipelines and return the
trained model together with its Keras History object.

Author : Fares Wael Atef | ID: 202201260
Course : DSAI 490 – Assignment 1
"""

import os
import tensorflow as tf
from tensorflow import keras

from src.model import build_autoencoder, build_vae

# ── Default training hyper-parameters ───────────────────────────────────────
EPOCHS_AE  = 30
EPOCHS_VAE = 40
MODELS_DIR = "models"          # where .keras / .h5 files are saved


# ── Callbacks factory ────────────────────────────────────────────────────────
def _make_callbacks(name: str, models_dir: str = MODELS_DIR):
    """
    Return a list of Keras callbacks:
      - EarlyStopping  (patience=5, restores best weights)
      - ModelCheckpoint (saves best validation loss)

    Parameters
    ----------
    name       : str  Identifier used for the checkpoint filename.
    models_dir : str  Directory where checkpoints are written.
    """
    os.makedirs(models_dir, exist_ok=True)
    ckpt_path = os.path.join(models_dir, f"{name}_best.keras")

    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=0,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=ckpt_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=0,
        ),
    ]


# ── AE training ──────────────────────────────────────────────────────────────
def train_ae(
    train_ds:   tf.data.Dataset,
    val_ds:     tf.data.Dataset,
    class_name: str,
    epochs:     int = EPOCHS_AE,
    latent_dim: int = 16,
    models_dir: str = MODELS_DIR,
):
    """
    Build and train a plain Autoencoder for one anatomical class.

    Parameters
    ----------
    train_ds   : tf.data.Dataset  Training pipeline (image, image).
    val_ds     : tf.data.Dataset  Validation pipeline.
    class_name : str              Class label used in checkpoint names.
    epochs     : int              Maximum number of training epochs.
    latent_dim : int              Latent-space dimensionality.
    models_dir : str              Directory for model checkpoints.

    Returns
    -------
    tuple[keras.Model, keras.Model, keras.Model, keras.callbacks.History]
        (autoencoder, encoder, decoder, history)
    """
    ae, encoder, decoder = build_autoencoder(latent_dim=latent_dim)
    callbacks = _make_callbacks(f"ae_{class_name}", models_dir)

    history = ae.fit(
        train_ds,
        epochs=epochs,
        validation_data=val_ds,
        callbacks=callbacks,
        verbose=1,
    )
    return ae, encoder, decoder, history


# ── VAE training ─────────────────────────────────────────────────────────────
def train_vae(
    train_ds:   tf.data.Dataset,
    val_ds:     tf.data.Dataset,
    class_name: str,
    epochs:     int   = EPOCHS_VAE,
    latent_dim: int   = 16,
    beta:       float = 1.0,
    models_dir: str   = MODELS_DIR,
):
    """
    Build and train a Variational Autoencoder for one anatomical class.

    Parameters
    ----------
    train_ds   : tf.data.Dataset  Training pipeline (image, image).
    val_ds     : tf.data.Dataset  Validation pipeline.
    class_name : str              Class label used in checkpoint names.
    epochs     : int              Maximum number of training epochs.
    latent_dim : int              Latent-space dimensionality.
    beta       : float            KL-divergence weight (β-VAE).
    models_dir : str              Directory for model checkpoints.

    Returns
    -------
    tuple[VAE, keras.Model, keras.Model, keras.callbacks.History]
        (vae, encoder, decoder, history)
    """
    vae, encoder, decoder = build_vae(latent_dim=latent_dim, beta=beta)
    callbacks = _make_callbacks(f"vae_{class_name}", models_dir)

    history = vae.fit(
        train_ds,
        epochs=epochs,
        validation_data=val_ds,
        callbacks=callbacks,
        verbose=1,
    )
    return vae, encoder, decoder, history

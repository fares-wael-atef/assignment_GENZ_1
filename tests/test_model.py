"""
test_model.py
─────────────
Unit tests for src/model.py

Tests cover:
  - AE encoder / decoder output shapes
  - Full AE forward pass shape and pixel range
  - Sampling layer (reparameterisation trick)
  - VAE encoder output shapes
  - Full VAE forward pass shape and pixel range
  - VAE train_step returns expected loss keys

Run with:
    pytest tests/test_model.py -v

Author : Fares Wael Atef | ID: 202201260
Course : DSAI 490 – Assignment 1
"""

import numpy as np
import tensorflow as tf

from src.model import (
    build_ae_encoder,
    build_ae_decoder,
    build_autoencoder,
    Sampling,
    build_vae_encoder,
    build_vae_decoder,
    build_vae,
)

# Shared test constants 
BATCH      = 4
IMG_SIZE   = 64
CHANNELS   = 1
LATENT_DIM = 16
DUMMY_IMGS = tf.constant(
    np.random.rand(BATCH, IMG_SIZE, IMG_SIZE, CHANNELS).astype(np.float32)
)


# AE Encoder 
class TestAEEncoder:
    def test_output_shape(self):
        enc = build_ae_encoder(LATENT_DIM, IMG_SIZE, CHANNELS)
        z   = enc(DUMMY_IMGS, training=False)
        assert z.shape == (BATCH, LATENT_DIM), (
            f"Expected ({BATCH}, {LATENT_DIM}), got {z.shape}"
        )

    def test_model_name(self):
        enc = build_ae_encoder()
        assert enc.name == "ae_encoder"


# AE Decoder
class TestAEDecoder:
    def test_output_shape(self):
        dec   = build_ae_decoder(LATENT_DIM, IMG_SIZE, CHANNELS)
        z     = tf.random.normal((BATCH, LATENT_DIM))
        recon = dec(z, training=False)
        assert recon.shape == (BATCH, IMG_SIZE, IMG_SIZE, CHANNELS)

    def test_output_range(self):
        """Sigmoid activation must confine output to [0, 1]."""
        dec   = build_ae_decoder(LATENT_DIM, IMG_SIZE, CHANNELS)
        z     = tf.random.normal((BATCH, LATENT_DIM))
        recon = dec(z, training=False)
        assert float(tf.reduce_min(recon)) >= 0.0
        assert float(tf.reduce_max(recon)) <= 1.0


# Full Autoencoder
class TestAutoencoder:
    def test_forward_pass_shape(self):
        ae, _, _ = build_autoencoder(LATENT_DIM, IMG_SIZE, CHANNELS)
        out = ae(DUMMY_IMGS, training=False)
        assert out.shape == DUMMY_IMGS.shape

    def test_output_range(self):
        ae, _, _ = build_autoencoder(LATENT_DIM, IMG_SIZE, CHANNELS)
        out = ae(DUMMY_IMGS, training=False)
        assert float(tf.reduce_min(out)) >= 0.0
        assert float(tf.reduce_max(out)) <= 1.0

    def test_returns_three_objects(self):
        result = build_autoencoder()
        assert len(result) == 3


# Sampling (reparameterisation)
class TestSampling:
    def test_output_shape(self):
        layer     = Sampling()
        z_mean    = tf.zeros((BATCH, LATENT_DIM))
        z_log_var = tf.zeros((BATCH, LATENT_DIM))
        z         = layer([z_mean, z_log_var])
        assert z.shape == (BATCH, LATENT_DIM)

    def test_stochastic(self):
        """Two calls with identical inputs should produce different samples."""
        layer     = Sampling()
        z_mean    = tf.zeros((BATCH, LATENT_DIM))
        z_log_var = tf.zeros((BATCH, LATENT_DIM))
        z1 = layer([z_mean, z_log_var])
        z2 = layer([z_mean, z_log_var])
        assert not tf.reduce_all(z1 == z2)


# VAE Encoder 
class TestVAEEncoder:
    def test_output_is_three_tensors(self):
        enc = build_vae_encoder(LATENT_DIM, IMG_SIZE, CHANNELS)
        out = enc(DUMMY_IMGS, training=False)
        assert len(out) == 3

    def test_each_output_shape(self):
        enc = build_vae_encoder(LATENT_DIM, IMG_SIZE, CHANNELS)
        z_mean, z_log_var, z = enc(DUMMY_IMGS, training=False)
        for tensor in (z_mean, z_log_var, z):
            assert tensor.shape == (BATCH, LATENT_DIM)

    def test_model_name(self):
        enc = build_vae_encoder()
        assert enc.name == "vae_encoder"


# Full VAE
class TestVAE:
    def test_forward_pass_shape(self):
        vae, _, _ = build_vae(LATENT_DIM, IMG_SIZE, CHANNELS)
        out = vae(DUMMY_IMGS, training=False)
        assert out.shape == DUMMY_IMGS.shape

    def test_output_range(self):
        vae, _, _ = build_vae(LATENT_DIM, IMG_SIZE, CHANNELS)
        out = vae(DUMMY_IMGS, training=False)
        assert float(tf.reduce_min(out)) >= 0.0
        assert float(tf.reduce_max(out)) <= 1.0

    def test_train_step_loss_keys(self):
        """train_step must return 'loss', 'recon_loss', and 'kl_loss'."""
        vae, _, _ = build_vae(LATENT_DIM, IMG_SIZE, CHANNELS)
        # Wrap in a minimal tf.data batch to call train_step
        ds   = tf.data.Dataset.from_tensors(
            (DUMMY_IMGS, DUMMY_IMGS)).batch(BATCH)
        logs = vae.train_on_batch(DUMMY_IMGS, DUMMY_IMGS,
                                  return_dict=True)
        assert "loss"       in logs
        assert "recon_loss" in logs
        assert "kl_loss"    in logs

    def test_returns_three_objects(self):
        result = build_vae()
        assert len(result) == 3

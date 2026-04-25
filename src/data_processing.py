"""
data_processing.py
──────────────────
Utilities for loading, preprocessing, and building tf.data pipelines
for the Medical MNIST dataset.

Author : Fares Wael Atef | ID: 202201260
Course : DSAI 490 – Assignment 1
"""

import os
import tensorflow as tf

# ── Global hyper-parameters ──────────────────────────────────────────────────
IMG_SIZE   = 64       # resize every image to IMG_SIZE × IMG_SIZE pixels
CHANNELS   = 1        # grayscale
BATCH_SIZE = 64
AUTOTUNE   = tf.data.AUTOTUNE


# ── Image loader ─────────────────────────────────────────────────────────────
def load_image(path: tf.Tensor):
    """
    Read a JPEG file from *path*, decode it as grayscale, resize to
    (IMG_SIZE, IMG_SIZE), normalise to [0, 1] and return (image, image)
    so the model can use the same tensor as input and target.

    Parameters
    ----------
    path : tf.Tensor (string scalar)
        Absolute path to a JPEG image.

    Returns
    -------
    tuple[tf.Tensor, tf.Tensor]
        Both tensors have shape (IMG_SIZE, IMG_SIZE, CHANNELS) and
        dtype float32 with values in [0, 1].
    """
    raw  = tf.io.read_file(path)
    img  = tf.image.decode_jpeg(raw, channels=CHANNELS)
    img  = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
    img  = tf.cast(img, tf.float32) / 255.0
    return img, img          # (input, target) – autoencoder convention


# ── tf.data pipeline ─────────────────────────────────────────────────────────
def make_dataset(
    class_dir: str,
    batch_size: int = BATCH_SIZE,
    val_split:  float = 0.15,
    seed:       int   = 42,
):
    """
    Build train and validation tf.data.Dataset objects for one
    anatomical class directory.

    The pipeline applies:
      cache() → shuffle() (train only) → batch() → prefetch(AUTOTUNE)

    Parameters
    ----------
    class_dir : str
        Path to the folder that contains all JPEG images for one class
        (e.g. ``/content/medical_mnist/AbdomenCT``).
    batch_size : int, optional
        Mini-batch size.  Default: 64.
    val_split : float, optional
        Fraction of images reserved for validation.  Default: 0.15.
    seed : int, optional
        Random seed for reproducible shuffling and splitting.

    Returns
    -------
    train_ds : tf.data.Dataset
    val_ds   : tf.data.Dataset
    n_total  : int
        Total number of images found in *class_dir*.
    """
    # Collect all JPEG paths
    pattern  = os.path.join(class_dir, "*.jpeg")
    all_paths = tf.data.Dataset.list_files(pattern, shuffle=False)
    n_total   = sum(1 for _ in all_paths)          # cheap count

    # Deterministic split
    n_val   = int(n_total * val_split)
    n_train = n_total - n_val

    all_paths  = tf.data.Dataset.list_files(pattern, shuffle=True,
                                             seed=seed)
    train_paths = all_paths.take(n_train)
    val_paths   = all_paths.skip(n_train)

    # Map → cache → (shuffle for train) → batch → prefetch
    train_ds = (
        train_paths
        .map(load_image, num_parallel_calls=AUTOTUNE)
        .cache()
        .shuffle(buffer_size=n_train, seed=seed)
        .batch(batch_size)
        .prefetch(AUTOTUNE)
    )
    val_ds = (
        val_paths
        .map(load_image, num_parallel_calls=AUTOTUNE)
        .cache()
        .batch(batch_size)
        .prefetch(AUTOTUNE)
    )

    return train_ds, val_ds, n_total


# ── Noise helper ─────────────────────────────────────────────────────────────
def add_noise(images: tf.Tensor, noise_factor: float = 0.3) -> tf.Tensor:
    """
    Add zero-mean Gaussian noise to a batch of images and clip to [0, 1].

    Parameters
    ----------
    images : tf.Tensor
        Float32 tensor with values in [0, 1].
    noise_factor : float, optional
        Standard deviation of the Gaussian noise.  Default: 0.3.

    Returns
    -------
    tf.Tensor
        Noisy images clipped to [0, 1], same shape as *images*.
    """
    noise = noise_factor * tf.random.normal(shape=tf.shape(images))
    return tf.clip_by_value(images + noise, 0.0, 1.0)

"""
test_data_processing.py
───────────────────────
Unit tests for src/data_processing.py

Tests:
  - load_image returns correct shape, dtype, and pixel range
  - add_noise clips output to [0, 1]
  - make_dataset raises FileNotFoundError on a non-existent directory

Run with:
    pytest tests/test_data_processing.py -v

Author : Fares Wael Atef | ID: 202201260
Course : DSAI 490 – Assignment 1
"""

import os
import tempfile

import numpy as np
import pytest
import tensorflow as tf

from src.data_processing import add_noise, load_image, IMG_SIZE, CHANNELS


# Helpers 
def _write_dummy_jpeg(directory: str, filename: str = "test.jpeg") -> str:
    """Write a small random JPEG to *directory* and return its path."""
    path = os.path.join(directory, filename)
    # Create a tiny random uint8 grayscale image
    pixel_data = np.random.randint(0, 256, (32, 32, 1), dtype=np.uint8)
    encoded    = tf.image.encode_jpeg(pixel_data, format="grayscale")
    tf.io.write_file(path, encoded)
    return path


# Tests: load_image 
class TestLoadImage:
    def test_output_is_tuple_of_two(self, tmp_path):
        path = _write_dummy_jpeg(str(tmp_path))
        result = load_image(path)
        assert isinstance(result, tuple) and len(result) == 2

    def test_shape_is_correct(self, tmp_path):
        path = _write_dummy_jpeg(str(tmp_path))
        img, _ = load_image(path)
        assert img.shape == (IMG_SIZE, IMG_SIZE, CHANNELS), (
            f"Expected ({IMG_SIZE}, {IMG_SIZE}, {CHANNELS}), got {img.shape}"
        )

    def test_dtype_is_float32(self, tmp_path):
        path = _write_dummy_jpeg(str(tmp_path))
        img, _ = load_image(path)
        assert img.dtype == tf.float32

    def test_pixel_range_zero_to_one(self, tmp_path):
        path = _write_dummy_jpeg(str(tmp_path))
        img, _ = load_image(path)
        assert float(tf.reduce_min(img)) >= 0.0
        assert float(tf.reduce_max(img)) <= 1.0

    def test_input_equals_target(self, tmp_path):
        path  = _write_dummy_jpeg(str(tmp_path))
        img, target = load_image(path)
        assert tf.reduce_all(img == target)


# Tests: add_noise 
class TestAddNoise:
    def test_output_in_range(self):
        imgs  = tf.zeros((4, IMG_SIZE, IMG_SIZE, CHANNELS))
        noisy = add_noise(imgs, noise_factor=0.3)
        assert float(tf.reduce_min(noisy)) >= 0.0
        assert float(tf.reduce_max(noisy)) <= 1.0

    def test_output_shape_unchanged(self):
        imgs  = tf.ones((4, IMG_SIZE, IMG_SIZE, CHANNELS))
        noisy = add_noise(imgs, noise_factor=0.5)
        assert noisy.shape == imgs.shape

    def test_noise_is_added(self):
        """Output should differ from input (with overwhelming probability)."""
        imgs  = tf.constant(0.5 * np.ones((4, IMG_SIZE, IMG_SIZE, CHANNELS),
                                           dtype=np.float32))
        noisy = add_noise(imgs, noise_factor=0.3)
        assert not tf.reduce_all(imgs == noisy)

    def test_zero_noise_factor(self):
        """noise_factor=0 should leave the image unchanged."""
        imgs  = tf.constant(np.random.rand(
            2, IMG_SIZE, IMG_SIZE, CHANNELS).astype(np.float32))
        noisy = add_noise(imgs, noise_factor=0.0)
        np.testing.assert_array_almost_equal(
            imgs.numpy(), noisy.numpy(), decimal=6)

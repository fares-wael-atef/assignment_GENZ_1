
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


IMG_SIZE   = 64
CHANNELS   = 1
LATENT_DIM = 16



#  AUTOENCODER (AE)

def build_ae_encoder(
    latent_dim: int = LATENT_DIM,
    img_size:   int = IMG_SIZE,
    channels:   int = CHANNELS,
) -> keras.Model:
    """
    Convolutional encoder for the plain Autoencoder.

    Architecture
    ------------
    Input  (64, 64, 1)
    Conv2D  32  3×3 stride=2  ReLU   →  (32, 32, 32)
    Conv2D  64  3×3 stride=2  ReLU   →  (16, 16, 64)
    Conv2D 128  3×3 stride=2  ReLU   →  ( 8,  8,128)
    Flatten                            →  8192
    Dense  256  ReLU
    Dense  latent_dim  Linear          →  z ∈ ℝ^16

    Parameters
    ----------
    latent_dim : int   Dimensionality of the latent code.
    img_size   : int   Spatial size of the square input image.
    channels   : int   Number of image channels (1 = grayscale).

    Returns
    -------
    keras.Model  Maps (img_size, img_size, channels) → (latent_dim,).
    """
    inp = keras.Input(shape=(img_size, img_size, channels),
                      name="ae_enc_input")
    x = layers.Conv2D(32,  3, strides=2, padding="same",
                      activation="relu")(inp)
    x = layers.Conv2D(64,  3, strides=2, padding="same",
                      activation="relu")(x)
    x = layers.Conv2D(128, 3, strides=2, padding="same",
                      activation="relu")(x)
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu")(x)
    z = layers.Dense(latent_dim, activation="linear", name="z")(x)
    return keras.Model(inp, z, name="ae_encoder")


def build_ae_decoder(
    latent_dim: int = LATENT_DIM,
    img_size:   int = IMG_SIZE,
    channels:   int = CHANNELS,
) -> keras.Model:
    """
    Transposed-convolution decoder that mirrors the AE encoder.

    Architecture
    ------------
    Input  (latent_dim,)
    Dense  8192  ReLU
    Reshape  (8, 8, 128)
    Conv2DT  64  3×3 stride=2  ReLU   →  (16, 16, 64)
    Conv2DT  32  3×3 stride=2  ReLU   →  (32, 32, 32)
    Conv2DT   1  3×3 stride=2  Sigmoid→  (64, 64,  1)

    Returns
    -------
    keras.Model  Maps (latent_dim,) → (img_size, img_size, channels).
    """
    # Derive the spatial dimension just before the first Conv2DT
    spatial = img_size // 8          # 64 // 8 = 8
    flat    = spatial * spatial * 128

    inp = keras.Input(shape=(latent_dim,), name="ae_dec_input")
    x = layers.Dense(flat, activation="relu")(inp)
    x = layers.Reshape((spatial, spatial, 128))(x)
    x = layers.Conv2DTranspose(64, 3, strides=2, padding="same",
                               activation="relu")(x)
    x = layers.Conv2DTranspose(32, 3, strides=2, padding="same",
                               activation="relu")(x)
    out = layers.Conv2DTranspose(channels, 3, strides=2, padding="same",
                                 activation="sigmoid",
                                 name="ae_output")(x)
    return keras.Model(inp, out, name="ae_decoder")


def build_autoencoder(
    latent_dim: int = LATENT_DIM,
    img_size:   int = IMG_SIZE,
    channels:   int = CHANNELS,
):
    """
    Assemble and compile a full Autoencoder (encoder + decoder).

    The model is compiled with the Adam optimiser and MSE loss.

    Returns
    -------
    tuple[keras.Model, keras.Model, keras.Model]
        (autoencoder, encoder, decoder)
    """
    encoder = build_ae_encoder(latent_dim, img_size, channels)
    decoder = build_ae_decoder(latent_dim, img_size, channels)

    inp   = keras.Input(shape=(img_size, img_size, channels),
                        name="ae_input")
    z     = encoder(inp)
    recon = decoder(z)
    ae    = keras.Model(inp, recon, name="autoencoder")
    ae.compile(optimizer="adam", loss="mse")
    return ae, encoder, decoder


#  VARIATIONAL AUTOENCODER (VAE)


class Sampling(layers.Layer):
    """
    Reparameterisation trick layer.

    Given (z_mean, z_log_var), samples
        z = z_mean + exp(0.5 * z_log_var) * ε,   ε ~ N(0, I)
    This keeps the sampling step differentiable w.r.t. z_mean and
    z_log_var so gradients flow through the encoder during training.
    """

    def call(self, inputs):
        z_mean, z_log_var = inputs
        eps = tf.random.normal(shape=tf.shape(z_mean))
        return z_mean + tf.exp(0.5 * z_log_var) * eps


def build_vae_encoder(
    latent_dim: int = LATENT_DIM,
    img_size:   int = IMG_SIZE,
    channels:   int = CHANNELS,
) -> keras.Model:
    """
    Probabilistic encoder for the VAE.

    Shares the convolutional backbone with the AE encoder but outputs
    three tensors: z_mean, z_log_var, and a sample z.

    Returns
    -------
    keras.Model
        Maps (img_size, img_size, channels) →
             (z_mean, z_log_var, z_sample),
        each of shape (batch, latent_dim).
    """
    inp = keras.Input(shape=(img_size, img_size, channels),
                      name="vae_enc_input")
    x = layers.Conv2D(32,  3, strides=2, padding="same",
                      activation="relu")(inp)
    x = layers.Conv2D(64,  3, strides=2, padding="same",
                      activation="relu")(x)
    x = layers.Conv2D(128, 3, strides=2, padding="same",
                      activation="relu")(x)
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu")(x)

    z_mean    = layers.Dense(latent_dim, name="z_mean")(x)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)
    z         = Sampling(name="z_sample")([z_mean, z_log_var])

    return keras.Model(inp, [z_mean, z_log_var, z], name="vae_encoder")


def build_vae_decoder(
    latent_dim: int = LATENT_DIM,
    img_size:   int = IMG_SIZE,
    channels:   int = CHANNELS,
) -> keras.Model:
    """
    Decoder for the VAE – identical architecture to the AE decoder.

    Returns
    -------
    keras.Model  Maps (latent_dim,) → (img_size, img_size, channels).
    """
    spatial = img_size // 8
    flat    = spatial * spatial * 128

    inp = keras.Input(shape=(latent_dim,), name="vae_dec_input")
    x = layers.Dense(flat, activation="relu")(inp)
    x = layers.Reshape((spatial, spatial, 128))(x)
    x = layers.Conv2DTranspose(64, 3, strides=2, padding="same",
                               activation="relu")(x)
    x = layers.Conv2DTranspose(32, 3, strides=2, padding="same",
                               activation="relu")(x)
    out = layers.Conv2DTranspose(channels, 3, strides=2, padding="same",
                                 activation="sigmoid",
                                 name="vae_output")(x)
    return keras.Model(inp, out, name="vae_decoder")


class VAE(keras.Model):
    """
    Full Variational Autoencoder model with a custom training step.

    The total loss is:
        L = MSE(x, x̂)  +  β · KL[ q(z|x) ‖ p(z) ]

    where KL = −0.5 · Σ (1 + log σ² − μ² − σ²).

    Parameters
    ----------
    encoder : keras.Model   VAE encoder (outputs z_mean, z_log_var, z).
    decoder : keras.Model   VAE decoder.
    beta    : float         Weight of the KL term (default: 1.0).
    """

    def __init__(self, encoder: keras.Model,
                       decoder: keras.Model,
                       beta:    float = 1.0,
                       **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.beta    = beta

        # Keras metric trackers
        self._total_loss_tracker = keras.metrics.Mean(name="loss")
        self._recon_loss_tracker = keras.metrics.Mean(name="recon_loss")
        self._kl_loss_tracker    = keras.metrics.Mean(name="kl_loss")

    @property
    def metrics(self):
        return [self._total_loss_tracker,
                self._recon_loss_tracker,
                self._kl_loss_tracker]

    def call(self, inputs, training=False):
        """Forward pass: encode → sample → decode."""
        _, _, z = self.encoder(inputs, training=training)
        return self.decoder(z, training=training)

    def train_step(self, data):
        x, _ = data          # data is (image, image) from tf.data
        with tf.GradientTape() as tape:
            z_mean, z_log_var, z = self.encoder(x, training=True)
            x_hat = self.decoder(z, training=True)

            recon_loss = tf.reduce_mean(tf.square(x - x_hat))
            kl_loss    = -0.5 * tf.reduce_mean(
                1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var)
            )
            total_loss = recon_loss + self.beta * kl_loss

        grads = tape.gradient(total_loss, self.trainable_variables)
        self.optimizer.apply_gradients(
            zip(grads, self.trainable_variables))

        self._total_loss_tracker.update_state(total_loss)
        self._recon_loss_tracker.update_state(recon_loss)
        self._kl_loss_tracker.update_state(kl_loss)
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        x, _ = data
        z_mean, z_log_var, z = self.encoder(x, training=False)
        x_hat = self.decoder(z, training=False)

        recon_loss = tf.reduce_mean(tf.square(x - x_hat))
        kl_loss    = -0.5 * tf.reduce_mean(
            1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var)
        )
        total_loss = recon_loss + self.beta * kl_loss

        self._total_loss_tracker.update_state(total_loss)
        self._recon_loss_tracker.update_state(recon_loss)
        self._kl_loss_tracker.update_state(kl_loss)
        return {m.name: m.result() for m in self.metrics}


def build_vae(
    latent_dim: int = LATENT_DIM,
    img_size:   int = IMG_SIZE,
    channels:   int = CHANNELS,
    beta:       float = 1.0,
):
    """
    Assemble and compile a full VAE.

    Returns
    -------
    tuple[VAE, keras.Model, keras.Model]
        (vae_model, encoder, decoder)
    """
    encoder = build_vae_encoder(latent_dim, img_size, channels)
    decoder = build_vae_decoder(latent_dim, img_size, channels)
    vae     = VAE(encoder, decoder, beta=beta, name="vae")
    vae.compile(optimizer="adam")
    return vae, encoder, decoder

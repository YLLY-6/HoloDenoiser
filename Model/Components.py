import tensorflow as tf
from tensorflow.keras.layers import (
    Layer, Conv2D, LayerNormalization, Activation, Dense
)
import numpy as np

@tf.keras.utils.register_keras_serializable(package='HologramDenoiser')
class PerImageMeanScale(Layer):
    """Normalize by each image mean and return the normalized image and corresponding scale."""

    def __init__(self, eps, **kwargs):
        super().__init__(**kwargs)
        self.eps = eps

    def call(self, x):
        x_f32 = tf.cast(x, tf.float32)
        scale = tf.reduce_mean(x_f32, axis=[1, 2, 3], keepdims=True)
        scale = tf.maximum(scale, tf.cast(self.eps, tf.float32))
        x_norm = x_f32 / scale
        return x_norm, scale

    def get_config(self):
        config = super().get_config()
        config.update({'eps': self.eps})
        return config


@tf.keras.utils.register_keras_serializable(package='HologramDenoiser')
class RestoreImageScale(Layer):
    """Scale normalized-domain output back to each image original dose scale."""

    def call(self, inputs):
        x_norm, scale = inputs
        x_norm = tf.cast(x_norm, tf.float32)
        scale = tf.cast(scale, tf.float32)
        return x_norm * scale


# Automatic sideband-detection module

def detect_sideband_fn(hologram,
                       min_radius_ratio,
                       max_radius_ratio,
                       fixed_radius_ratio,
                       max_radius_to_distance_ratio,
                       search_region_ratio):

    hologram_f32 = tf.cast(hologram, tf.float32)

    shape = tf.shape(hologram_f32)
    batch_size = shape[0]
    h, w = shape[1], shape[2]
    h_f, w_f = tf.cast(h, tf.float32), tf.cast(w, tf.float32)
    cy, cx = h_f / 2.0, w_f / 2.0
    min_size = tf.minimum(h_f, w_f)

    images = hologram_f32[..., 0]
    fft = tf.signal.fft2d(tf.cast(images, tf.complex64))
    fft_shift = tf.signal.fftshift(fft)
    magnitude = tf.abs(fft_shift)
    log_magnitude = tf.math.log(magnitude + 1e-8)

    y_coords = tf.cast(tf.range(h), tf.float32) - cy
    x_coords = tf.cast(tf.range(w), tf.float32) - cx
    xx, yy = tf.meshgrid(x_coords, y_coords)
    radius = tf.sqrt(yy**2 + xx**2)

    min_r = min_size * min_radius_ratio
    max_r = min_size * max_radius_ratio
    ring_mask = tf.logical_and(radius > min_r, radius < max_r)
    center_exclusion = radius > min_size * 0.08
    valid_mask = tf.logical_and(ring_mask, center_exclusion)
    valid_mask_f = tf.cast(valid_mask, tf.float32)

    valid_mask_batch = tf.expand_dims(valid_mask_f, 0)
    masked_log_mag = log_magnitude * valid_mask_batch + (-1e10) * (1.0 - valid_mask_batch)

    flat_mag = tf.reshape(masked_log_mag, [batch_size, -1])
    num_valid = tf.reduce_sum(valid_mask_f)
    k = tf.cast(num_valid * 0.05, tf.int32)
    k = tf.maximum(k, 1)

    top_values, _ = tf.nn.top_k(flat_mag, k=k)
    threshold = top_values[:, -1]
    threshold = tf.reshape(threshold, [batch_size, 1, 1])

    peaks_mask = tf.logical_and(
        tf.expand_dims(valid_mask, 0),
        log_magnitude > threshold
    )
    peaks_mask_f = tf.cast(peaks_mask, tf.float32)

    weighted_mag = magnitude * peaks_mask_f

    flat_weighted = tf.reshape(weighted_mag, [batch_size, -1])
    max_indices = tf.argmax(flat_weighted, axis=1, output_type=tf.int32)

    max_y_idx = max_indices // w
    max_x_idx = max_indices % w

    peak_y = tf.cast(max_y_idx, tf.float32) - cy
    peak_x = tf.cast(max_x_idx, tf.float32) - cx

    max_mag = tf.reduce_max(flat_weighted, axis=1)
    mean_mag = tf.reduce_mean(magnitude, axis=[1, 2])
    confidence = tf.minimum(max_mag / (mean_mag + 1e-8) / 100.0, 1.0)

    has_peak = tf.reduce_sum(peaks_mask_f, axis=[1, 2]) > 0
    has_peak_f = tf.cast(has_peak, tf.float32)

    fallback_y = -h_f / 4.0
    fallback_x = 0.0

    peak_y = peak_y * has_peak_f + fallback_y * (1.0 - has_peak_f)
    peak_x = peak_x * has_peak_f + fallback_x * (1.0 - has_peak_f)
    confidence = confidence * has_peak_f

    sb_dist = tf.sqrt(peak_y**2 + peak_x**2)

    peak_y_exp = tf.reshape(peak_y, [batch_size, 1, 1])
    peak_x_exp = tf.reshape(peak_x, [batch_size, 1, 1])
    yy_batch = tf.expand_dims(yy, 0)
    xx_batch = tf.expand_dims(xx, 0)
    dist_to_peak = tf.sqrt((yy_batch - peak_y_exp)**2 + (xx_batch - peak_x_exp)**2)

    batch_indices = tf.range(batch_size)
    peak_indices = tf.stack([
        batch_indices,
        tf.clip_by_value(tf.cast(peak_y + cy, tf.int32), 0, h - 1),
        tf.clip_by_value(tf.cast(peak_x + cx, tf.int32), 0, w - 1)
    ], axis=1)
    peak_mag = tf.gather_nd(magnitude, peak_indices)
    peak_mag = tf.reshape(peak_mag, [batch_size, 1, 1])

    search_r = min_size * search_region_ratio
    near_mask = dist_to_peak < search_r
    above_half = magnitude > (peak_mag / 2.0)
    region = tf.logical_and(near_mask, above_half)
    region_f = tf.cast(region, tf.float32)

    dists_masked = dist_to_peak * region_f
    hw_radius = tf.reduce_max(dists_masked, axis=[1, 2])

    default_radius = min_size * 0.08
    hw_radius = tf.where(hw_radius > 0, hw_radius, tf.ones_like(hw_radius) * default_radius)

    est_radius = tf.minimum(hw_radius, sb_dist * max_radius_to_distance_ratio)
    est_radius = tf.minimum(est_radius, min_size * fixed_radius_ratio)
    est_radius = tf.clip_by_value(est_radius, min_size * 0.03, min_size * 0.18)

    peak_position = tf.stack([peak_y, peak_x], axis=1)

    return peak_position, confidence, est_radius


def generate_sideband_mask_fn(hologram, peak_position, confidence, estimated_radius,
                              fallback_radius_ratio, dc_radius_ratio):
    """
    Generate centered soft frequency-domain masks, including sideband, conjugate sideband, and DC.
    """
    input_dtype = hologram.dtype

    hologram_f32 = tf.cast(hologram, tf.float32)
    peak_pos_f32 = tf.cast(peak_position, tf.float32)
    conf_f32 = tf.cast(confidence, tf.float32)
    radius_f32 = tf.cast(estimated_radius, tf.float32)

    shape = tf.shape(hologram_f32)
    h, w = shape[1], shape[2]
    h_f, w_f = tf.cast(h, tf.float32), tf.cast(w, tf.float32)
    min_size = tf.minimum(h_f, w_f)
    cy, cx = h_f / 2.0, w_f / 2.0

    y_coords = tf.cast(tf.range(h), tf.float32) - cy
    x_coords = tf.cast(tf.range(w), tf.float32) - cx
    yy, xx = tf.meshgrid(y_coords, x_coords, indexing='ij')
    yy = tf.expand_dims(yy, 0)
    xx = tf.expand_dims(xx, 0)

    peak_y = tf.reshape(peak_pos_f32[:, 0], [-1, 1, 1])
    peak_x = tf.reshape(peak_pos_f32[:, 1], [-1, 1, 1])
    conf_exp = tf.reshape(conf_f32, [-1, 1, 1])
    radius = tf.reshape(radius_f32, [-1, 1, 1])

    sb_dist = tf.sqrt(peak_y**2 + peak_x**2)
    max_by_dist = sb_dist * 0.30
    radius = tf.minimum(radius, max_by_dist)

    fallback = tf.minimum(min_size * fallback_radius_ratio, max_by_dist)
    eff_radius = radius * conf_exp + fallback * (1.0 - conf_exp)
    eff_radius = tf.maximum(eff_radius, 1.0)

    dist_sb = tf.sqrt((yy - peak_y)**2 + (xx - peak_x)**2)
    sb_mask = tf.exp(-(dist_sb**2) / (2.0 * eff_radius**2))

    dist_conj = tf.sqrt((yy + peak_y)**2 + (xx + peak_x)**2)
    conj_mask = tf.exp(-(dist_conj**2) / (2.0 * eff_radius**2))

    dc_r = tf.maximum(min_size * dc_radius_ratio, 1.0)
    dist_dc = tf.sqrt(yy**2 + xx**2)
    dc_mask = tf.exp(-(dist_dc**2) / (2.0 * dc_r**2))

    combined = tf.maximum(tf.maximum(sb_mask, conj_mask), dc_mask)

    return (tf.cast(sb_mask, input_dtype),
            tf.cast(conj_mask, input_dtype),
            tf.cast(combined, input_dtype))


@tf.keras.utils.register_keras_serializable(package='HologramDenoiser')
class AutoSidebandDetector(Layer):
    """Automatic sideband-detection layer"""
    def __init__(self,
                 min_radius_ratio,
                 max_radius_ratio,
                 fixed_radius_ratio,
                 max_radius_to_distance_ratio,
                 search_region_ratio,
                 **kwargs):
        super().__init__(**kwargs)
        self.min_radius_ratio = min_radius_ratio
        self.max_radius_ratio = max_radius_ratio
        self.fixed_radius_ratio = fixed_radius_ratio
        self.max_radius_to_distance_ratio = max_radius_to_distance_ratio
        self.search_region_ratio = search_region_ratio

    def call(self, hologram):
        if len(hologram.shape) == 3:
            hologram = tf.expand_dims(hologram, -1)
        return detect_sideband_fn(
            hologram,
            min_radius_ratio=self.min_radius_ratio,
            max_radius_ratio=self.max_radius_ratio,
            fixed_radius_ratio=self.fixed_radius_ratio,
            max_radius_to_distance_ratio=self.max_radius_to_distance_ratio,
            search_region_ratio=self.search_region_ratio
        )

    def get_config(self):
        config = super().get_config()
        config.update({
            'min_radius_ratio': self.min_radius_ratio,
            'max_radius_ratio': self.max_radius_ratio,
            'fixed_radius_ratio': self.fixed_radius_ratio,
            'max_radius_to_distance_ratio': self.max_radius_to_distance_ratio,
            'search_region_ratio': self.search_region_ratio,
        })
        return config


@tf.keras.utils.register_keras_serializable(package='HologramDenoiser')
class SidebandMaskGenerator(Layer):
    """Sideband mask generator"""
    def __init__(self,
                 fallback_radius_ratio,
                 dc_radius_ratio,
                 **kwargs):
        super().__init__(**kwargs)
        self.fallback_radius_ratio = fallback_radius_ratio
        self.dc_radius_ratio = dc_radius_ratio

    def call(self, hologram, peak_position, confidence, estimated_radius):
        if len(hologram.shape) == 3:
            hologram = tf.expand_dims(hologram, -1)
        return generate_sideband_mask_fn(
            hologram,
            peak_position,
            confidence,
            estimated_radius,
            fallback_radius_ratio=self.fallback_radius_ratio,
            dc_radius_ratio=self.dc_radius_ratio
        )

    def get_config(self):
        config = super().get_config()
        config.update({
            'fallback_radius_ratio': self.fallback_radius_ratio,
            'dc_radius_ratio': self.dc_radius_ratio,
        })
        return config



@tf.keras.utils.register_keras_serializable(package='HologramDenoiser')
class FourierUnit(Layer):
    """
    Fourier unit: spectral transform with two switchable modes
    spectral_mode='residual' (default): sideband-aware residual-linear variant:
        Input spectrum concatenates [real, imag, mask], but does not directly reconstruct the full spectrum or apply
        ReLU to real/imag in the frequency domain. This layer predicts only a small linear frequency-domain residual:
            F_out = F_in + gamma * delta_F
        This uses the original carrier/sideband spectrum as an anchor, reducing the risk that strong fringes passing through frequency-domain nonlinearities
        produce harmonics, intermodulation, and low/mid-frequency petal residuals.
    spectral_mode='full':
        phi = 1x1 Conv - LN - ReLU, reconstructing the full spectrum directly from [real, imag(, mask)],
        without preserving the original spectral anchor. This is more expressive but more likely to produce harmonics for strong carrier fringes.
    use_mask_channel: whether to concatenate the sideband mask as an extra input channel into spectral features.
    """

    def __init__(self, channels, gamma_init, spectral_mode, use_mask_channel, **kwargs):
        super().__init__(**kwargs)
        self.channels = channels
        self.gamma_init = gamma_init
        if spectral_mode not in ('residual', 'full'):
            raise ValueError(
                f"Unknown spectral_mode={spectral_mode}; options: residual / full")
        self.spectral_mode = spectral_mode
        self.use_mask_channel = bool(use_mask_channel)

    def build(self, input_shape):
        if self.spectral_mode == 'full':
            self.freq_conv = Conv2D(
                self.channels * 2, 1, padding='same', use_bias=False,
                dtype='float32')
            self.freq_ln = LayerNormalization(epsilon=1e-6, dtype='float32')
        else:
            self.freq_delta = Conv2D(
                self.channels * 2, 1, padding='same', use_bias=False,
                dtype='float32', kernel_initializer='zeros')
            self.gamma = self.add_weight(
                name='freq_residual_gamma', shape=(1,),
                initializer=tf.keras.initializers.Constant(self.gamma_init),
                trainable=True)
        super().build(input_shape)

    def call(self, x, sideband_mask=None, training=None):
        """
        Args:
            x: [B, H, W, C] spatial-domain features
            sideband_mask: [B, H, W] or [B, H, W, 1] frequency-domain sideband mask (optional)
        """
        input_dtype = x.dtype
        x_f32 = tf.cast(x, tf.float32)

        shape = tf.shape(x_f32)
        H, W = shape[1], shape[2]
        sqrt_n = tf.sqrt(tf.cast(H * W, tf.float32))


        x_transposed = tf.transpose(x_f32, [0, 3, 1, 2])
        x_complex = tf.cast(x_transposed, tf.complex64)
        x_freq = tf.signal.fft2d(x_complex) / tf.cast(sqrt_n, tf.complex64)
        x_freq = tf.signal.fftshift(x_freq, axes=(2, 3))

        real = tf.transpose(tf.math.real(x_freq), [0, 2, 3, 1])  # [B, H, W, C]
        imag = tf.transpose(tf.math.imag(x_freq), [0, 2, 3, 1])


        freq_features = tf.concat([real, imag], axis=-1)  # [B, H, W, 2C]

        if self.use_mask_channel:
            if sideband_mask is not None:
                mask = tf.cast(sideband_mask, tf.float32)
                if len(mask.shape) == 3:
                    mask = tf.expand_dims(mask, -1)  # [B, H, W, 1]
                mask = tf.image.resize(mask, [H, W], method='nearest')
            else:

                mask = tf.zeros([shape[0], H, W, 1], dtype=tf.float32)
            freq_features = tf.concat([freq_features, mask], axis=-1)  # [B, H, W, 2C+1]

        if self.spectral_mode == 'full':

            f = tf.nn.relu(self.freq_ln(self.freq_conv(freq_features)))
            real_out, imag_out = tf.split(f, 2, axis=-1)
        else:
            delta = self.freq_delta(freq_features)
            d_real, d_imag = tf.split(delta, 2, axis=-1)
            gamma = tf.cast(self.gamma, tf.float32)
            real_out = real + gamma * d_real
            imag_out = imag + gamma * d_imag


        real_out = tf.transpose(real_out, [0, 3, 1, 2])
        imag_out = tf.transpose(imag_out, [0, 3, 1, 2])

        freq_out = tf.complex(real_out, imag_out)
        freq_out = tf.signal.ifftshift(freq_out, axes=(2, 3))
        spatial_out = tf.signal.ifft2d(freq_out) * tf.cast(sqrt_n, tf.complex64)
        spatial_out = tf.math.real(spatial_out)
        spatial_out = tf.transpose(spatial_out, [0, 2, 3, 1])

        return tf.cast(spatial_out, input_dtype)

    def get_config(self):
        config = super().get_config()
        config.update({
            'channels': self.channels,
            'gamma_init': self.gamma_init,
            'spectral_mode': self.spectral_mode,
            'use_mask_channel': self.use_mask_channel,
        })
        return config


@tf.keras.utils.register_keras_serializable(package='HologramDenoiser')
class SpectralTransformer(Layer):
    """
    Spectral transformer
    v1: FU + LFU in parallel; LFU includes quadrant split/copy plus an internal FourierUnit
    v2: FU only, saving one full FFT/iFFT
        Preserve bottleneck structure (channel reduce -> FU -> channel promote) + residual
    """

    def __init__(self, channels, gamma_init, spectral_mode, use_mask_channel, **kwargs):
        super().__init__(**kwargs)
        self.channels = channels
        self.gamma_init = gamma_init
        self.spectral_mode = spectral_mode
        self.use_mask_channel = use_mask_channel
        self.half_channels = channels // 2

    def build(self, input_shape):
        self.channel_reduce = Conv2D(
            self.half_channels, 1, padding='same', use_bias=False, name='channel_reduce')
        self.bn_reduce = LayerNormalization(epsilon=1e-6, name='bn_reduce')

        self.fu = FourierUnit(self.half_channels, gamma_init=self.gamma_init,
                              spectral_mode=self.spectral_mode,
                              use_mask_channel=self.use_mask_channel, name='fu')

        self.channel_promote = Conv2D(
            self.channels, 1, padding='same', use_bias=False, name='channel_promote')
        self.bn_promote = LayerNormalization(epsilon=1e-6, name='bn_promote')
        super().build(input_shape)

    def call(self, x, sideband_mask=None, training=None):
        residual = x

        x = self.channel_reduce(x)
        x = self.bn_reduce(x, training=training)
        x = tf.nn.relu(x)

        x = self.fu(x, sideband_mask=sideband_mask, training=training)

        x = self.channel_promote(x)
        x = self.bn_promote(x, training=training)

        x = x + residual
        return x

    def get_config(self):
        config = super().get_config()
        config.update({'channels': self.channels, 'gamma_init': self.gamma_init,
                       'spectral_mode': self.spectral_mode,
                       'use_mask_channel': self.use_mask_channel})
        return config



@tf.keras.utils.register_keras_serializable(package='HologramDenoiser')
class FFCBlock(Layer):
    """
    Fast Fourier convolution block
    """

    def __init__(self, channels, ratio_global, gamma_init, spectral_mode,
                 use_mask_channel, **kwargs):
        super().__init__(**kwargs)
        self.channels = channels
        self.ratio_global = ratio_global
        self.gamma_init = gamma_init
        self.spectral_mode = spectral_mode
        self.use_mask_channel = use_mask_channel
        self.local_channels = int(channels * (1 - ratio_global))
        self.global_channels = int(channels * ratio_global)

    def build(self, input_shape):
        self.local_conv = Conv2D(
            self.local_channels, 3, padding='same', use_bias=False, name='local_conv')
        self.local_bn = LayerNormalization(epsilon=1e-6, name='local_bn')

        self.spectral_transformer = SpectralTransformer(
            self.global_channels, gamma_init=self.gamma_init,
            spectral_mode=self.spectral_mode,
            use_mask_channel=self.use_mask_channel,
            name='spectral_transformer')

        self.g2l = Conv2D(self.local_channels, 1, padding='same', use_bias=False, name='g2l')
        self.l2g = Conv2D(self.global_channels, 1, padding='same', use_bias=False, name='l2g')

        self.bn_local_out = LayerNormalization(epsilon=1e-6, name='bn_local_out')
        self.bn_global_out = LayerNormalization(epsilon=1e-6, name='bn_global_out')
        super().build(input_shape)

    def call(self, x, sideband_mask=None, training=None):
        x_local = x[..., :self.local_channels]
        x_global = x[..., self.local_channels:self.local_channels + self.global_channels]

        y_l2l = tf.nn.relu(self.local_bn(self.local_conv(x_local), training=training))

        # [P1-1] Pass mask into SpectralTransformer
        y_g2g = self.spectral_transformer(x_global, sideband_mask=sideband_mask, training=training)

        y_g2l = self.g2l(x_global)
        y_l2g = self.l2g(x_local)

        y_local = tf.nn.relu(self.bn_local_out(y_l2l + y_g2l, training=training))
        y_global = tf.nn.relu(self.bn_global_out(y_g2g + y_l2g, training=training))

        y_out = tf.concat([y_local, y_global], axis=-1)

        if x.shape[-1] == y_out.shape[-1]:
            y_out = y_out + x
        return y_out

    def get_config(self):
        config = super().get_config()
        config.update({
            'channels': self.channels,
            'ratio_global': self.ratio_global,
            'gamma_init': self.gamma_init,
            'spectral_mode': self.spectral_mode,
            'use_mask_channel': self.use_mask_channel,
        })
        return config


@tf.keras.utils.register_keras_serializable(package='HologramDenoiser')
class ConvResidualBlock(Layer):
    """Lightweight spatial residual block for shallow high-resolution layers to avoid repeated FFTs at 512/256."""
    def __init__(self, channels, **kwargs):
        super().__init__(**kwargs)
        self.channels = channels

    def build(self, input_shape):
        self.conv1 = Conv2D(self.channels, 3, padding='same', use_bias=False, name='conv1')
        self.bn1 = LayerNormalization(epsilon=1e-6, name='bn1')
        self.conv2 = Conv2D(self.channels, 3, padding='same', use_bias=False, name='conv2')
        self.bn2 = LayerNormalization(epsilon=1e-6, name='bn2')
        super().build(input_shape)

    def call(self, x, training=None):
        residual = x
        x = self.conv1(x)
        x = self.bn1(x, training=training)
        x = tf.nn.relu(x)
        x = self.conv2(x)
        x = self.bn2(x, training=training)
        if residual.shape[-1] == x.shape[-1]:
            x = x + residual
        return tf.nn.relu(x)

    def get_config(self):
        config = super().get_config()
        config.update({'channels': self.channels})
        return config


# Downsampling

@tf.keras.utils.register_keras_serializable(package='HologramDenoiser')
class AntialiasDownsample(Layer):
    """
    Anti-aliased downsampling with switchable single-/dual-branch paths

    use_freq_lowpass=False (learnable_blur):
        Learnable spatial blur only (softmax-normalized Gaussian kernel) + stride-2 convolution.

    use_freq_lowpass=True (learnable_double_blur):
        Spatial blur and frequency-domain radial low-pass run as two parallel branches, are weighted and fused, then fed into
        stride-2 convolution.

    Adaptive cutoff: if carrier_freq_ratio is provided (carrier-frequency to Nyquist ratio),
           the frequency-domain low-pass cutoff is automatically set to min(freq_cutoff_ratio,
           1/(2*carrier_freq_ratio)) so carrier information does not alias after downsampling.
    """

    def __init__(self, out_channels, blur_kernel_size,
                 use_freq_lowpass, freq_cutoff_ratio, freq_transition_ratio,
                 learnable_fusion, carrier_freq_ratio, **kwargs):
        super().__init__(**kwargs)
        self.out_channels = out_channels
        self.blur_kernel_size = blur_kernel_size
        self.use_freq_lowpass = bool(use_freq_lowpass)
        self.freq_cutoff_ratio = freq_cutoff_ratio
        self.freq_transition_ratio = freq_transition_ratio
        self.learnable_fusion = bool(learnable_fusion)
        self.carrier_freq_ratio = carrier_freq_ratio


    MIN_SIZE_FOR_FREQ = 16

    def _radial_lowpass_mask(self, H, W):
        """Build a centered radial low-pass mask; sigmoid transition suppresses ringing from an ideal rectangular window."""
        h_f = tf.cast(H, tf.float32)
        w_f = tf.cast(W, tf.float32)
        fy = (tf.range(H, dtype=tf.float32) - h_f / 2.0) / (h_f / 2.0)   # normalized to [-1, 1]
        fx = (tf.range(W, dtype=tf.float32) - w_f / 2.0) / (w_f / 2.0)
        YY, XX = tf.meshgrid(fy, fx, indexing='ij')
        r = tf.sqrt(YY ** 2 + XX ** 2)

        cutoff = tf.constant(self.freq_cutoff_ratio, tf.float32)
        if self.carrier_freq_ratio is not None:
            cutoff = tf.minimum(
                cutoff, 1.0 / (2.0 * tf.constant(self.carrier_freq_ratio, tf.float32)))
        t = tf.constant(self.freq_transition_ratio, tf.float32) + 1e-6
        return tf.sigmoid((cutoff - r) / t)

    def _apply_freq_lowpass(self, x_f32):
        """Frequency-domain radial low-pass branch. Use float32 throughout because fp16 Fourier coefficients may overflow."""
        xt = tf.transpose(x_f32, [0, 3, 1, 2])
        X = tf.signal.fftshift(tf.signal.fft2d(tf.cast(xt, tf.complex64)), axes=(2, 3))
        shape = tf.shape(xt)
        H, W = shape[2], shape[3]
        m = tf.cast(self._radial_lowpass_mask(H, W), tf.complex64)
        X = X * m[tf.newaxis, tf.newaxis, :, :]
        y = tf.math.real(tf.signal.ifft2d(tf.signal.ifftshift(X, axes=(2, 3))))
        return tf.transpose(y, [0, 2, 3, 1])

    def build(self, input_shape):
        k = self.blur_kernel_size
        sigma = k / 4.0
        ax = np.arange(-k // 2 + 1., k // 2 + 1.)
        xx, yy = np.meshgrid(ax, ax)
        initial_kernel = np.exp(-(xx**2 + yy**2) / (2. * sigma**2))
        initial_kernel = initial_kernel / np.sum(initial_kernel)
        initial_logits = np.log(initial_kernel + 1e-8)

        self.blur_kernel_logits = self.add_weight(
            name='blur_kernel_logits',
            shape=(k, k),
            initializer=tf.keras.initializers.Constant(initial_logits),
            trainable=True
        )

        if self.use_freq_lowpass:

            self.freq_spatial_balance = self.add_weight(
                name='freq_spatial_balance', shape=(2,),
                initializer=tf.keras.initializers.Constant([0.0, 0.0]),
                trainable=self.learnable_fusion)

        self.downsample_conv = Conv2D(
            self.out_channels, 3, strides=2, padding='same', use_bias=False)
        self.bn = LayerNormalization(epsilon=1e-6)
        super().build(input_shape)

    def call(self, x, training=None):
        input_dtype = x.dtype
        x_f32 = tf.cast(x, tf.float32)

        # Learnable blur kernel (softmax)
        logits_f32 = tf.cast(self.blur_kernel_logits, tf.float32)
        kernel = tf.nn.softmax(tf.reshape(logits_f32, [-1]))
        kernel = tf.reshape(kernel, [self.blur_kernel_size, self.blur_kernel_size])

        channels = tf.shape(x_f32)[-1]
        kernel_expanded = kernel[:, :, tf.newaxis, tf.newaxis]
        kernel_expanded = tf.tile(kernel_expanded, [1, 1, channels, 1])

        x_spatial = tf.nn.depthwise_conv2d(
            x_f32, kernel_expanded, strides=[1, 1, 1, 1], padding='SAME')

        if self.use_freq_lowpass:
            static_h = x.shape[1]
            static_w = x.shape[2]
            too_small = (
                (static_h is not None and static_h < self.MIN_SIZE_FOR_FREQ) or
                (static_w is not None and static_w < self.MIN_SIZE_FOR_FREQ))
            if too_small:
                # Deep feature maps are too small for meaningful frequency-domain low-pass filtering; fall back to one branch
                x_pre = x_spatial
            else:
                x_freq = self._apply_freq_lowpass(x_f32)
                if self.learnable_fusion:
                    w = tf.nn.softmax(tf.cast(self.freq_spatial_balance, tf.float32))
                else:
                    w = tf.constant([0.5, 0.5], dtype=tf.float32)
                x_pre = w[0] * x_spatial + w[1] * x_freq
        else:
            x_pre = x_spatial

        x_pre = tf.cast(x_pre, input_dtype)

        out = self.downsample_conv(x_pre)
        out = self.bn(out, training=training)
        out = tf.nn.relu(out)
        return out

    def get_config(self):
        config = super().get_config()
        config.update({
            'out_channels': self.out_channels,
            'blur_kernel_size': self.blur_kernel_size,
            'use_freq_lowpass': self.use_freq_lowpass,
            'freq_cutoff_ratio': self.freq_cutoff_ratio,
            'freq_transition_ratio': self.freq_transition_ratio,
            'learnable_fusion': self.learnable_fusion,
            'carrier_freq_ratio': self.carrier_freq_ratio,
        })
        return config


@tf.keras.utils.register_keras_serializable(package='HologramDenoiser')
class AntialiasUpsample(Layer):
    """Anti-aliased upsampling (unchanged)"""

    def __init__(self, out_channels, **kwargs):
        super().__init__(**kwargs)
        self.out_channels = out_channels
        self._blur_kernel_np = np.array([
            [1., 2., 1.],
            [2., 4., 2.],
            [1., 2., 1.]
        ], dtype=np.float32) / 16.0

    def build(self, input_shape):
        self.conv = Conv2D(self.out_channels, 3, padding='same')
        self.bn = LayerNormalization(epsilon=1e-6)
        super().build(input_shape)

    def call(self, x, training=None):
        input_dtype = x.dtype
        shape = tf.shape(x)
        x_up = tf.image.resize(x, [shape[1] * 2, shape[2] * 2], method='bilinear')
        x_up = tf.cast(x_up, input_dtype)

        x_f32 = tf.cast(x_up, tf.float32)
        channels = tf.shape(x_f32)[-1]
        blur_kernel = tf.constant(self._blur_kernel_np, dtype=tf.float32)
        kernel_expanded = blur_kernel[:, :, tf.newaxis, tf.newaxis]
        kernel_expanded = tf.tile(kernel_expanded, [1, 1, channels, 1])
        x_smoothed = tf.nn.depthwise_conv2d(
            x_f32, kernel_expanded, strides=[1, 1, 1, 1], padding='SAME')
        x_up = tf.cast(x_smoothed, input_dtype)

        out = self.conv(x_up)
        out = self.bn(out, training=training)
        out = tf.nn.gelu(out)
        return out

    def get_config(self):
        config = super().get_config()
        config.update({'out_channels': self.out_channels})
        return config


# Sampling-kernel utilities
def gaussian_kernel_np(k):
    """Generate a kxk normalized Gaussian kernel, sigma = k/4"""
    sigma = k / 4.0
    ax = np.arange(-k // 2 + 1.0, k // 2 + 1.0)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    kernel = kernel / np.sum(kernel)
    return kernel.astype(np.float32)


def binomial_kernel_np(k):
    """
    Generate a kxk normalized binomial kernel, k in {3, 5, 7, 9}.

    """
    if k == 3:
        coeff = np.array([1.0, 2.0, 1.0], dtype=np.float32)
    elif k == 5:
        coeff = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32)
    elif k == 7:
        coeff = np.array([1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0], dtype=np.float32)
    elif k == 9:
        coeff = np.array([1.0, 8.0, 28.0, 56.0, 70.0, 56.0, 28.0, 8.0, 1.0], dtype=np.float32)
    else:
        raise ValueError(f"Unsupported binomial kernel size: {k} (supported only 3 / 5 / 7 / 9)")
    kernel = np.outer(coeff, coeff)
    kernel = kernel / np.sum(kernel)
    return kernel.astype(np.float32)


def depthwise_blur(x, kernel_np, padding_mode):
    """
    Apply a fixed blur kernel independently to each channel.

    padding_mode:
      - "SAME"    : zero padding; outside the image is treated as 0 at boundaries
      - "REFLECT" : reflection padding to avoid artificial low frequencies introduced by zero padding at boundaries

    [Constraint] REFLECT requires pad <= dim-1, so the feature-map side length must be >= kernel_size//2 + 1.
           kernel_size=7 requires each feature map entering this layer to have at least 4 px.
    """
    x_f32 = tf.cast(x, tf.float32)
    channels = x_f32.shape[-1]          
    kernel = tf.constant(kernel_np, dtype=tf.float32)
    kernel = kernel[:, :, tf.newaxis, tf.newaxis]
    kernel = tf.tile(kernel, [1, 1, channels, 1])

    padding_mode = str(padding_mode).upper()
    if padding_mode == "REFLECT":
        pad = int(kernel_np.shape[0] // 2)
        x_f32 = tf.pad(x_f32, [[0, 0], [pad, pad], [pad, pad], [0, 0]], mode="REFLECT")
        padding = "VALID"
    elif padding_mode == "SAME":
        padding = "SAME"
    else:
        raise ValueError(f"Unsupported padding_mode: {padding_mode} (supported only SAME / REFLECT)")

    return tf.nn.depthwise_conv2d(x_f32, kernel, strides=[1, 1, 1, 1], padding=padding)

# Optional downsampling implementations
@tf.keras.utils.register_keras_serializable(package='HologramDenoiser')
class FixedBlurDownsample(Layer):
    """Same order as current downsampling, but the Gaussian prefilter kernel is frozen (not learnable)."""

    def __init__(self, out_channels, blur_kernel_size, padding_mode, **kwargs):
        super().__init__(**kwargs)
        self.out_channels = out_channels
        self.blur_kernel_size = blur_kernel_size
        self.padding_mode = padding_mode
        self._kernel_np = gaussian_kernel_np(blur_kernel_size)

    def build(self, input_shape):
        self.downsample_conv = Conv2D(
            self.out_channels, 3, strides=2, padding="same", use_bias=False)
        self.bn = LayerNormalization(epsilon=1e-6)
        super().build(input_shape)

    def call(self, x, training=None):
        input_dtype = x.dtype
        x_blurred = depthwise_blur(x, self._kernel_np, self.padding_mode)
        x_blurred = tf.cast(x_blurred, input_dtype)
        out = self.downsample_conv(x_blurred)
        out = self.bn(out, training=training)
        return tf.nn.relu(out)

    def get_config(self):
        config = super().get_config()
        config.update({
            "out_channels": self.out_channels,
            "blur_kernel_size": self.blur_kernel_size,
            "padding_mode": self.padding_mode,
        })
        return config


@tf.keras.utils.register_keras_serializable(package='HologramDenoiser')
class NoPreblurDownsample(Layer):
    """Negative control: downsample directly with a trainable stride-2 convolution, without any anti-aliasing prefilter."""

    def __init__(self, out_channels, blur_kernel_size, **kwargs):
        super().__init__(**kwargs)
        self.out_channels = out_channels
        self.blur_kernel_size = blur_kernel_size

    def build(self, input_shape):
        self.downsample_conv = Conv2D(
            self.out_channels, 3, strides=2, padding="same", use_bias=False)
        self.bn = LayerNormalization(epsilon=1e-6)
        super().build(input_shape)

    def call(self, x, training=None):
        out = self.downsample_conv(x)
        out = self.bn(out, training=training)
        return tf.nn.relu(out)

    def get_config(self):
        config = super().get_config()
        config.update({
            "out_channels": self.out_channels,
            "blur_kernel_size": self.blur_kernel_size,
        })
        return config


@tf.keras.utils.register_keras_serializable(package='HologramDenoiser')
class StrictLowpassDownsample(Layer):
    """
    First apply channel projection at full resolution, then fixed reflection-padded low-pass filtering, then explicit subsampling.
    """

    def __init__(self, out_channels, blur_kernel_size, padding_mode, **kwargs):
        super().__init__(**kwargs)
        self.out_channels = out_channels
        self.blur_kernel_size = blur_kernel_size
        self.padding_mode = padding_mode
        self._kernel_np = binomial_kernel_np(blur_kernel_size)

    def build(self, input_shape):
        self.project = Conv2D(self.out_channels, 3, strides=1, padding="same", use_bias=False)
        self.bn = LayerNormalization(epsilon=1e-6)
        super().build(input_shape)

    def call(self, x, training=None):
        input_dtype = x.dtype
        x_proj = self.project(x)
        x_smooth = depthwise_blur(x_proj, self._kernel_np, self.padding_mode)
        x_decimated = x_smooth[:, ::2, ::2, :]
        x_decimated = tf.cast(x_decimated, input_dtype)
        out = self.bn(x_decimated, training=training)
        return tf.nn.relu(out)

    def get_config(self):
        config = super().get_config()
        config.update({
            "out_channels": self.out_channels,
            "blur_kernel_size": self.blur_kernel_size,
            "padding_mode": self.padding_mode,
        })
        return config


# Optional upsampling implementations
@tf.keras.utils.register_keras_serializable(package='HologramDenoiser')
class ReflectBlurUpsample(Layer):
    """Use reflection padding for post-interpolation smoothing."""

    def __init__(self, out_channels, blur_kernel_size, **kwargs):
        super().__init__(**kwargs)
        self.out_channels = out_channels
        self.blur_kernel_size = blur_kernel_size
        self._kernel_np = binomial_kernel_np(blur_kernel_size)

    def build(self, input_shape):
        self.conv = Conv2D(self.out_channels, 3, padding="same")
        self.bn = LayerNormalization(epsilon=1e-6)
        super().build(input_shape)

    def call(self, x, training=None):
        input_dtype = x.dtype
        shape = tf.shape(x)
        x_up = tf.image.resize(x, [shape[1] * 2, shape[2] * 2], method="bilinear")
        x_smooth = depthwise_blur(x_up, self._kernel_np, "REFLECT")
        x_smooth = tf.cast(x_smooth, input_dtype)
        out = self.conv(x_smooth)
        out = self.bn(out, training=training)
        return tf.nn.gelu(out)

    def get_config(self):
        config = super().get_config()
        config.update({
            "out_channels": self.out_channels,
            "blur_kernel_size": self.blur_kernel_size,
        })
        return config


@tf.keras.utils.register_keras_serializable(package='HologramDenoiser')
class BilinearOnlyUpsample(Layer):
    """Bilinear interpolation plus convolution only, with no post-interpolation smoothing."""

    def __init__(self, out_channels, **kwargs):
        super().__init__(**kwargs)
        self.out_channels = out_channels

    def build(self, input_shape):
        self.conv = Conv2D(self.out_channels, 3, padding="same")
        self.bn = LayerNormalization(epsilon=1e-6)
        super().build(input_shape)

    def call(self, x, training=None):
        input_dtype = x.dtype
        shape = tf.shape(x)
        x_up = tf.image.resize(x, [shape[1] * 2, shape[2] * 2], method="bilinear")
        # tf.image.resize always returns float32; explicitly cast back to the input dtype under mixed precision
        x_up = tf.cast(x_up, input_dtype)
        out = self.conv(x_up)
        out = self.bn(out, training=training)
        return tf.nn.gelu(out)

    def get_config(self):
        config = super().get_config()
        config.update({'out_channels': self.out_channels})
        return config



DOWNSAMPLE_REGISTRY = {
    'learnable_blur': {                        # learnable softmax Gaussian kernel + stride-2 convolution (single branch)
        'cls': AntialiasDownsample,
        'defaults': {'use_freq_lowpass': False},
        'allowed': ('blur_kernel_size', 'use_freq_lowpass', 'freq_cutoff_ratio',
                    'freq_transition_ratio', 'learnable_fusion', 'carrier_freq_ratio'),
    },
    'learnable_double_blur': {                 # dual branch: spatial blur || frequency-domain radial low-pass, learnable fusion
        'cls': AntialiasDownsample,
        'defaults': {'use_freq_lowpass': True},
        'allowed': ('blur_kernel_size', 'use_freq_lowpass', 'freq_cutoff_ratio',
                    'freq_transition_ratio', 'learnable_fusion', 'carrier_freq_ratio'),
    },
    'fixed_blur': {                            # frozen Gaussian prefilter + stride-2 convolution
        'cls': FixedBlurDownsample,
        'defaults': {'padding_mode': 'SAME'},
        'allowed': ('blur_kernel_size', 'padding_mode'),
    },
    'no_preblur': {                            # negative control: no prefilter
        'cls': NoPreblurDownsample,
        'defaults': {},
        'allowed': ('blur_kernel_size',),
    },
    'strict_lowpass': {                        # full-resolution projection -> fixed binomial low-pass -> explicit subsampling
        'cls': StrictLowpassDownsample,
        'defaults': {'blur_kernel_size': 7, 'padding_mode': 'REFLECT'},
        'allowed': ('blur_kernel_size', 'padding_mode'),
    },
}

UPSAMPLE_REGISTRY = {
    'bilinear_blur':    {'cls': AntialiasUpsample,    # bilinear + SAME binomial 3x3 smoothing
                         'defaults': {}, 'allowed': ()},
    'bilinear_reflect': {'cls': ReflectBlurUpsample,  # bilinear + REFLECT binomial smoothing
                         'defaults': {}, 'allowed': ('blur_kernel_size',)},
    'bilinear_only':    {'cls': BilinearOnlyUpsample,  # negative control: bilinear only, no post-smoothing
                         'defaults': {}, 'allowed': ()},
}



def build_downsample(name, out_channels, global_defaults=None,
                     extra_kwargs=None, layer_name=None):

    if name not in DOWNSAMPLE_REGISTRY:
        raise ValueError(
            f"Unknown downsampling strategy: {name} Available: {list(DOWNSAMPLE_REGISTRY.keys())}")
    spec = DOWNSAMPLE_REGISTRY[name]
    kwargs = {k: v for k, v in (global_defaults or {}).items() if k in spec['allowed']}
    kwargs.update(spec['defaults'])
    for k, v in (extra_kwargs or {}).items():
        if k not in spec['allowed']:
            raise ValueError(
                f"Downsampling strategy {name} does not accept parameter {k} available parameters for this strategy: {spec['allowed']}")
        kwargs[k] = v
    if layer_name is not None:
        kwargs['name'] = layer_name
    return spec['cls'](out_channels=out_channels, **kwargs)


def build_upsample(name, out_channels, blur_kernel_size=None,
                   extra_kwargs=None, layer_name=None):
    if name not in UPSAMPLE_REGISTRY:
        raise ValueError(
            f"Unknown upsampling strategy: {name} Available: {list(UPSAMPLE_REGISTRY.keys())}")
    spec = UPSAMPLE_REGISTRY[name]
    kwargs = dict(spec['defaults'])
    if (blur_kernel_size is not None and 'blur_kernel_size' not in kwargs
            and 'blur_kernel_size' in spec['allowed']):
        kwargs['blur_kernel_size'] = blur_kernel_size
    for k, v in (extra_kwargs or {}).items():
        if k not in spec['allowed']:
            raise ValueError(
                f"Upsampling strategy {name} does not accept parameter {k} available parameters for this strategy: {spec['allowed']}")
        kwargs[k] = v
    if layer_name is not None:
        kwargs['name'] = layer_name
    return spec['cls'](out_channels=out_channels, **kwargs)


@tf.keras.utils.register_keras_serializable(package='HologramDenoiser')
class ImprovedFrequencyAwareOutput_denoise(Layer):
    """Frequency-aware output-fusion layer """

    def __init__(self,
                 initial_phase_protection,
                 sideband_trust,
                 amplitude_preservation,
                 **kwargs):
        super().__init__(**kwargs)
        self.initial_phase_protection = initial_phase_protection
        self.initial_sideband_trust = sideband_trust
        self.initial_amplitude_preservation = amplitude_preservation

    def build(self, input_shape):
        self.background_protection = self.add_weight(
            name='background_protection', shape=(1,),
            initializer=tf.keras.initializers.Constant(self.initial_phase_protection),
            trainable=True,
            constraint=tf.keras.constraints.MinMaxNorm(min_value=0.0, max_value=0.5))

        self.sideband_trust = self.add_weight(
            name='sideband_trust', shape=(1,),
            initializer=tf.keras.initializers.Constant(self.initial_sideband_trust),
            trainable=True,
            constraint=tf.keras.constraints.MinMaxNorm(min_value=0.5, max_value=1.0))

        self.amplitude_preservation = self.add_weight(
            name='amplitude_preservation', shape=(1,),
            initializer=tf.keras.initializers.Constant(self.initial_amplitude_preservation),
            trainable=True,
            constraint=tf.keras.constraints.MinMaxNorm(min_value=0.0, max_value=0.3))
        super().build(input_shape)

    def call(self, denoised, original, sideband_mask):
        mask = tf.cast(sideband_mask, tf.float32)
        if len(mask.shape) == 4:
            mask = mask[..., 0]

        def fused_output():
            denoised_f32 = tf.cast(denoised, tf.float32)
            original_f32 = tf.cast(original, tf.float32)

            denoised_2d = denoised_f32[..., 0]
            original_2d = original_f32[..., 0]

            fft_denoised = tf.signal.fftshift(
                tf.signal.fft2d(tf.cast(denoised_2d, tf.complex64)), axes=[1, 2])
            fft_original = tf.signal.fftshift(
                tf.signal.fft2d(tf.cast(original_2d, tf.complex64)), axes=[1, 2])

            bg_protection = tf.cast(self.background_protection, tf.float32)
            trust = tf.cast(self.sideband_trust, tf.float32)
            amp_pres = tf.cast(self.amplitude_preservation, tf.float32)

            sideband_original_weight = (1.0 - trust) * mask
            background_original_weight = bg_protection * (1.0 - mask)
            original_weight = tf.clip_by_value(
                sideband_original_weight + background_original_weight, 0.0, 0.5)

            ow_c = tf.cast(original_weight, tf.complex64)
            fft_blended = (1.0 - ow_c) * fft_denoised + ow_c * fft_original

            amp_blended = tf.abs(fft_blended)
            amp_original = tf.abs(fft_original)
            phase_blended = tf.math.angle(fft_blended)

            amp_weight = amp_pres * mask
            amp_final = (1.0 - amp_weight) * amp_blended + amp_weight * amp_original

            fft_output = tf.cast(amp_final, tf.complex64) * \
                tf.exp(tf.cast(phase_blended, tf.complex64) * tf.constant(1j, dtype=tf.complex64))

            fft_output = tf.signal.ifftshift(fft_output, axes=[1, 2])
            output = tf.math.real(tf.signal.ifft2d(fft_output))
            output = tf.expand_dims(output, -1)
            return tf.nn.relu(output)

        return tf.cond(
            tf.reduce_max(mask) <= 1e-6,
            lambda: tf.cast(denoised, tf.float32),
            fused_output,
        )

    def get_config(self):
        config = super().get_config()
        config.update({

            'initial_phase_protection': self.initial_phase_protection,
            'sideband_trust': float(self.initial_sideband_trust),
            'amplitude_preservation': float(self.initial_amplitude_preservation),
        })
        return config


@tf.keras.utils.register_keras_serializable(package='HologramDenoiser')
class SidebandAwareFrequencyProcessor(Layer):

    def __init__(self, out_channels, reduction_ratio, **kwargs):
        super().__init__(**kwargs)
        self.out_channels = out_channels
        self.reduction_ratio = reduction_ratio
        self.hidden_dim = max(out_channels // reduction_ratio, 8)

    def build(self, input_shape):
        # ---- Channel-attention branch ----
        self.fc1 = Dense(self.hidden_dim, activation='relu', name='channel_fc1')
        self.fc2 = Dense(self.hidden_dim, activation='relu', name='channel_fc2')
        self.fc_out = Dense(self.out_channels, activation='sigmoid', name='channel_fc_out')

        self.modulation_scale = self.add_weight(
            name='modulation_scale', shape=(1,),
            initializer=tf.keras.initializers.Constant(0.5),
            trainable=True,
            constraint=tf.keras.constraints.MinMaxNorm(min_value=0.0, max_value=2.0))
        self.spatial_conv1 = Conv2D(8, 1, padding='same', activation='relu', name='spatial_conv1')
        self.spatial_conv2 = Conv2D(1, 3, padding='same', activation='sigmoid', name='spatial_conv2')

        super().build(input_shape)

    def call(self, hologram, sideband_mask, training=None):
        # ========== Channel attention ==========
        x_2d = hologram[..., 0]
        x_f32 = tf.cast(x_2d, tf.float32)
        x_fft = tf.signal.fftshift(
            tf.signal.fft2d(tf.cast(x_f32, tf.complex64)), axes=[1, 2])

        amplitude = tf.abs(x_fft)
        phase = tf.math.angle(x_fft)

        mask = tf.cast(sideband_mask, tf.float32)
        if len(mask.shape) == 4:
            mask = mask[..., 0]
        background_mask = 1.0 - mask
        sideband_area = tf.reduce_sum(mask, axis=[1, 2]) + 1e-6
        background_area = tf.reduce_sum(background_mask, axis=[1, 2]) + 1e-6

        sideband_amp_mean = tf.reduce_sum(amplitude * mask, axis=[1, 2]) / sideband_area
        background_amp_mean = tf.reduce_sum(amplitude * background_mask, axis=[1, 2]) / background_area
        amp_ratio = tf.clip_by_value(sideband_amp_mean / (background_amp_mean + 1e-6), 0.0, 100.0)

        sideband_amp_var = (
            tf.reduce_sum(tf.square(amplitude) * mask, axis=[1, 2]) / sideband_area
            - tf.square(sideband_amp_mean)
        )
        sideband_amp_std = tf.sqrt(tf.maximum(sideband_amp_var, 0.0))

        cos_phase = tf.cos(phase)
        sin_phase = tf.sin(phase)
        phase_coherence = tf.sqrt(
            tf.square(tf.reduce_sum(cos_phase * mask, axis=[1, 2]) / sideband_area) +
            tf.square(tf.reduce_sum(sin_phase * mask, axis=[1, 2]) / sideband_area)
        )

        global_amp_max = tf.reduce_max(amplitude, axis=[1, 2])
        global_amp_mean = tf.reduce_mean(amplitude, axis=[1, 2])
        dynamic_range = tf.clip_by_value(global_amp_max / (global_amp_mean + 1e-6), 0.0, 1000.0)

        stats_features = tf.stack([
            tf.math.log1p(sideband_amp_mean),
            tf.math.log1p(background_amp_mean),
            tf.math.log1p(amp_ratio),
            tf.math.log1p(sideband_amp_std),
            phase_coherence,
            tf.math.log1p(dynamic_range) / 10.0
        ], axis=-1)

        h = self.fc1(stats_features)
        h = self.fc2(h)
        channel_attn = self.fc_out(h)
        channel_attn = tf.reshape(channel_attn, [-1, 1, 1, self.out_channels])
        scale = tf.cast(self.modulation_scale, channel_attn.dtype)
        channel_attn = scale * (channel_attn - 0.5) * 2.0 


        mask_4d = tf.expand_dims(mask, -1)  
        spatial_attn = self.spatial_conv1(mask_4d) 
        spatial_attn = self.spatial_conv2(spatial_attn)  

        spatial_attn = spatial_attn * 2.0 - 1.0  

        return channel_attn, spatial_attn

    def get_config(self):
        config = super().get_config()
        config.update({
            'out_channels': self.out_channels,
            'reduction_ratio': self.reduction_ratio,
        })
        return config



@tf.keras.utils.register_keras_serializable(package='HologramDenoiser')
class OptimizedGatedDconvFFN(Layer):

    def __init__(self, embed_dim, mlp_ratio, dropout, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.mlp_ratio = mlp_ratio
        self.dropout_rate = dropout
        self.hidden_dim = int(embed_dim * mlp_ratio)

    def build(self, input_shape):
        from tensorflow.keras.layers import DepthwiseConv2D, Dropout
        self.project_in = Conv2D(self.hidden_dim * 2, 1, use_bias=True)
        self.dwconv = DepthwiseConv2D(kernel_size=3, padding='same', use_bias=True)
        self.project_out = Conv2D(self.embed_dim, 1, use_bias=True)
        self.dropout = Dropout(self.dropout_rate)
        super().build(input_shape)

    def call(self, x, training=None):
        x = self.project_in(x)
        x = self.dwconv(x)
        x1, x2 = tf.split(x, 2, axis=-1)
        x = tf.nn.gelu(x1) * x2
        x = self.project_out(x)
        x = self.dropout(x, training=training)
        return x

    def get_config(self):
        config = super().get_config()
        config.update({
            'embed_dim': self.embed_dim,
            'mlp_ratio': self.mlp_ratio,
            'dropout': self.dropout_rate,
        })
        return config


@tf.keras.utils.register_keras_serializable(package='HologramDenoiser')
class WindowAttention(Layer):
    """Sliding-window attention (overlap + Gaussian blending + reflection padding)"""

    def __init__(self, embed_dim, num_heads, window_size, mlp_ratio, dropout, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.mlp_ratio = mlp_ratio
        self.dropout_rate = dropout
        self.head_dim = embed_dim // num_heads
        self.scale = float(self.head_dim ** -0.5)
        self.stride = window_size // 2

    def build(self, input_shape):
        self.qkv_proj = Dense(self.embed_dim * 3, use_bias=False)
        self.out_proj = Dense(self.embed_dim)

        from tensorflow.keras.layers import LayerNormalization, Dropout
        self.norm1 = LayerNormalization(epsilon=1e-6)
        self.norm2 = LayerNormalization(epsilon=1e-6)

        self.ffn = OptimizedGatedDconvFFN(self.embed_dim, self.mlp_ratio, self.dropout_rate)
        self.attn_dropout = Dropout(self.dropout_rate)

        super().build(input_shape)

    def create_gaussian_weights(self):
        y, x = tf.meshgrid(
            tf.linspace(-1.0, 1.0, self.window_size),
            tf.linspace(-1.0, 1.0, self.window_size)
        )
        d = tf.square(x) + tf.square(y)
        sigma = 0.5
        weights = tf.exp(-d / (2.0 * sigma**2))
        return weights

    def fold_with_gaussian(self, patches, patch_h, patch_w, H, W, B):
        ws = self.window_size
        stride = self.stride
        C = self.embed_dim

        patches = tf.reshape(patches, [B, patch_h, patch_w, ws, ws, C])
        gaussian = self.create_gaussian_weights()
        gaussian = tf.cast(gaussian, patches.dtype)

        pad_h = (patch_h - 1) * stride + ws
        pad_w = (patch_w - 1) * stride + ws

        output = tf.zeros([B, pad_h, pad_w, C], dtype=patches.dtype)
        weight_sum = tf.zeros([B, pad_h, pad_w, 1], dtype=patches.dtype)

        patches_flat = tf.reshape(patches, [B * patch_h * patch_w, ws, ws, C])
        gaussian_exp = tf.reshape(gaussian, [1, ws, ws, 1])
        weighted_patches = patches_flat * gaussian_exp

        batch_idx = tf.repeat(tf.range(B), patch_h * patch_w)
        py_idx = tf.tile(tf.repeat(tf.range(patch_h), patch_w), [B])
        px_idx = tf.tile(tf.range(patch_w), [B * patch_h])

        wy_idx, wx_idx = tf.meshgrid(tf.range(ws), tf.range(ws), indexing='ij')
        wy_idx = tf.reshape(wy_idx, [-1])
        wx_idx = tf.reshape(wx_idx, [-1])

        y_coords = tf.expand_dims(py_idx * stride, 1) + tf.expand_dims(wy_idx, 0)
        x_coords = tf.expand_dims(px_idx * stride, 1) + tf.expand_dims(wx_idx, 0)

        weighted_patches = tf.reshape(weighted_patches, [B * patch_h * patch_w, ws * ws, C])
        gaussian_flat = tf.reshape(gaussian, [ws * ws])

        num_patches = B * patch_h * patch_w
        batch_idx_exp = tf.reshape(tf.repeat(batch_idx, ws * ws), [-1, 1])
        y_coords_flat = tf.reshape(y_coords, [-1, 1])
        x_coords_flat = tf.reshape(x_coords, [-1, 1])

        indices = tf.concat([batch_idx_exp, y_coords_flat, x_coords_flat], axis=1)
        values = tf.reshape(weighted_patches, [-1, C])
        weight_values = tf.tile(gaussian_flat, [num_patches])
        weight_values = tf.reshape(weight_values, [-1, 1])

        output = tf.tensor_scatter_nd_add(output, indices, values)
        weight_sum = tf.tensor_scatter_nd_add(weight_sum, indices, weight_values)

        output = output / (weight_sum + 1e-6)
        output = output[:, :H, :W, :]

        return output

    def sliding_window_attention(self, x, training=None):
        B = tf.shape(x)[0]
        H_orig = tf.shape(x)[1]
        W_orig = tf.shape(x)[2]
        C = self.embed_dim
        ws = self.window_size

        pad_size = ws // 2
        x = tf.pad(x, [[0, 0], [pad_size, pad_size], [pad_size, pad_size], [0, 0]],
                   mode='REFLECT')

        patches = tf.image.extract_patches(
            x,
            sizes=[1, ws, ws, 1],
            strides=[1, self.stride, self.stride, 1],
            rates=[1, 1, 1, 1],
            padding='VALID'
        )

        patch_h = tf.shape(patches)[1]
        patch_w = tf.shape(patches)[2]
        num_windows = patch_h * patch_w
        window_size_sq = ws * ws

        patches = tf.reshape(patches, [B, num_windows, window_size_sq, C])

        qkv = self.qkv_proj(patches)
        qkv = tf.reshape(qkv, [B, num_windows, window_size_sq, 3, self.num_heads, self.head_dim])
        qkv = tf.transpose(qkv, [3, 0, 4, 1, 2, 5])
        q, k, v = qkv[0], qkv[1], qkv[2]

        scale = tf.constant(self.scale, dtype=x.dtype)
        attn = tf.matmul(q, k, transpose_b=True) * scale

        attn = tf.nn.softmax(attn, axis=-1)
        attn = self.attn_dropout(attn, training=training)

        out = tf.matmul(attn, v)
        out = tf.transpose(out, [0, 2, 3, 1, 4])
        out = tf.reshape(out, [B, num_windows, window_size_sq, self.embed_dim])
        out = self.out_proj(out)

        H_padded = H_orig + 2 * pad_size
        W_padded = W_orig + 2 * pad_size
        out = self.fold_with_gaussian(out, patch_h, patch_w, H_padded, W_padded, B)

        out = out[:, pad_size:pad_size + H_orig, pad_size:pad_size + W_orig, :]

        return out

    def call(self, x, training=None):
        shortcut = x
        x = self.norm1(x)
        x = self.sliding_window_attention(x, training)
        x = shortcut + x
        x = x + self.ffn(self.norm2(x), training=training)
        return x

    def get_config(self):
        config = super().get_config()
        config.update({
            'embed_dim': self.embed_dim,
            'num_heads': self.num_heads,
            'window_size': self.window_size,
            'mlp_ratio': self.mlp_ratio,
            'dropout': self.dropout_rate,
        })
        return config


@tf.keras.utils.register_keras_serializable(package='HologramDenoiser')
class WindowAttentionBlock(Layer):
    """Window-attention block wrapper"""

    def __init__(self, dim, num_heads, window_size, shift_size, mlp_ratio, dropout, **kwargs):
        super().__init__(**kwargs)
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        self.dropout_rate = dropout

    def build(self, input_shape):
        self.attention = WindowAttention(
            embed_dim=self.dim,
            num_heads=self.num_heads,
            window_size=self.window_size,
            mlp_ratio=self.mlp_ratio,
            dropout=self.dropout_rate
        )
        super().build(input_shape)

    def call(self, x, training=None):
        if self.shift_size > 0:
            shifted = tf.roll(x, shift=[-self.shift_size, -self.shift_size], axis=[1, 2])
            shifted = self.attention(shifted, training=training)
            return tf.roll(shifted, shift=[self.shift_size, self.shift_size], axis=[1, 2])
        return self.attention(x, training=training)

    def get_config(self):
        config = super().get_config()
        config.update({
            'dim': self.dim,
            'num_heads': self.num_heads,
            'window_size': self.window_size,
            'shift_size': self.shift_size,
            'mlp_ratio': self.mlp_ratio,
            'dropout': self.dropout_rate,
        })
        return config


@tf.keras.utils.register_keras_serializable(package='HologramDenoiser')
class EfficientDecoderCrossAttention(Layer):
    """
    Decoder cross-attention
    SE-style channel gate (GAP + Dense) to reduce compute
    """

    def __init__(self, dim, num_heads, q_downsample, kv_downsample, **kwargs):
        super().__init__(**kwargs)
        self.dim = dim
        self.num_heads = num_heads
        self.q_downsample = q_downsample
        self.kv_downsample = kv_downsample
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

    def build(self, input_shape):
        self.q_proj = Dense(self.dim, use_bias=True)
        self.k_proj = Dense(self.dim, use_bias=True)
        self.v_proj = Dense(self.dim, use_bias=True)
        self.out_proj = Dense(self.dim)

 
        self.se_fc1 = Dense(self.dim // 4, activation='relu', name='se_fc1')
        self.se_fc2 = Dense(self.dim, activation='sigmoid', name='se_fc2')

        from tensorflow.keras.layers import LayerNormalization
        self.norm_q = LayerNormalization(epsilon=1e-6)
        self.norm_kv = LayerNormalization(epsilon=1e-6)
        super().build(input_shape)

    def call(self, decoder_features, encoder_features, training=None):
        input_dtype = decoder_features.dtype
        B = tf.shape(decoder_features)[0]

        gap = tf.reduce_mean(encoder_features, axis=[1, 2])  # [B, dim]
        gate = self.se_fc1(gap)
        gate = self.se_fc2(gate)  # [B, dim]
        gate = tf.reshape(gate, [B, 1, 1, self.dim])
        encoder_features = encoder_features * gate

        q = decoder_features
        if self.q_downsample > 1:
            q = tf.nn.avg_pool2d(q, self.q_downsample, self.q_downsample, 'SAME')
        q = self.norm_q(q)

        kv = encoder_features
        if self.kv_downsample > 1:
            kv = tf.nn.avg_pool2d(kv, self.kv_downsample, self.kv_downsample, 'SAME')
        kv = self.norm_kv(kv)

        Hq, Wq = tf.shape(q)[1], tf.shape(q)[2]

        q_flat = tf.reshape(q, [B, -1, self.dim])
        kv_flat = tf.reshape(kv, [B, -1, self.dim])

        q = tf.reshape(self.q_proj(q_flat), [B, -1, self.num_heads, self.head_dim])
        q = tf.transpose(q, [0, 2, 1, 3])
        k = tf.reshape(self.k_proj(kv_flat), [B, -1, self.num_heads, self.head_dim])
        k = tf.transpose(k, [0, 2, 1, 3])
        v = tf.reshape(self.v_proj(kv_flat), [B, -1, self.num_heads, self.head_dim])
        v = tf.transpose(v, [0, 2, 1, 3])

        attn = tf.matmul(q, k, transpose_b=True) * tf.cast(self.scale, q.dtype)
        attn = tf.nn.softmax(attn, axis=-1)

        out = tf.matmul(attn, v)
        out = tf.transpose(out, [0, 2, 1, 3])
        out = tf.reshape(out, [B, -1, self.dim])
        out = self.out_proj(out)

        out = tf.reshape(out, [B, Hq, Wq, self.dim])
        if self.q_downsample > 1:
            out = tf.image.resize(
                out, [tf.shape(decoder_features)[1], tf.shape(decoder_features)[2]])
            out = tf.cast(out, input_dtype)

        return decoder_features + out

    def get_config(self):
        config = super().get_config()
        config.update({
            'dim': self.dim,
            'num_heads': self.num_heads,
            'q_downsample': self.q_downsample,
            'kv_downsample': self.kv_downsample,
        })
        return config


# Multi-scale mask generation layer

@tf.keras.utils.register_keras_serializable(package='HologramDenoiser')
class MultiScaleMaskGenerator(Layer):
    def __init__(self, num_stages, **kwargs):
        super().__init__(**kwargs)
        self.num_stages = num_stages

    def call(self, mask):
        masks = [mask]
        current_mask = mask
        for _ in range(self.num_stages):
            if len(current_mask.shape) == 3:
                current_mask = tf.expand_dims(current_mask, -1)
            h, w = tf.shape(current_mask)[1], tf.shape(current_mask)[2]
            current_mask = tf.image.resize(current_mask, [h // 2, w // 2], method='nearest')
            if len(current_mask.shape) == 4:
                current_mask = current_mask[..., 0]
            masks.append(current_mask)
        return masks

    def get_config(self):
        config = super().get_config()
        config.update({'num_stages': self.num_stages})
        return config


@tf.keras.utils.register_keras_serializable(package='HologramDenoiser')
class BypassGate(Layer):
    """

    bypass=False (default): normal output x
    bypass=True:         output zeros_like(x)
 
    Purpose: disable sideband detection/frequency-domain processing during patch training,
          then enable it again during full-image fine-tuning.
 
    Usage:
        gate = BypassGate(initial_bypass=False, name='sideband_gate')
        masked = gate(sideband_mask)
 
        # Toggle:
        model.get_layer('sideband_gate').bypass.assign(True)   # disable
        model.get_layer('sideband_gate').bypass.assign(False)  # enable
    """
 
    def __init__(self, initial_bypass, **kwargs):
        super().__init__(**kwargs)
        self.initial_bypass = initial_bypass
 
    def build(self, input_shape):
        self.bypass = self.add_weight(
            name='bypass',
            shape=(),
            initializer=tf.keras.initializers.Constant(1.0 if self.initial_bypass else 0.0),
            trainable=False,
            dtype=tf.float32,
        )
 
    def call(self, x):
        return tf.cond(
            self.bypass > 0.5,
            lambda: tf.zeros_like(x),
            lambda: x,
        )
 
    def get_config(self):
        config = super().get_config()
        config['initial_bypass'] = self.initial_bypass
        return config


@tf.keras.utils.register_keras_serializable(package='HologramDenoiser')
class LayerScale(Layer):

    def __init__(self, init_value, **kwargs):
        super().__init__(**kwargs)
        self.init_value = init_value

    def build(self, input_shape):
        self.gamma = self.add_weight(
            name='gamma',
            shape=(input_shape[-1],),
            initializer=tf.keras.initializers.Constant(self.init_value),
            trainable=True,
            dtype=tf.float32,
        )

    def call(self, x):
        return x * tf.cast(self.gamma, x.dtype)

    def get_config(self):
        config = super().get_config()
        config['init_value'] = self.init_value
        return config


@tf.keras.utils.register_keras_serializable(package='HologramDenoiser')
class ConfidenceScale(Layer):

    def call(self, inputs):
        feat, confidence = inputs
        conf = tf.cast(confidence, feat.dtype)
        conf = tf.reshape(conf, [-1, 1, 1, 1])
        return feat * conf

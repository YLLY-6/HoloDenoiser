"""
Loss function module

Includes:
  1. carrier-frequency detection and single-sideband extraction (used by sideband phase and peak-fidelity losses)
  2. sideband_phase_loss_simple      single-sideband phase loss
  3. sideband_peak_fidelity_loss_v2  sideband peak-fidelity loss
  4. poisson_nll_loss                Poisson negative log-likelihood
  5. NormalizedLoss                  multi-term weighted composite loss (optional per-term adaptive normalization)
  6. LossSwitchCallback / AdaptivePoissonSwitchCallback   L1/L2 -> Poisson switching schedule
  7. LossConfig / add_loss_arguments command-line configuration and construction entry point

About loss mode and normalization: these are orthogonal axes:
  - scheduling axis (--loss_mode): which terms are used and when to switch from L1/L2 to Poisson NLL
  - normalization axis (--loss_norm_mode): whether each term is divided by an adaptive baseline before weighting
  l1l2 / poisson / normalized all three modes use the same underlying NormalizedLoss class.
"""

import argparse
import logging
from dataclasses import dataclass

import numpy as np
import tensorflow as tf


# ========== Carrier-frequency detection functions==========
def auto_detect_sideband_tf(hologram):
    """
    Detect each sample in the batch separately
    """
    def detect_single_image(image):
        # FFT transform
        fft = tf.signal.fft2d(tf.cast(image, tf.complex64))
        fft_shift = tf.signal.fftshift(fft)
        magnitude = tf.abs(fft_shift)
        
        # Get image dimensions
        shape = tf.shape(magnitude)
        h, w = shape[0], shape[1]
        cy, cx = h // 2, w // 2
        
        # Create coordinate grid
        y_coords = tf.cast(tf.range(h), tf.float32) - tf.cast(cy, tf.float32)
        x_coords = tf.cast(tf.range(w), tf.float32) - tf.cast(cx, tf.float32)
        xx, yy = tf.meshgrid(x_coords, y_coords)
        
        # Create annular mask
        radius = tf.sqrt(yy**2 + xx**2)
        min_radius = tf.cast(tf.minimum(h, w), tf.float32) * 0.05
        max_radius = tf.cast(tf.minimum(h, w), tf.float32) * 0.45
        mask = tf.logical_and(radius > min_radius, radius < max_radius)
        
        # Apply mask
        masked_magnitude = tf.where(mask, magnitude, 0.0)
        
        # Find peak
        threshold = tf.reduce_max(masked_magnitude) * 0.3
        peaks_mask = masked_magnitude > threshold
        
        # Find the maximum in the upper half-plane
        upper_mask = tf.logical_and(peaks_mask, yy < 0)
        upper_magnitude = tf.where(upper_mask, masked_magnitude, 0.0)
        
        # Find peak position
        peak_value = tf.reduce_max(upper_magnitude)
        peak_mask = tf.equal(upper_magnitude, peak_value)
        
        # Get peak coordinates
        indices = tf.where(peak_mask)
        peak_y = tf.cond(
            tf.shape(indices)[0] > 0,
            lambda: tf.cast(indices[0, 0], tf.float32) - tf.cast(cy, tf.float32),
            lambda: tf.cast(h // 4, tf.float32)
        )
        peak_x = tf.cond(
            tf.shape(indices)[0] > 0,
            lambda: tf.cast(indices[0, 1], tf.float32) - tf.cast(cx, tf.float32),
            lambda: 0.0
        )
        
        return peak_x, peak_y
    
    # Process each image in the batch separately
    images = hologram[..., 0]  # shape: (batch_size, h, w)
    
    # Use map_fn to process each image
    peak_x_batch, peak_y_batch = tf.map_fn(
        detect_single_image,
        images,
        dtype=(tf.float32, tf.float32),
        parallel_iterations=10
    )
    
    return peak_x_batch, peak_y_batch  # shape: (batch_size,)


# ========== Sideband extraction functions==========
def extract_sideband_with_auto_detection(hologram, sb_size_factor=0.05):
    """
    Automatically detected single-sideband extraction
    """
    def process_single_sample(args):
        single_hologram, peak_x, peak_y = args
        
        # Get dimensions
        shape = tf.shape(single_hologram)
        h, w = shape[0], shape[1]
        h_f = tf.cast(h, tf.float32)
        w_f = tf.cast(w, tf.float32)
        cy, cx = h // 2, w // 2
        
        # ========== Step1: FFT ==========
        fft = tf.signal.fft2d(tf.cast(single_hologram, tf.complex64))
        fft_shift = tf.signal.fftshift(fft)
        
        # ========== Step2: Create Gaussian filter ==========
        # Frequency-domain coordinates centered at the origin
        y_coords = tf.cast(tf.range(h), tf.float32) - tf.cast(cy, tf.float32)
        x_coords = tf.cast(tf.range(w), tf.float32) - tf.cast(cx, tf.float32)
        yy, xx = tf.meshgrid(y_coords, x_coords, indexing='ij')
        
        # Filter center is at the detected carrier-frequency position
        dist_from_sideband = tf.sqrt((yy - peak_y)**2 + (xx - peak_x)**2)
        
        # Gaussian filter with soft boundaries
        sb_radius = tf.cast(tf.minimum(h, w), tf.float32) * sb_size_factor
        gaussian_filter = tf.exp(-(dist_from_sideband**2) / (2 * (sb_radius/2)**2))
        
        # ========== Step3: Apply filter ==========
        filtered_fft = fft_shift * tf.cast(gaussian_filter, tf.complex64)
        
        # Step 4: IFFT without rolling
        unshifted = tf.signal.ifftshift(filtered_fft)
        complex_field = tf.signal.ifft2d(unshifted)
        
        # Step 5: Use a phase ramp for frequency shifting
        # 
        # Fourier shift theorem:
        #   frequency-domain shift F(w - w0) corresponds to spatial-domain multiplication by f(x) * e^(i*w0*x)
        #
        # We need to move (peak_x, peak_y) in the spectrum to the origin
        # Equivalent to multiplying in the spatial domain by e^(-i*2*pi*(peak_x*x/W + peak_y*y/H))
        #
        # Spatial coordinates normalized to [0, 1)
        y_space = tf.cast(tf.range(h), tf.float32) / h_f
        x_space = tf.cast(tf.range(w), tf.float32) / w_f
        yy_space, xx_space = tf.meshgrid(y_space, x_space, indexing='ij')
        
        # phase ramp: exp(-i * 2*pi * (fx*x + fy*y))
        phase_shift = -2.0 * np.pi * (peak_x * xx_space + peak_y * yy_space)
        phase_ramp = tf.exp(tf.complex(tf.zeros_like(phase_shift), phase_shift))
        
        # Apply the phase ramp with elementwise multiplication and no cyclic wrapping
        complex_field_shifted = complex_field * phase_ramp
        
        # ========== Step6: Output real and imaginary parts ==========
        return tf.stack([
            tf.math.real(complex_field_shifted), 
            tf.math.imag(complex_field_shifted)
        ], axis=-1)
    
    # Automatically detect carrier-frequency positions for all samples
    peak_x_batch, peak_y_batch = auto_detect_sideband_tf(hologram)
    
    # Prepare input
    holograms = hologram[..., 0]  # (batch_size, h, w)

    results = tf.map_fn(
        process_single_sample,
        (holograms, peak_x_batch, peak_y_batch),
        dtype=tf.float32,
        parallel_iterations=10
    )
    
    return results  # shape: (batch_size, h, w, 2)



# ========== Single-sideband phase loss function==========
@tf.keras.utils.register_keras_serializable()
def sideband_phase_loss_simple(y_true, y_pred, sb_size_factor=0.05):
    """
    Single-sideband phase loss that constrains phase information in the reconstructed object.
    
    """
    epsilon = 1e-7
    edge_margin = 0.1  # edge mask ratio, excluding the outer 10 percent
    
    try:
        # ========== Step1: Extract single sideband==========
        sideband_true = extract_sideband_with_auto_detection(y_true, sb_size_factor)
        sideband_pred = extract_sideband_with_auto_detection(y_pred, sb_size_factor)
        
        # ========== Step2: Construct complex values ==========
        complex_true = tf.complex(sideband_true[..., 0], sideband_true[..., 1])
        complex_pred = tf.complex(sideband_pred[..., 0], sideband_pred[..., 1])
        
        # ========== Step3: Compute amplitude and normalize to extract pure phase==========
        amp_true = tf.abs(complex_true) + epsilon
        amp_pred = tf.abs(complex_pred) + epsilon
        
        # Convert to complex type for division
        norm_true = complex_true / tf.cast(amp_true, tf.complex64)
        norm_pred = complex_pred / tf.cast(amp_pred, tf.complex64)
        
        # ========== Step4: Compute phase correlation ==========
        # norm_true * conj(norm_pred) = e^(i*(phase_true - phase_pred))
        phase_corr = norm_true * tf.math.conj(norm_pred)
        
        # ========== Step5: Create edge mask ==========
        shape = tf.shape(phase_corr)
        h, w = shape[1], shape[2]
        h_f = tf.cast(h, tf.float32)
        w_f = tf.cast(w, tf.float32)
        
        # edge width in pixels
        margin_h = h_f * edge_margin
        margin_w = w_f * edge_margin
        
        # Create coordinates
        y_idx = tf.cast(tf.range(h), tf.float32)
        x_idx = tf.cast(tf.range(w), tf.float32)
        
        # Soft edge mask using a sigmoid-smoothed transition
        softness = 0.5
        mask_y_top = tf.sigmoid((y_idx - margin_h) / (softness * margin_h + 1e-6))
        mask_y_bottom = tf.sigmoid((h_f - 1.0 - y_idx - margin_h) / (softness * margin_h + 1e-6))
        mask_y = mask_y_top * mask_y_bottom
        
        mask_x_left = tf.sigmoid((x_idx - margin_w) / (softness * margin_w + 1e-6))
        mask_x_right = tf.sigmoid((w_f - 1.0 - x_idx - margin_w) / (softness * margin_w + 1e-6))
        mask_x = mask_x_left * mask_x_right
        
        # 2D mask
        edge_mask = tf.tensordot(mask_y, mask_x, axes=0)  # [H, W]
        edge_mask = edge_mask[tf.newaxis, :, :]  # [1, H, W] for broadcasting
        
        # ========== Step6: Apply mask and compute weighted phase similarity ==========
        # Use amplitude as an additional weight because high-amplitude regions matter more
        amp_weight = amp_true * edge_mask
        amp_weight_sum = tf.reduce_sum(amp_weight) + epsilon
        
        # Weighted phase correlation
        weighted_corr = phase_corr * tf.cast(amp_weight, tf.complex64)
        
        # Compute weighted average
        phase_similarity = tf.abs(tf.reduce_sum(weighted_corr)) / amp_weight_sum
        
        # ========== Step7: Convert to loss ==========
        phase_loss = 1.0 - phase_similarity
        
        # Safety check
        phase_loss = tf.clip_by_value(phase_loss, 0.0, 1.0)
        phase_loss = tf.where(
            tf.math.is_finite(phase_loss),
            phase_loss,
            tf.constant(0.5, dtype=tf.float32)
        )
        
        return phase_loss
        
    except Exception as e:
        # If sideband extraction fails, return the default value
        if tf.executing_eagerly():
            logging.warning(f"Single-sideband phase loss calculation failed: {str(e)}")
        return tf.constant(0.5, dtype=tf.float32)


 
def sideband_peak_fidelity_loss_v2(y_true, y_pred,
                                    sb_size_factor=0.05,
                                    amp_power=1.0,
                                    peak_attenuation_penalty=3.0):
    """
    Adaptive sideband peak-fidelity loss.
    
    Use |F_true(q)|^p as adaptive weights, inside the sideband region defined by sb_size_factor:
      - strong signal frequency components are strongly preserved (complex-amplitude fidelity + asymmetric peak-height constraint)
      - little constraint is applied at the noise floor (allowing denoising)
    """
    epsilon = 1e-7
 
    yt = tf.squeeze(y_true, -1)
    yp = tf.squeeze(y_pred, -1)
 
    shape = tf.shape(yt)
    H = shape[1]; W = shape[2]
    H_f = tf.cast(H, tf.float32); W_f = tf.cast(W, tf.float32)
    cy_f = H_f / 2.0; cx_f = W_f / 2.0
    min_dim = tf.minimum(H_f, W_f)
 
    # 1. FFT
    fft_t = tf.signal.fftshift(tf.signal.fft2d(tf.cast(yt, tf.complex64)), axes=[1, 2])
    fft_p = tf.signal.fftshift(tf.signal.fft2d(tf.cast(yp, tf.complex64)), axes=[1, 2])
    amp_t = tf.abs(fft_t)
    amp_p = tf.abs(fft_p)
 
    # 2. Automatically locate the sideband peak
    mean_amp = tf.reduce_mean(amp_t, axis=0)
    y_c = tf.cast(tf.range(H), tf.float32) - cy_f
    x_c = tf.cast(tf.range(W), tf.float32) - cx_f
    YY, XX = tf.meshgrid(y_c, x_c, indexing='ij')
    dist_center = tf.sqrt(YY**2 + XX**2)
 
    search_mask = tf.cast(tf.logical_and(dist_center > min_dim * 0.05, XX > 0), tf.float32)
    flat_idx = tf.argmax(tf.reshape(mean_amp * search_mask, [-1]), output_type=tf.int32)
    peak_y_f = tf.cast(flat_idx // W, tf.float32)
    peak_x_f = tf.cast(flat_idx % W, tf.float32)
    conj_y_f = 2.0 * cy_f - peak_y_f
    conj_x_f = 2.0 * cx_f - peak_x_f
 
    # 3. sideband-region mask
    Y_abs = tf.cast(tf.range(H), tf.float32)
    X_abs = tf.cast(tf.range(W), tf.float32)
    YA, XA = tf.meshgrid(Y_abs, X_abs, indexing='ij')
    sb_radius = min_dim * sb_size_factor
    transition = sb_radius * 0.2 + epsilon
 
    dist_main = tf.sqrt((YA - peak_y_f)**2 + (XA - peak_x_f)**2)
    dist_conj = tf.sqrt((YA - conj_y_f)**2 + (XA - conj_x_f)**2)
    sb_mask = tf.maximum(
        tf.sigmoid((sb_radius - dist_main) / transition),
        tf.sigmoid((sb_radius - dist_conj) / transition)
    )
 
    # 4. adaptive amplitude weights
    amp_weight = tf.pow(mean_amp + epsilon, amp_power) * sb_mask
    w_sum = tf.reduce_sum(amp_weight) + epsilon
    w_norm = amp_weight[tf.newaxis, :, :] / w_sum       
    w_raw = amp_weight[tf.newaxis, :, :]                  
 
    # 5a. complex-amplitude fidelity
    diff_sq = tf.abs(fft_p - fft_t)**2 * w_norm
    sig_energy = tf.reduce_sum(tf.abs(fft_t)**2 * w_norm, axis=[1, 2]) + epsilon
    complex_fidelity = tf.reduce_mean(
        tf.reduce_sum(diff_sq, axis=[1, 2]) / sig_energy
    )
 
    # 5b. asymmetric peak-height protection
    ratio = amp_p / (amp_t + epsilon)
    dev = ratio - 1.0
    asym = tf.where(dev < 0,
                    peak_attenuation_penalty * tf.square(dev),
                    tf.square(dev))
    w_raw_sum = tf.reduce_sum(w_raw, axis=[1, 2]) + epsilon
    peak_height_loss = tf.reduce_mean(
        tf.reduce_sum(asym * w_raw, axis=[1, 2]) / w_raw_sum
    )
 
    # 6. combine terms with fixed internal ratio 1:0.5
    total = complex_fidelity + 0.5 * peak_height_loss
    return tf.where(tf.math.is_finite(total), total, tf.constant(0.5))

# Poisson NLL loss, standalone for reuse
# def poisson_nll_loss(y_true, y_pred, eps=1e-6):
#     """
#     normalized Poisson negative log-likelihood loss, per-pixel average, always >= 0
 
#     Formula: loss = pred - y_true + y_true * log(y_true / pred)
 
#     Equivalent to the KL-divergence form of a Poisson distribution. Properties:
#       - When pred == y_true, loss = 0 (perfect prediction)
#       - When pred != y_true, loss > 0
#       - gradient = 1 - y_true/pred, identical to the original Poisson NLL
 
#     Note:
#       - y_pred uses softplus to ensure positive values
#       - applies to non-integer values (normalized intensities)
#     """
#     # softplus ensures positive values
#     pred_pos = tf.nn.softplus(y_pred) + eps
#     y_true_safe = tf.maximum(y_true, eps)
 
#     # KL-divergence form: pred - y + y*log(y/pred)
#     nll = pred_pos - y_true_safe + y_true_safe * tf.math.log(y_true_safe / pred_pos)
 
#     return tf.reduce_mean(nll)

def poisson_nll_loss(y_true, y_pred, eps=1e-6, relative=False):
    pred_pos = tf.maximum(y_pred, eps)
    y_true_safe = tf.maximum(y_true, eps)

    if relative:
        ratio = pred_pos / y_true_safe
        nll = ratio - 1.0 - tf.math.log(ratio)
    else:
        nll = pred_pos - y_true_safe + y_true_safe * tf.math.log(y_true_safe / pred_pos)

    return tf.reduce_mean(nll)


# NormalizedLoss 
class NormalizedLoss(tf.keras.losses.Loss):
    """
    Normalized loss function
 
    Loss terms:
      1. L2 (MSE)
      2. SSIM
      3. L1 (MAE)
      4. Sideband Phase (enabled with use_sideband_loss=True)
      5. Peak Fidelity v2 (enabled with use_peak_fidelity=True)
      6. Poisson NLL (enabled with use_poisson_nll=True)

    Supports runtime mode switching through switch_to_poisson() / switch_to_l1l2().
    """
 
    def __init__(self,
                 # ---- weights ----
                 l2_weight=1,
                 ssim_weight=0,
                 l1_weight=1,
                 sideband_phase_weight=0,
                 peak_fidelity_weight=1,
                 poisson_nll_weight=0,        
 
                 # ---- normalization ----
                 use_normalization=False,
                 use_ema=False,
                 ema_decay=0.9,
                 norm_update_mode='ema',
                 norm_method='soft',
 
                 # ---- original sideband ----
                 sb_size_factor=0.05,
                 use_sideband_loss=True,
 
                 # ---- peak fidelity v2 ----
                 use_peak_fidelity=False,
                 peak_attenuation_penalty=3.0,
                 amp_power=1.0,
 
                 # ---- Poisson NLL ----
                 use_poisson_nll=False,        
                 poisson_eps=1e-6,             
 
                 # ---- transition parameters ----
                 transition_epochs=0,          
                 transition_start_epoch=15,    
 
                 # ---- logging ----
                 log_freq=100,
 
                 **kwargs):
        super().__init__(**kwargs)
 
        self.use_sideband_loss = use_sideband_loss
        self.use_peak_fidelity = use_peak_fidelity
        self.use_poisson_nll = use_poisson_nll
        self.poisson_eps = poisson_eps
 
        # ---- transition parameters ----
        self.transition_epochs = transition_epochs
        self.transition_start_epoch = transition_start_epoch
 
        # Save raw weights for runtime switching and gradual transitions
        self._raw_weights = {
            'l2': l2_weight,
            'ssim': ssim_weight,
            'l1': l1_weight,
            'sideband_phase': sideband_phase_weight,
            'peak_fidelity': peak_fidelity_weight,
            'poisson_nll': poisson_nll_weight,
        }
 
        # Compute normalized weights
        self._recompute_weights()
 
        # ---- Normalization configuration validation ----
        if use_ema and not use_normalization:
            raise ValueError(
                "use_ema=True but use_normalization=False: EMA only makes sense when per-term normalization is enabled."
                "Pass use_normalization=True as well, or use use_ema=False."
                "Use --loss_norm_mode ema on the command line.")
        if use_normalization and norm_update_mode == 'ema' and not use_ema:
            use_ema = True
            logging.info("use_normalization=True and norm_update_mode='ema'; automatically set use_ema=True")

        self.use_normalization = use_normalization
        self.use_ema = use_ema
        self.ema_decay = ema_decay
        self.norm_update_mode = norm_update_mode if use_normalization else 'fixed'
        self.norm_method = norm_method
        self.log_freq = log_freq
 
        self.sb_size_factor = sb_size_factor
        self.peak_attenuation_penalty = peak_attenuation_penalty
        self.amp_power = amp_power
 
        # ---- internal variables ----
        self.initialized = tf.Variable(False, trainable=False, dtype=tf.bool)
        self._loss_keys = ['l2', 'ssim', 'l1', 'sideband_phase', 'peak_fidelity', 'poisson_nll']
 
        self.norm_values = {k: tf.Variable(1.0, trainable=False, dtype=tf.float32)
                            for k in self._loss_keys}
        self.epoch_loss_sum = {k: tf.Variable(0.0, trainable=False, dtype=tf.float32)
                               for k in self._loss_keys}
        self.epoch_batch_count = tf.Variable(0, trainable=False, dtype=tf.int32)
 
        if self.norm_update_mode == 'max' and use_normalization:
            self.max_values = {k: tf.Variable(1e-6, trainable=False, dtype=tf.float32)
                               for k in self._loss_keys}
        if self.norm_update_mode == 'mean' and use_normalization:
            self.sum_values = {k: tf.Variable(0.0, trainable=False, dtype=tf.float32)
                               for k in self._loss_keys}
            self.count = tf.Variable(0, trainable=False, dtype=tf.int32)
 
        self.norm_min = 1e-6
        self.step_counter = tf.Variable(0, trainable=False, dtype=tf.int32)
 
        self.last_losses = {k: tf.Variable(0.0, trainable=False)
                            for k in self._loss_keys + ['total']}
        self.normalized_losses = {k: tf.Variable(0.0, trainable=False)
                                  for k in self._loss_keys}
 
        self.current_epoch = tf.Variable(0, trainable=False, dtype=tf.int32)
        self.is_last_batch = tf.Variable(False, trainable=False)
        self.is_first_epoch = tf.Variable(True, trainable=False, dtype=tf.bool)


        self.in_training = tf.Variable(True, trainable=False, dtype=tf.bool)


        self.last_batch_max = tf.Variable(0.0, trainable=False, dtype=tf.float32)


        self._transition_start_weights = None
 
        self._loss_mode = 'l1l2' if not use_poisson_nll else 'poisson'
 
    # ---- weight calculation ----
 
    def _recompute_weights(self):
        w = self._raw_weights
        active = w['l2'] + w['ssim'] + w['l1']
        if self.use_sideband_loss:
            active += w['sideband_phase']
        if self.use_peak_fidelity:
            active += w['peak_fidelity']
        if self.use_poisson_nll:
            active += w['poisson_nll']
 
        if active < 1e-12:
            active = 1.0  # avoid division by zero
 
        self.l2_weight = w['l2'] / active
        self.ssim_weight = w['ssim'] / active
        self.l1_weight = w['l1'] / active
        self.sideband_phase_weight = (w['sideband_phase'] / active) if self.use_sideband_loss else 0.0
        self.peak_fidelity_weight = (w['peak_fidelity'] / active) if self.use_peak_fidelity else 0.0
        self.poisson_nll_weight = (w['poisson_nll'] / active) if self.use_poisson_nll else 0.0
 
    # ---- runtime switching methods ----
 
    def switch_to_poisson(self, poisson_weight=1.0, keep_l1=0.0, keep_l2=0.0):
        """
        Switch to Poisson NLL mode
        """
        self.use_poisson_nll = True
        self._raw_weights['poisson_nll'] = poisson_weight
        self._raw_weights['l1'] = keep_l1
        self._raw_weights['l2'] = keep_l2
        self._recompute_weights()
        self._loss_mode = 'poisson'
        self._transition_start_weights = None
 
        # Reset normalization state
        self.initialized.assign(False)
        for k in self._loss_keys:
            self.epoch_loss_sum[k].assign(0.0)
        self.epoch_batch_count.assign(0)
 
        logging.info(f"\n{'='*50}")
        logging.info(f" Loss function switched to Poisson NLL mode")
        logging.info(f"   weights: Poisson={self.poisson_nll_weight:.3f}, "
                     f"L1={self.l1_weight:.3f}, L2={self.l2_weight:.3f}")
        logging.info(f"{'='*50}")
 
    def switch_to_l1l2(self, l1_weight=1.0, l2_weight=1.0):
        """Switch back to L1/L2 mode"""
        self.use_poisson_nll = False
        self._raw_weights['poisson_nll'] = 0.0
        self._raw_weights['l1'] = l1_weight
        self._raw_weights['l2'] = l2_weight
        self._recompute_weights()
        self._loss_mode = 'l1l2'
        self._transition_start_weights = None
 
        self.initialized.assign(False)
        for k in self._loss_keys:
            self.epoch_loss_sum[k].assign(0.0)
        self.epoch_batch_count.assign(0)
 
        logging.info(f"\n Loss function switched to L1/L2 mode")

    def apply_config_weights(self, loss_mode_label=None, **weights):
        for k, v in weights.items():
            if k not in self._raw_weights:
                raise ValueError(f"Unknown loss term: {k} available: {list(self._raw_weights.keys())}")
            self._raw_weights[k] = float(v)
        self._recompute_weights()
        if loss_mode_label:
            self._loss_mode = loss_mode_label
 
    def set_transition_progress(self, progress, poisson_weight=1.0,
                                keep_l1=0.0, keep_l2=0.0):
        """
        Gradual transition: progress from 0.0 (pure L1/L2) to 1.0 (pure Poisson)
        """
        progress = float(np.clip(progress, 0.0, 1.0))

        # Lock the transition start only on first call to avoid compounded per-epoch decay
        if self._transition_start_weights is None:
            self._transition_start_weights = {
                'l1': float(self._raw_weights['l1']),
                'l2': float(self._raw_weights['l2']),
            }
        s = self._transition_start_weights

        # Blended weights during transition
        self._raw_weights['l1'] = (1.0 - progress) * s['l1'] + progress * float(keep_l1)
        self._raw_weights['l2'] = (1.0 - progress) * s['l2'] + progress * float(keep_l2)
        self._raw_weights['poisson_nll'] = progress * float(poisson_weight)
 
        if progress > 0:
            self.use_poisson_nll = True
        self._recompute_weights()
 
        if progress >= 1.0:
            self._loss_mode = 'poisson'
        elif progress <= 0.0:
            self._loss_mode = 'l1l2'
        else:
            self._loss_mode = f'transition({progress:.1%})'
 
    # ---- Normalization methods ----
 
    def normalize_value(self, value, norm_value, name=''):
        if not self.use_normalization:
            return value
        if self.norm_method == 'soft':
            r = value / (norm_value + self.norm_min)
            return 2.0 * (tf.nn.sigmoid(r) - 0.5)
        elif self.norm_method == 'log':
            r = value / (norm_value + self.norm_min)
            return tf.math.log1p(r) / tf.math.log(2.0)
        elif self.norm_method == 'sqrt':
            return tf.sqrt(value / (norm_value + self.norm_min))
        else:
            n = value / (norm_value + self.norm_min)
            return tf.nn.softplus(n - 1.0) + 1.0 - tf.nn.softplus(0.0)
 
    def _initialize_norm_values(self, loss_dict):
        if not self.use_normalization:
            self.initialized.assign(True)
            return
        for k, v in loss_dict.items():
            self.norm_values[k].assign(tf.maximum(v, self.norm_min * 100))
        if self.norm_update_mode == 'max':
            for k, v in loss_dict.items():
                self.max_values[k].assign(v)
        if self.norm_update_mode == 'mean':
            for k, v in loss_dict.items():
                self.sum_values[k].assign(v)
            self.count.assign(1)
        self.initialized.assign(True)
 
    def _update_norm_values(self, loss_dict):
        if not self.use_normalization or self.norm_update_mode == 'fixed':
            return
        if self.norm_update_mode == 'ema' and self.use_ema:
            for k, v in loss_dict.items():
                t = tf.maximum(v, self.norm_min * 100)
                self.norm_values[k].assign(self.ema_decay * self.norm_values[k] + (1 - self.ema_decay) * t)
        elif self.norm_update_mode == 'max':
            for k, v in loss_dict.items():
                self.max_values[k].assign(tf.maximum(self.max_values[k], v))
                self.norm_values[k].assign(self.max_values[k])
        elif self.norm_update_mode == 'mean':
            self.count.assign_add(1)
            for k, v in loss_dict.items():
                self.sum_values[k].assign_add(v)
                self.norm_values[k].assign(self.sum_values[k] / tf.cast(self.count, tf.float32))
 
    def on_epoch_end(self):
        if not self.use_normalization:
            self.current_epoch.assign_add(1)
            self.is_first_epoch.assign(False)
            return

        if int(self.epoch_batch_count.numpy()) > 0:
            n = tf.cast(self.epoch_batch_count, tf.float32)
            avg = {k: self.epoch_loss_sum[k] / n for k in self._loss_keys}
            self._update_norm_values(avg)
            for k in self._loss_keys:
                self.epoch_loss_sum[k].assign(0.0)
            self.epoch_batch_count.assign(0)
            self.current_epoch.assign_add(1)
        self.is_first_epoch.assign(False)
 
    # ---- Loss evaluation ----
 
    def call(self, y_true, y_pred):
        epsilon = 1e-7
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)

        # [Stability] Normalize each image by the target mean before computing losses:
        #   1) Remove dominant batch-gradient scale differences across dose levels in raw units (reduce gradient variance)
        #   2) Make L1/L2 comparable across dose levels so L2 can penalize bright-region overshoot (bright spots)
        img_scale = tf.reduce_mean(y_true, axis=[1, 2, 3], keepdims=True)
        img_scale = tf.maximum(img_scale, 1e-6)
        y_true = y_true / img_scale
        y_pred = y_pred / img_scale

        self.step_counter.assign_add(1)
 
        # 1. L2
        l2_loss = tf.reduce_mean(tf.square(y_true - y_pred))
 
        # 2. SSIM
        y_all = tf.concat([y_true, y_pred], axis=0)
        b_min = tf.reduce_min(y_all, axis=[0, 1, 2, 3], keepdims=True)
        b_max = tf.reduce_max(y_all, axis=[0, 1, 2, 3], keepdims=True)
        dr = tf.maximum(b_max - b_min, epsilon)
        ssim_per = tf.image.ssim((y_true - b_min) / dr, (y_pred - b_min) / dr, max_val=1.0)
        ssim_loss = 1.0 - tf.clip_by_value(tf.reduce_mean(ssim_per), -1.0, 1.0)
 
        # 3. L1
        l1_loss = tf.reduce_mean(tf.abs(y_true - y_pred))
 
        # 4. original sideband phase (optional)
        if self.use_sideband_loss:
            sb_loss = sideband_phase_loss_simple(y_true, y_pred, self.sb_size_factor)
        else:
            sb_loss = tf.constant(0.0, dtype=tf.float32)
 
        # 5. peak fidelity v2 (optional)
        if self.use_peak_fidelity:
            pf_loss = sideband_peak_fidelity_loss_v2(
                y_true, y_pred,
                sb_size_factor=self.sb_size_factor,
                amp_power=self.amp_power,
                peak_attenuation_penalty=self.peak_attenuation_penalty,
            )
        else:
            pf_loss = tf.constant(0.0, dtype=tf.float32)
 
        # 6. Poisson NLL: always computed for logging/plotting; contribution to total loss is controlled only by weight.
        poisson_loss = poisson_nll_loss(y_true, y_pred, eps=self.poisson_eps)
 
        # NaN protection
        l2_loss = tf.where(tf.math.is_finite(l2_loss), l2_loss, 0.1)
        ssim_loss = tf.where(tf.math.is_finite(ssim_loss), ssim_loss, 0.5)
        l1_loss = tf.where(tf.math.is_finite(l1_loss), l1_loss, 0.1)
        sb_loss = tf.where(tf.math.is_finite(sb_loss), sb_loss, 0.5)
        pf_loss = tf.where(tf.math.is_finite(pf_loss), pf_loss, 0.5)
        poisson_loss = tf.where(tf.math.is_finite(poisson_loss), poisson_loss, 0.5)
 
        raw = {'l2': l2_loss, 'ssim': ssim_loss, 'l1': l1_loss,
               'sideband_phase': sb_loss, 'peak_fidelity': pf_loss,
               'poisson_nll': poisson_loss}
 
        # Initialize/accumulate
        def init_fn():
            self._initialize_norm_values(raw)
            return l2_loss
 
        def accum_fn():
            if self.use_normalization:      # Python bool fixed at construction time, so tracing uses the correct branch
                mask_f = tf.cast(self.in_training, tf.float32)
                mask_i = tf.cast(self.in_training, tf.int32)
                for k in self._loss_keys:
                    self.epoch_loss_sum[k].assign_add(tf.stop_gradient(raw[k]) * mask_f)
                self.epoch_batch_count.assign_add(mask_i)
            return l2_loss
 
        tf.cond(tf.logical_not(self.initialized), init_fn, accum_fn)
 
        # normalization
        norm = {k: self.normalize_value(raw[k], self.norm_values[k], k)
                for k in self._loss_keys}
 
        for k in self._loss_keys:
            self.normalized_losses[k].assign(norm[k])
 
        # weighted total loss
        total = (self.l2_weight * norm['l2'] +
                 self.ssim_weight * norm['ssim'] +
                 self.l1_weight * norm['l1'] +
                 self.sideband_phase_weight * norm['sideband_phase'] +
                 self.peak_fidelity_weight * norm['peak_fidelity'] +
                 self.poisson_nll_weight * norm['poisson_nll'])
        total = total + epsilon * tf.reduce_mean(tf.abs(y_pred))
 
        # record
        for k in self._loss_keys:
            self.last_losses[k].assign(raw[k])
        self.last_losses['total'].assign(total)

        self.last_batch_max.assign(tf.reduce_max(b_max))

        return total

    def _log_step(self):
        """
        Print one loss breakdown.
        """
        raw = {k: float(self.last_losses[k].numpy()) for k in self._loss_keys}
        norm = {k: float(self.normalized_losses[k].numpy()) for k in self._loss_keys}
        total = float(self.last_losses['total'].numpy())
        batch_max = float(self.last_batch_max.numpy())

        step = int(self.step_counter)
        names, raws, norms = ['L2', 'SSIM', 'L1'], [], []
        for k in ['l2', 'ssim', 'l1']:
            raws.append(float(raw[k]))
            norms.append(float(norm[k]))
        if self.use_sideband_loss:
            names.append('SB_Phase')
            raws.append(float(raw['sideband_phase']))
            norms.append(float(norm['sideband_phase']))
        if self.use_peak_fidelity:
            names.append('PeakFid')
            raws.append(float(raw['peak_fidelity']))
            norms.append(float(norm['peak_fidelity']))
        if self.use_poisson_nll:
            names.append('Poisson')
            raws.append(float(raw['poisson_nll']))
            norms.append(float(norm['poisson_nll']))
 
        raw_str = ', '.join(f"{n}={v:.4f}" for n, v in zip(names, raws))
        if bool(self.is_first_epoch.numpy()):
            msg = f"Step {step} [{self._loss_mode}]\n  data range: max={float(batch_max):.2f}\n  raw losses: {raw_str}"
            if self.use_normalization:
                norm_str = ', '.join(f"{n}={v:.4f}" for n, v in zip(names, norms))
                msg += f"\n  normalized: {norm_str}"
            msg += f"\n  total loss: {float(total):.6f}"
            logging.info(msg)
        else:
            vals = norms if self.use_normalization else raws
            label = "normalization" if self.use_normalization else "raw"
            parts = ', '.join(f"{n}={v:.3f}" for n, v in zip(names, vals))
            logging.info(f"Step {step} [{self._loss_mode}] - {label}: [{parts}] total loss: {float(total):.4f}")
 
    def get_config(self):
        config = super().get_config()

        config.update({
            'l2_weight': self._raw_weights['l2'],
            'ssim_weight': self._raw_weights['ssim'],
            'l1_weight': self._raw_weights['l1'],
            'sideband_phase_weight': self._raw_weights['sideband_phase'],
            'peak_fidelity_weight': self._raw_weights['peak_fidelity'],
            'poisson_nll_weight': self._raw_weights['poisson_nll'],
            'use_normalization': self.use_normalization,
            'use_ema': self.use_ema, 'ema_decay': self.ema_decay,
            'norm_update_mode': self.norm_update_mode, 'norm_method': self.norm_method,
            'sb_size_factor': self.sb_size_factor,
            'use_sideband_loss': self.use_sideband_loss,
            'use_peak_fidelity': self.use_peak_fidelity,
            'use_poisson_nll': self.use_poisson_nll,
            'poisson_eps': self.poisson_eps,
            'peak_attenuation_penalty': self.peak_attenuation_penalty,
            'amp_power': self.amp_power,
            'log_freq': self.log_freq,
            'transition_epochs': self.transition_epochs,
            'transition_start_epoch': self.transition_start_epoch,
        })
        return config

# Loss-switch callback
class LossSwitchCallback(tf.keras.callbacks.Callback):
    """
    Switch the loss mode at a specified local epoch within a stage
    Usage:
      Mode A - hard switch:
        LossSwitchCallback(loss_fn, switch_at_local_epoch=15, mode='hard')
        Switch immediately at local epoch 15 of this stage.
 
      Mode B - gradual transition:
        LossSwitchCallback(loss_fn, switch_at_local_epoch=15, mode='gradual',
                           transition_epochs=5)
        Gradually transition from L1/L2 to Poisson during local epochs 15-20.
 
    Parameters:
      loss_fn: NormalizedLoss instance
      switch_at_local_epoch: which local epoch starts the switch (1-based)
      mode: 'hard'=switch immediately, 'gradual'=gradual transition
      transition_epochs: gradual transitionnumber of epochs for the gradual transition (only mode='gradual' is active)
      poisson_weight: final Poisson NLL weight
      keep_l1: L1 weight retained after switching; a small L1 term can prevent Poisson NLL from overfitting dark regions
      keep_l2: L2 weight retained after switching
      epoch_offset: global epoch offset (for log display)
    """
 
    def __init__(self, loss_fn, switch_at_local_epoch=15, mode='gradual',
                 transition_epochs=5,
                 poisson_weight=1.0, keep_l1=0.1, keep_l2=0.0,
                 epoch_offset=0):
        super().__init__()
        self.loss_fn = loss_fn
        self.switch_at_local_epoch = switch_at_local_epoch
        self.mode = mode
        self.transition_epochs = transition_epochs
        self.poisson_weight = poisson_weight
        self.keep_l1 = keep_l1
        self.keep_l2 = keep_l2
        self.epoch_offset = epoch_offset
        self._switched = False
 
    def reset_for_new_stage(self, epoch_offset):

        self.epoch_offset = epoch_offset
        self._switched = False
 
    def on_epoch_begin(self, epoch, logs=None):

        local_epoch = epoch + 1
        global_epoch = local_epoch + self.epoch_offset
 
        if self.mode == 'hard':
            if local_epoch >= self.switch_at_local_epoch and not self._switched:
                self.loss_fn.switch_to_poisson(
                    poisson_weight=self.poisson_weight,
                    keep_l1=self.keep_l1,
                    keep_l2=self.keep_l2,
                )
                self._switched = True
                print(f"\n Local epoch {local_epoch} (global {global_epoch}): "
                      f"Loss function switched to Poisson NLL mode")
 
        elif self.mode == 'gradual':
            if local_epoch < self.switch_at_local_epoch:
                return  
 
            end_local = self.switch_at_local_epoch + self.transition_epochs
            if local_epoch >= end_local:

                if not self._switched:
                    self.loss_fn.switch_to_poisson(
                        poisson_weight=self.poisson_weight,
                        keep_l1=self.keep_l1,
                        keep_l2=self.keep_l2,
                    )
                    self._switched = True
                    print(f"\n Local epoch {local_epoch} (global {global_epoch}): "
                          f"Gradual transition complete; now using pure Poisson NLL mode")
            else:
                # transition in progress
                progress = (local_epoch - self.switch_at_local_epoch) / self.transition_epochs
                self.loss_fn.set_transition_progress(
                    progress,
                    poisson_weight=self.poisson_weight,
                    keep_l1=self.keep_l1,
                    keep_l2=self.keep_l2)
                print(f"\n Local epoch {local_epoch} (global {global_epoch}): "
                      f"transition progress {progress:.0%} "
                      f"(L1/L2: {1-progress:.0%}, Poisson: {progress:.0%})")
 
 
class AdaptivePoissonSwitchCallback(tf.keras.callbacks.Callback):
    """
    Adaptive L1/L2 -> Poisson NLL switch
    """

    def __init__(self, loss_fn,
                 patience=3, min_epoch=20,
                 min_delta_psnr=0.04, min_delta_ssim=5e-4,
                 transition_epochs=5,
                 poisson_weight=1.0, keep_l1=0.1, keep_l2=0.0,
                 fixed_switch_local_epoch=None,
                 epoch_offset=0):
        super().__init__()
        self.loss_fn = loss_fn
        self.patience = int(patience)
        self.min_epoch = int(min_epoch)
        self.min_delta_psnr = float(min_delta_psnr)
        self.min_delta_ssim = float(min_delta_ssim)
        self.transition_epochs = int(transition_epochs)
        self.poisson_weight = poisson_weight
        self.keep_l1 = keep_l1
        self.keep_l2 = keep_l2
        self.fixed_switch_local_epoch = fixed_switch_local_epoch
        self.epoch_offset = epoch_offset
        self._reset_state()

    def _reset_state(self):
        self.best_psnr = -np.inf
        self.best_ssim = -np.inf
        self.bad_evals = 0
        self._triggered = False              
        self._switched = False               
        self._transition_start_local = None

    def reset_for_new_stage(self, epoch_offset):
        self.epoch_offset = epoch_offset
        self._reset_state()

    # ---- Apply the transition in on_epoch_begin so it affects the current training epoch ----
    def on_epoch_begin(self, epoch, logs=None):
        if not self._triggered or self._switched:
            return
        local_epoch = epoch + 1
        start = self._transition_start_local
        if start is None or local_epoch < start:
            return
        end_local = start + self.transition_epochs
        if local_epoch >= end_local:
            self.loss_fn.switch_to_poisson(
                poisson_weight=self.poisson_weight,
                keep_l1=self.keep_l1, keep_l2=self.keep_l2)
            self._switched = True
            print(f"\n Local epoch {local_epoch}: L1/L2->Poisson transition complete, pure Poisson NLL mode")
        else:
            progress = (local_epoch - start) / max(self.transition_epochs, 1)
            self.loss_fn.set_transition_progress(
                    progress,
                    poisson_weight=self.poisson_weight,
                    keep_l1=self.keep_l1,
                    keep_l2=self.keep_l2)
            print(f"\n Local epoch {local_epoch}: L1/L2->Poisson transition {progress:.0%}")

    def on_epoch_end(self, epoch, logs=None):
        if self._triggered:
            return
        local_epoch = epoch + 1
        global_epoch = local_epoch + self.epoch_offset
        logs = logs or {}


        if (self.fixed_switch_local_epoch is not None
                and self.fixed_switch_local_epoch > 0
                and local_epoch >= self.fixed_switch_local_epoch):
            self._schedule_switch(local_epoch, global_epoch,
                                  reason=f"fixed@{self.fixed_switch_local_epoch}")
            return

        if self.patience <= 0:
            return

        psnr = logs.get('denoised_PSNR')
        ssim = logs.get('denoised_SSIM')
        psnr = float(psnr) if psnr is not None and np.isfinite(psnr) else None
        ssim = float(ssim) if ssim is not None and np.isfinite(ssim) else None
        if psnr is None and ssim is None:
            return  

        improved = False
        if psnr is not None:
            if psnr > self.best_psnr + self.min_delta_psnr:
                self.best_psnr = psnr
                improved = True
            else:
                self.best_psnr = max(self.best_psnr, psnr)
        if ssim is not None:
            if ssim > self.best_ssim + self.min_delta_ssim:
                self.best_ssim = ssim
                improved = True
            else:
                self.best_ssim = max(self.best_ssim, ssim)


        if global_epoch < self.min_epoch:
            self.bad_evals = 0
            return

        if improved:
            self.bad_evals = 0
        else:
            self.bad_evals += 1
            print(f"  [Poisson adaptive] PSNR/SSIM no significant improvement "
                  f"{self.bad_evals}/{self.patience} "
                  f"(best PSNR={self.best_psnr:.4f}, best SSIM={self.best_ssim:.4f})")

        if self.bad_evals >= self.patience:
            self._schedule_switch(local_epoch, global_epoch,
                                  reason=f"metric plateau {self.bad_evals} evals")

    def _schedule_switch(self, local_epoch, global_epoch, reason):
        self._triggered = True
        self._transition_start_local = local_epoch + 1   # start transition from the next epoch
        print(f"\n Trigger Poisson switch @ global epoch {global_epoch} "
              f"(reason={reason}); will transition starting next epoch for {self.transition_epochs} epochs")


def mse(y_true, y_pred):

    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    y_pred = tf.clip_by_value(y_pred, -1e6, 1e6)  # use a smaller range for float16
    mse = tf.reduce_mean(tf.square(y_true - y_pred))
    return tf.where(tf.math.is_finite(mse), mse, tf.constant(1000.0, dtype=tf.float32))


# LossConfig: loss configuration and command-line entry point
@dataclass
class LossConfig:
    # ---- scheduling ----
    loss_mode: str = 'normalized'              # l1l2 / poisson / normalized
    switch_at_epoch: int = 25
    poisson_transition: int = 5
    poisson_weight: float = 1.0
    keep_l1: float = 0.1
    keep_l2: float = 0.0
    switch_patience: int = 3
    switch_min_epoch: int = 20
    switch_min_delta_psnr: float = 0.04
    switch_min_delta_ssim: float = 5e-4

    # ---- raw weights for each term ----
    l1_weight: float = 1.0
    l2_weight: float = 0.1
    ssim_weight: float = 0.0
    sideband_phase_weight: float = 0.0
    peak_fidelity_weight: float = 0.0
    poisson_nll_weight: float = 0.0

    # ---- extra loss toggles and parameters ----
    use_sideband_loss: bool = False
    use_peak_fidelity: bool = False
    sb_size_factor: float = 0.06
    peak_attenuation_penalty: float = 3.0
    amp_power: float = 1.0
    poisson_eps: float = 1e-6

    # ---- normalization ----
    loss_norm_mode: str = 'auto'            # auto/off/ema/max/mean/fixed
    ema_decay: float = 0.9
    norm_method: str = 'soft'               # soft/log/sqrt/softplus
    log_freq: int = 100

    @classmethod
    def from_args(cls, args):
        names = {f for f in cls.__dataclass_fields__}
        kw = {k: v for k, v in vars(args).items() if k in names}
        return cls(**kw)

    def resolve_norm(self):
        """Parse loss_norm_mode into the three parameters required by NormalizedLoss."""
        mode = (self.loss_norm_mode or 'auto').lower()
        if mode == 'auto':
            # normalized mode enables EMA by default
            mode = 'ema' if self.loss_mode == 'normalized' else 'off'
        if mode not in ('off', 'ema', 'max', 'mean', 'fixed'):
            raise ValueError(
                f"Unknown loss_norm_mode={self.loss_norm_mode}; "
                "options: auto / off / ema / max / mean / fixed")
        use_normalization = (mode != 'off')
        use_ema = (mode == 'ema')
        norm_update_mode = mode if mode in ('ema', 'max', 'mean') else 'fixed'
        return use_normalization, use_ema, norm_update_mode

    def build_loss(self):
        use_normalization, use_ema, norm_update_mode = self.resolve_norm()
        return NormalizedLoss(
            l2_weight=self.l2_weight,
            ssim_weight=self.ssim_weight,
            l1_weight=self.l1_weight,
            sideband_phase_weight=self.sideband_phase_weight,
            peak_fidelity_weight=self.peak_fidelity_weight,
            poisson_nll_weight=self.poisson_nll_weight,
            use_normalization=use_normalization,
            use_ema=use_ema,
            ema_decay=self.ema_decay,
            norm_update_mode=norm_update_mode,
            norm_method=self.norm_method,
            sb_size_factor=self.sb_size_factor,
            use_sideband_loss=self.use_sideband_loss,
            use_peak_fidelity=self.use_peak_fidelity,
            peak_attenuation_penalty=self.peak_attenuation_penalty,
            amp_power=self.amp_power,
            use_poisson_nll=False,          
            poisson_eps=self.poisson_eps,
            log_freq=self.log_freq,
        )

    def build_switch_callback(self, loss_fn, switch_at_epoch=None,
                              poisson_transition=None, keep_l1=None, keep_l2=None,
                              epoch_offset=0):

        if self.loss_mode != 'poisson':
            return None
        switch_at_epoch = self.switch_at_epoch if switch_at_epoch is None else switch_at_epoch
        poisson_transition = (self.poisson_transition if poisson_transition is None
                              else poisson_transition)
        keep_l1 = self.keep_l1 if keep_l1 is None else keep_l1
        keep_l2 = self.keep_l2 if keep_l2 is None else keep_l2
        switch_at_epoch = switch_at_epoch if (switch_at_epoch or 0) > 0 else None

        if self.switch_patience > 0:

            return AdaptivePoissonSwitchCallback(
                loss_fn=loss_fn,
                patience=self.switch_patience,
                min_epoch=self.switch_min_epoch,
                min_delta_psnr=self.switch_min_delta_psnr,
                min_delta_ssim=self.switch_min_delta_ssim,
                transition_epochs=poisson_transition if poisson_transition > 0 else 0,
                poisson_weight=self.poisson_weight,
                keep_l1=keep_l1,
                keep_l2=keep_l2,
                fixed_switch_local_epoch=switch_at_epoch,
                epoch_offset=epoch_offset,
            )


        if switch_at_epoch is not None:
            switch_local, cb_mode = switch_at_epoch, ('gradual' if poisson_transition > 0 else 'hard')
        elif poisson_transition > 0:
            switch_local, cb_mode = 1, 'gradual'
        else:
            return None
        return LossSwitchCallback(
            loss_fn=loss_fn,
            switch_at_local_epoch=switch_local,
            mode=cb_mode,
            transition_epochs=poisson_transition if poisson_transition > 0 else 0,
            poisson_weight=self.poisson_weight,
            keep_l1=keep_l1,
            keep_l2=keep_l2,
            epoch_offset=epoch_offset,
        )

    def describe(self):
        """Return a summary printed in the log header at training start for reproducibility."""
        use_norm, use_ema, upd = self.resolve_norm()
        lines = ["Loss config:", f"  mode:       {self.loss_mode}"]
        w = [('L1', self.l1_weight), ('L2', self.l2_weight), ('SSIM', self.ssim_weight)]
        if self.use_sideband_loss:
            w.append(('sideband phase', self.sideband_phase_weight))
        if self.use_peak_fidelity:
            w.append(('peak fidelity', self.peak_fidelity_weight))
        lines.append("  rawweights:   " + ', '.join(f"{n}={v:g}" for n, v in w))
        lines.append("              (normalized at runtime to sum to 1)")
        if use_norm:
            lines.append(f"  per-term normalization: enabled, baseline update={upd}, EMA={'yes' if use_ema else 'no'}"
                         f"{f', decay={self.ema_decay:g}' if use_ema else ''}, "
                         f"compression function={self.norm_method}")
            if self.norm_method == 'soft':
                lines.append("               soft = 2*(sigmoid(r)-0.5); saturates when a term is much larger than its baseline"
                             "and suppresses gradients; use log or sqrt for long runs")
        else:
            lines.append("  per-term normalization: disabled (terms are weighted in raw scale)")
        if self.loss_mode == 'poisson':
            how = (f"adaptive(patience={self.switch_patience}, min_epoch={self.switch_min_epoch}, "
                   f"latest fallback epoch={self.switch_at_epoch})"
                   if self.switch_patience > 0 else f"fixed epoch={self.switch_at_epoch}")
            lines.append(f"  Poisson switch:   {how}, transition {self.poisson_transition} epoch, "
                         f"after switch keep_l1={self.keep_l1:g}, keep_l2={self.keep_l2:g}")
        else:
            lines.append("  Poisson switch:   disabled")
        return '\n'.join(lines)


def add_loss_arguments(parser):
    """Register all loss-related parameters with argparse. Defaults match the pre-refactor hard-coded behavior value by value."""
    # ---- scheduling axis ----
    parser.add_argument('--loss_mode', default='normalized',
                        choices=['l1l2', 'poisson', 'normalized'],
                        help='loss-weight schedule: l1l2=L1/L2 throughout; poisson=start with L1/L2, then switch to Poisson NLL(default); '
                             'normalized=multi-term weighted loss with per-term normalization enabled by default (no Poisson switch).'
                             'All three modes use the same underlying NormalizedLoss class; '
                             'they differ only in weight scheduling and normalization')
    parser.add_argument('--switch_at_epoch', default=25, type=int,
                        help='in poisson mode, latest fallback: force the switch at this epoch even if metrics are still improving')
    parser.add_argument('--poisson_transition', default=5, type=int,
                        help='gradual transition epoch count from L1/L2 to Poisson NLL; 0 means hard switch')
    parser.add_argument('--poisson_weight', default=1.0, type=float,
                        help='target Poisson NLL weight after the switch completes')
    parser.add_argument('--keep_l1', default=0.1, type=float,
                        help='L1 weight retained after switching to Poisson NLL')
    parser.add_argument('--keep_l2', default=0.0, type=float,
                        help='L2 weight retained after switching to Poisson NLL')
    parser.add_argument('--switch_patience', dest='switch_patience', default=3, type=int,
                        help='adaptive-switch patience: number of consecutive validation PSNR/SSIM evaluations without significant improvement before '
                             'switching to Poisson NLL. 0 = disable adaptive switching (use fixed epoch instead)')
    parser.add_argument('--switch_min_epoch', default=20, type=int,
                        help='earliest epoch at which adaptive Poisson switching is allowed')
    parser.add_argument('--switch_min_delta_psnr', default=0.04, type=float,
                        help='minimum PSNR dB improvement required to reset adaptive-switch patience')
    parser.add_argument('--switch_min_delta_ssim', default=5e-4, type=float,
                        help='minimum SSIM improvement required to reset adaptive-switch patience')

    # ---- raw weights for each term ----
    parser.add_argument('--l1_weight', default=1.0, type=float, help='L1 (MAE) term weight')
    parser.add_argument('--l2_weight', default=1.0, type=float, help='L2 (MSE) term weight')
    parser.add_argument('--ssim_weight', default=0.0, type=float, help='SSIM term weight')
    parser.add_argument('--sideband_phase_weight', default=0.0, type=float,
                        help='single-sideband phase loss term weight; requires also setting --use_sideband_loss')
    parser.add_argument('--peak_fidelity_weight', default=0.0, type=float,
                        help='sideband peak-fidelity loss term weight; requires also setting --use_peak_fidelity')
    parser.add_argument('--poisson_nll_weight', default=0.0, type=float,
                        help='initial weight for the Poisson NLL term; overridden by --poisson_weight at switch time in poisson mode')

    # ---- extra loss terms ----
    parser.add_argument('--use_sideband_loss', default=False,
                        action=argparse.BooleanOptionalAction,
                        help='whether to enable single-sideband phase loss (disabled by default)')
    parser.add_argument('--use_peak_fidelity', default=False,
                        action=argparse.BooleanOptionalAction,
                        help='whether to enable sideband peak-fidelity loss v2 (disabled by default)')
    parser.add_argument('--sb_size_factor', default=0.06, type=float,
                        help='radius ratio for single-sideband extraction, shared by phase and peak-fidelity losses')
    parser.add_argument('--peak_attenuation_penalty', default=3.0, type=float,
                        help='asymmetric penalty coefficient for attenuated peak height in peak-fidelity loss')
    parser.add_argument('--amp_power', default=1.0, type=float,
                        help='amplitude-weighting exponent for peak-fidelity loss; 1.0=linear, 2.0=quadratic focusing')
    parser.add_argument('--poisson_eps', default=1e-6, type=float,
                        help='numerical lower bound for Poisson NLL to avoid log(0)')

    # ---- normalization axis ----
    parser.add_argument('--loss_norm_mode', default='auto',
                        choices=['auto', 'off', 'ema', 'max', 'mean', 'fixed'],
                        help='update mode for per-term normalization baselines: off=no normalization (current default behavior); '
                             'ema=update baselines with per-epoch exponential moving averages; max=historical maximum; mean=historical mean; '
                             'fixed=initialize from the first batch and then keep fixed; '
                             'auto=use ema when --loss_mode is normalized, otherwise off')
    parser.add_argument('--ema_decay', default=0.999, type=float,
                        help='EMA baseline decay rate')
    parser.add_argument('--norm_method', default='soft',
                        choices=['soft', 'log', 'sqrt', 'softplus'],
                        help='normalizationcompression function; soft=2*(sigmoid(r)-0.5)')
    parser.add_argument('--log_freq', dest='log_freq', default=100, type=int,
                        help='step interval for loss-breakdown logging')
    return parser


__all__ = [
    'auto_detect_sideband_tf', 'extract_sideband_with_auto_detection',
    'sideband_phase_loss_simple', 'sideband_peak_fidelity_loss_v2',
    'poisson_nll_loss', 'NormalizedLoss', 'mse',
    'LossSwitchCallback', 'AdaptivePoissonSwitchCallback',
    'LossConfig', 'add_loss_arguments',
]

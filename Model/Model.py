import tensorflow as tf
from tensorflow.keras.layers import Layer, Conv2D, LayerNormalization

from Components import (
    PerImageMeanScale,
    RestoreImageScale,
    AutoSidebandDetector,
    SidebandMaskGenerator,
    FourierUnit,
    SpectralTransformer,
    FFCBlock,
    ConvResidualBlock,
    AntialiasDownsample,
    AntialiasUpsample,
    FixedBlurDownsample,
    NoPreblurDownsample,
    StrictLowpassDownsample,
    ReflectBlurUpsample,
    BilinearOnlyUpsample,
    ImprovedFrequencyAwareOutput_denoise,
    SidebandAwareFrequencyProcessor,
    OptimizedGatedDconvFFN,
    WindowAttention,
    WindowAttentionBlock,
    EfficientDecoderCrossAttention,
    MultiScaleMaskGenerator,
    BypassGate,
    LayerScale,
    ConfidenceScale,
    DOWNSAMPLE_REGISTRY,
    UPSAMPLE_REGISTRY,
    build_downsample,
    build_upsample,
)

@tf.keras.utils.register_keras_serializable(package='HologramDenoiser')
class FFCEncoder(Layer):
    """FFC encoder"""

    def __init__(self, embed_dims, ratio_global, gamma_init, spectral_mode,
                 use_mask_channel, downsample_defaults, ffc_start_stage,
                 downsample_type, downsample_kwargs=None,
                 **kwargs):
        super().__init__(**kwargs)
        self.embed_dims = embed_dims
        self.num_stages = len(embed_dims)
        self.ratio_global = ratio_global
        self.gamma_init = gamma_init
        self.spectral_mode = spectral_mode
        self.use_mask_channel = use_mask_channel

        self.downsample_defaults = dict(downsample_defaults or {})
        self.ffc_start_stage = ffc_start_stage
        self.downsample_type = downsample_type
        self.downsample_kwargs = dict(downsample_kwargs or {})

    def build(self, input_shape):
        self.stage_blocks = []
        self.downsample_layers = []

        for i in range(self.num_stages):
            channels = self.embed_dims[i]
            next_ch = self.embed_dims[i + 1] if i + 1 < self.num_stages else channels * 2

            if i >= self.ffc_start_stage:
                self.stage_blocks.append(
                    FFCBlock(channels, ratio_global=self.ratio_global,
                             gamma_init=self.gamma_init,
                             spectral_mode=self.spectral_mode,
                             use_mask_channel=self.use_mask_channel,
                             name=f'ffc_enc_{i}'))
            else:
                self.stage_blocks.append(
                    ConvResidualBlock(channels, name=f'spatial_enc_{i}'))


            self.downsample_layers.append(
                build_downsample(
                    self.downsample_type,
                    out_channels=next_ch,
                    global_defaults=self.downsample_defaults,
                    extra_kwargs=self.downsample_kwargs,
                    layer_name=f'downsample_{i}'))
        super().build(input_shape)

    def call(self, x, sideband_masks, training=None):
        """
        Args:
            sideband_masks: list of masks, one per stage resolution
        """
        features = []
        for i in range(self.num_stages):
            mask = sideband_masks[i] if i < len(sideband_masks) else None
            block = self.stage_blocks[i]
            if i >= self.ffc_start_stage:
                x = block(x, sideband_mask=mask, training=training)
            else:
                x = block(x, training=training)
            features.append(x)
            x = self.downsample_layers[i](x, training=training)
        return features, x

    def get_config(self):
        config = super().get_config()
        config.update({
            'embed_dims': self.embed_dims,
            'ratio_global': self.ratio_global,
            'gamma_init': self.gamma_init,
            'spectral_mode': self.spectral_mode,
            'use_mask_channel': self.use_mask_channel,
            'downsample_defaults': self.downsample_defaults,
            'ffc_start_stage': self.ffc_start_stage,
            'downsample_type': self.downsample_type,
            'downsample_kwargs': self.downsample_kwargs,
        })
        return config


@tf.keras.utils.register_keras_serializable(package='HologramDenoiser')
class FFCDecoder(Layer):
    """FFC decoder"""

    def __init__(self, embed_dims, ratio_global, gamma_init, spectral_mode,
                 use_mask_channel,
                 use_cross_attention, cross_attn_num_heads,
                 cross_attn_q_downsample, cross_attn_kv_downsample,
                 ffc_start_stage,
                 upsample_type, upsample_blur_size, upsample_kwargs=None,
                 **kwargs):
        super().__init__(**kwargs)
        self.embed_dims = embed_dims
        self.num_stages = len(embed_dims)
        self.ratio_global = ratio_global
        self.gamma_init = gamma_init
        self.spectral_mode = spectral_mode
        self.use_mask_channel = use_mask_channel
        self.use_cross_attention = use_cross_attention
        self.cross_attn_num_heads = cross_attn_num_heads
        self.cross_attn_q_downsample = cross_attn_q_downsample
        self.cross_attn_kv_downsample = cross_attn_kv_downsample
        self.ffc_start_stage = ffc_start_stage
        self.upsample_type = upsample_type
        self.upsample_blur_size = upsample_blur_size
        self.upsample_kwargs = dict(upsample_kwargs or {})

    def build(self, input_shape):
        self.upsample_layers = []
        self.stage_blocks = []
        self.skip_convs = []
        self.fusion_conv1x1 = []
        self.fusion_conv3x3 = []
        self.fusion_bn = []

        for i, channels in enumerate(self.embed_dims):

            self.upsample_layers.append(
                build_upsample(
                    self.upsample_type,
                    out_channels=channels,
                    blur_kernel_size=self.upsample_blur_size,
                    extra_kwargs=self.upsample_kwargs,
                    layer_name=f'upsample_{i}'))
            self.skip_convs.append(
                Conv2D(channels, 1, padding='same', use_bias=False, name=f'skip_conv_{i}'))
            self.fusion_conv1x1.append(
                Conv2D(channels, 1, padding='same', use_bias=False, name=f'fusion_1x1_{i}'))
            self.fusion_conv3x3.append(
                Conv2D(channels, 3, padding='same', use_bias=False, name=f'fusion_3x3_{i}'))
            self.fusion_bn.append(LayerNormalization(epsilon=1e-6, name=f'fusion_bn_{i}'))
            enc_stage_idx = self.num_stages - 1 - i
            if enc_stage_idx >= self.ffc_start_stage:
                self.stage_blocks.append(
                    FFCBlock(channels, ratio_global=self.ratio_global,
                             gamma_init=self.gamma_init,
                             spectral_mode=self.spectral_mode,
                             use_mask_channel=self.use_mask_channel,
                             name=f'ffc_dec_{i}'))
            else:
                self.stage_blocks.append(
                    ConvResidualBlock(channels, name=f'spatial_dec_{i}'))

        if self.use_cross_attention:
            self.cross_attention = EfficientDecoderCrossAttention(
                dim=self.embed_dims[0],
                num_heads=self.cross_attn_num_heads,
                q_downsample=self.cross_attn_q_downsample,
                kv_downsample=self.cross_attn_kv_downsample)
        super().build(input_shape)

    def call(self, x, encoder_features, sideband_masks, training=None):
        for i in range(self.num_stages):
            x = self.upsample_layers[i](x, training=training)

            skip_idx = self.num_stages - 1 - i
            if skip_idx < len(encoder_features):
                skip = encoder_features[skip_idx]
                if i == 0 and self.use_cross_attention:
                    x = self.cross_attention(x, skip, training=training)
                skip = self.skip_convs[i](skip)
                x = x + skip

                x = self.fusion_conv1x1[i](x)
                x = self.fusion_conv3x3[i](x)
                x = self.fusion_bn[i](x, training=training)
                x = tf.nn.relu(x)

            mask_idx = self.num_stages - 1 - i
            mask = sideband_masks[mask_idx] if mask_idx < len(sideband_masks) else None
            block = self.stage_blocks[i]
            if mask_idx >= self.ffc_start_stage:
                x = block(x, sideband_mask=mask, training=training)
            else:
                x = block(x, training=training)
        return x

    def get_config(self):
        config = super().get_config()
        config.update({
            'embed_dims': self.embed_dims,
            'ratio_global': self.ratio_global,
            'gamma_init': self.gamma_init,
            'spectral_mode': self.spectral_mode,
            'use_mask_channel': self.use_mask_channel,
            'use_cross_attention': self.use_cross_attention,
            'cross_attn_num_heads': self.cross_attn_num_heads,
            'cross_attn_q_downsample': self.cross_attn_q_downsample,
            'cross_attn_kv_downsample': self.cross_attn_kv_downsample,
            'ffc_start_stage': self.ffc_start_stage,
            'upsample_type': self.upsample_type,
            'upsample_blur_size': self.upsample_blur_size,
            'upsample_kwargs': self.upsample_kwargs,
        })
        return config


def build_optimized_hologram_denoiser(

    input_shape,
    # ---- Model architecture ----
    embed_dims,
    num_heads,
    window_sizes,
    mlp_ratio,
    num_bottleneck_blocks,
    ratio_global,
    ffc_start_stage,
    bottleneck_channels,
    bottleneck_mlp_ratio,
    bottleneck_num_heads,
    # ---- Transformer / attention ----
    attn_dropout,
    use_cross_attention,
    cross_attn_num_heads,
    cross_attn_q_downsample,
    cross_attn_kv_downsample,
    # ---- Automatic sideband-detection module ----
    sb_min_radius_ratio,
    sb_max_radius_ratio,
    sb_fixed_radius_ratio,
    sb_max_radius_to_distance_ratio,
    sb_search_region_ratio,
    # ---- Sideband mask generation ----
    sb_fallback_radius_ratio,
    sb_dc_radius_ratio,
    # ---- Frequency-domain prior ----
    use_frequency_filter,
    fu_gamma_init,
    ffc_spectral_mode,
    ffc_use_mask_channel,
    freq_processor_reduction_ratio,
    # ---- Frequency-domain output fusion ----
    use_freq_output_fusion,
    freq_output_phase_protection,
    freq_output_sideband_trust,
    freq_output_amp_preservation,
    # ---- Down/up-sampling strategy ----
    antialias_blur_size,
    upsample_blur_size,
    downsample_type,
    upsample_type,
    freq_cutoff_ratio,
    freq_transition_ratio,
    learnable_fusion,
    carrier_freq_ratio,
    # ---- Input scale ----
    use_per_image_scale,
    per_image_scale_eps,
    # ---- Runtime switches ----
    initial_sideband_bypass,
    downsample_kwargs=None,
    upsample_kwargs=None,
):
 
    base_channels = embed_dims[0]
    num_encoder_stages = len(embed_dims)
    bottleneck_ch = bottleneck_channels or embed_dims[-1]
    bn_mlp_ratio = bottleneck_mlp_ratio or mlp_ratio
    bn_num_heads = bottleneck_num_heads or num_heads[-1]
    window_size = window_sizes[-1] if window_sizes else 8
 
    # ---- Input ----
    inputs = tf.keras.Input(shape=input_shape, name='hologram_input')
    if use_per_image_scale:
        model_inputs, image_scale = PerImageMeanScale(
            eps=per_image_scale_eps,
            name='per_image_mean_scale')(inputs)
    else:
        model_inputs = inputs
        image_scale = None
 
    # ---- Automatic sideband detection (always built; weights always exist)----
    sideband_detector = AutoSidebandDetector(
        min_radius_ratio=sb_min_radius_ratio,
        max_radius_ratio=sb_max_radius_ratio,
        fixed_radius_ratio=sb_fixed_radius_ratio,
        max_radius_to_distance_ratio=sb_max_radius_to_distance_ratio,
        search_region_ratio=sb_search_region_ratio,
        name='sideband_detector')
    mask_generator = SidebandMaskGenerator(
        fallback_radius_ratio=sb_fallback_radius_ratio,
        dc_radius_ratio=sb_dc_radius_ratio,
        name='mask_generator')
 
    peak_position, confidence, estimated_radius = sideband_detector(model_inputs)
    sideband_mask, conjugate_mask, sideband_pair_mask = mask_generator(
        model_inputs, peak_position, confidence, estimated_radius)
 
    # Sideband bypass switch: apply gating to sideband_mask
    # bypass=True: mask is all zeros, so FourierUnit does not distinguish sideband/background.
    # bypass=False: mask is passed through for sideband-aware processing.
    sideband_gate = BypassGate(
        initial_bypass=initial_sideband_bypass,
        name='sideband_gate'
    )
    sideband_mask = sideband_gate(sideband_mask)
    conjugate_mask = sideband_gate(conjugate_mask)
    sideband_pair_mask = sideband_gate(sideband_pair_mask)
 

    multiscale_mask_gen = MultiScaleMaskGenerator(num_encoder_stages, name='multiscale_masks')
    multi_scale_masks = multiscale_mask_gen(sideband_pair_mask)
 
    # ---- Stem ----
    stem = tf.keras.Sequential([
        Conv2D(base_channels, 3, padding='same', use_bias=False),
        LayerNormalization(epsilon=1e-6),
        Activation('relu')
    ], name='stem')
    spatial_features = stem(model_inputs)

    if use_frequency_filter:
        freq_processor = SidebandAwareFrequencyProcessor(
            out_channels=base_channels,
            reduction_ratio=freq_processor_reduction_ratio, name='freq_processor')
        channel_attn, spatial_attn = freq_processor(model_inputs, sideband_mask)
 

        freq_gate = BypassGate(
            initial_bypass=initial_sideband_bypass,
            name='freq_gate'
        )
        channel_attn = freq_gate(channel_attn)
        spatial_attn = freq_gate(spatial_attn)

        sb_delta = spatial_features * channel_attn        # per-channel proposed correction
        sb_delta = sb_delta * (1.0 + spatial_attn)        # apply spatial weighting

        sb_delta = ConfidenceScale(name='sideband_conf_scale')(
            [sb_delta, confidence])                       # per-image confidence attenuation

        sb_delta = LayerScale(init_value=0.0, name='sideband_layerscale')(sb_delta)

        x = spatial_features + sb_delta                   # additive injection
    else:
        x = spatial_features
 
    # ---- FFC encoder----
    encoder = FFCEncoder(
        embed_dims=embed_dims,
        ratio_global=ratio_global,
        gamma_init=fu_gamma_init,
        spectral_mode=ffc_spectral_mode,
        use_mask_channel=ffc_use_mask_channel,

        downsample_defaults={
            'blur_kernel_size': antialias_blur_size,
            'freq_cutoff_ratio': freq_cutoff_ratio,
            'freq_transition_ratio': freq_transition_ratio,
            'learnable_fusion': learnable_fusion,
            'carrier_freq_ratio': carrier_freq_ratio,
        },
        ffc_start_stage=ffc_start_stage,
        downsample_type=downsample_type,
        downsample_kwargs=downsample_kwargs,
        name='ffc_encoder')
    encoder_features, x = encoder(x, multi_scale_masks)
 
    # ---- Bottleneck ----
    bottleneck_in = Conv2D(bottleneck_ch, 1, padding='same', name='bottleneck_in')
    x = bottleneck_in(x)
 
    for i in range(num_bottleneck_blocks):
        shift = 0 if i % 2 == 0 else window_size // 2
        block = WindowAttentionBlock(
            dim=bottleneck_ch,
            num_heads=bn_num_heads,
            window_size=window_size,
            shift_size=shift,
            mlp_ratio=bn_mlp_ratio,
            dropout=attn_dropout,
            name=f'bottleneck_block_{i}')
        x = block(x)
 
    # ---- FFC decoder----
    decoder_embed_dims = list(reversed(embed_dims))
    decoder = FFCDecoder(
        embed_dims=decoder_embed_dims,
        ratio_global=ratio_global,
        gamma_init=fu_gamma_init,
        spectral_mode=ffc_spectral_mode,
        use_mask_channel=ffc_use_mask_channel,
        use_cross_attention=use_cross_attention,
        cross_attn_num_heads=cross_attn_num_heads,
        cross_attn_q_downsample=cross_attn_q_downsample,
        cross_attn_kv_downsample=cross_attn_kv_downsample,
        ffc_start_stage=ffc_start_stage,
        upsample_type=upsample_type,
        upsample_blur_size=upsample_blur_size,
        upsample_kwargs=upsample_kwargs,
        name='ffc_decoder')
    x = decoder(x, encoder_features, multi_scale_masks)
 
    # ---- Output head ----
    residual_head = Conv2D(
        1, 3, padding='same', dtype='float32',
        kernel_initializer='zeros',
        bias_initializer='zeros',
        name='residual_head')
    residual = residual_head(x)
    denoised = tf.keras.layers.Add(dtype='float32', name='residual_add')(
        [model_inputs, residual])
    denoised = Activation('relu', dtype='float32', name='output_nonneg')(denoised)
        
    
    # ---- Frequency-domain output fusion ----
    if use_freq_output_fusion:
        output_protection_mask = tf.keras.layers.Maximum(name='output_protection_mask')(
            [sideband_mask, conjugate_mask])
        freq_output = ImprovedFrequencyAwareOutput_denoise(
            initial_phase_protection=freq_output_phase_protection,
            sideband_trust=freq_output_sideband_trust,
            amplitude_preservation=freq_output_amp_preservation,
            name='freq_output_fusion')
        output = freq_output(denoised, model_inputs, output_protection_mask)
    else:
        output = denoised

    if use_per_image_scale:
        output = RestoreImageScale(name='restore_raw_scale')([output, image_scale])
 
    model = tf.keras.Model(inputs=inputs, outputs=output, name='Hologram_Denoiser')
    return model



CUSTOM_OBJECTS = {
    'PerImageMeanScale': PerImageMeanScale,
    'RestoreImageScale': RestoreImageScale,
    'AutoSidebandDetector': AutoSidebandDetector,
    'SidebandMaskGenerator': SidebandMaskGenerator,
    'FourierUnit': FourierUnit,
    'SpectralTransformer': SpectralTransformer,
    'FFCBlock': FFCBlock,
    'ConvResidualBlock': ConvResidualBlock,
    'AntialiasDownsample': AntialiasDownsample,
    'AntialiasUpsample': AntialiasUpsample,
    'FixedBlurDownsample': FixedBlurDownsample,
    'NoPreblurDownsample': NoPreblurDownsample,
    'StrictLowpassDownsample': StrictLowpassDownsample,
    'ReflectBlurUpsample': ReflectBlurUpsample,
    'BilinearOnlyUpsample': BilinearOnlyUpsample,
    'ImprovedFrequencyAwareOutput_denoise': ImprovedFrequencyAwareOutput_denoise,
    'SidebandAwareFrequencyProcessor': SidebandAwareFrequencyProcessor,
    'OptimizedGatedDconvFFN': OptimizedGatedDconvFFN,
    'WindowAttention': WindowAttention,
    'WindowAttentionBlock': WindowAttentionBlock,
    'EfficientDecoderCrossAttention': EfficientDecoderCrossAttention,
    'FFCEncoder': FFCEncoder,
    'FFCDecoder': FFCDecoder,
    'MultiScaleMaskGenerator': MultiScaleMaskGenerator,
    'BypassGate': BypassGate,
    'LayerScale': LayerScale,
    'ConfidenceScale': ConfidenceScale,
}

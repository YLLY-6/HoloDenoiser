"""
Hologram denoising - training entry point

Module layout:
  Model_FFT.py  model layers
  data_generator_tif.py     data loading
  losses.py                 all loss functions, loss-switch scheduling, and LossConfig
  callbacks.py              training-time monitoring and recording (metrics / logs / CSV / gradients / plot orchestration)
  visualize.py              plotting-only functions
  Train_model.py            argument parsing, data/model assembly, and training loop
"""

import argparse
import logging
import os
from dataclasses import dataclass, field

import numpy as np
import tensorflow as tf
from tensorflow.keras import mixed_precision
# Set the global policy before model creation; losses and metrics explicitly cast back to float32 for numerical stability.

mixed_precision.set_global_policy('mixed_float16')

from keras.callbacks import ModelCheckpoint


import data_generator_tif as dg
from Model import DOWNSAMPLE_REGISTRY, UPSAMPLE_REGISTRY, build_optimized_hologram_denoiser
import losses as LS
from losses import LossConfig, add_loss_arguments, mse
from callbacks import (
    PSNR_SSIM_Callback, LoggingCallback, LossPlotCallback, GlobalCSVLogger,
    DenoiserTrainingModel,
    SaveEveryEpoch, StageCosineDecayCallback,
)

tf.get_logger().setLevel('ERROR')


def set_sideband_bypass(model, bypass: bool):
    """
    Toggle the model sideband-detection switch
 
    Args:
        model: keras Model
        bypass: True = disable sideband (patch-training stage)
                False = enable sideband (full-image fine-tuning stage)
    """
    for layer_name in ['sideband_gate', 'freq_gate']:
        try:
            layer = model.get_layer(layer_name)
            layer.bypass.assign(bypass)
        except ValueError:
            pass  

    status = "disabled" if bypass else "enabled"
    print(f" Sideband detection {status} (bypass={bypass})")


# ModelConfig: all hyperparameters for the model architecture and physics prior

@dataclass
class ModelConfig:
    # ---- model architecture ----
    embed_dims: list
    num_heads: list
    window_sizes: list
    mlp_ratio: float
    num_bottleneck_blocks: int
    ratio_global: float
    ffc_start_stage: int
    bottleneck_channels: object
    bottleneck_mlp_ratio: object
    bottleneck_num_heads: object
    # ---- Transformer / attention ----
    attn_dropout: float
    use_cross_attention: bool
    cross_attn_num_heads: int
    cross_attn_q_downsample: int
    cross_attn_kv_downsample: int
    # ---- automatic sideband-detection module ----
    sb_min_radius_ratio: float
    sb_max_radius_ratio: float
    sb_fixed_radius_ratio: float
    sb_max_radius_to_distance_ratio: float
    sb_search_region_ratio: float
    # ---- sideband mask generation ----
    sb_fallback_radius_ratio: float
    sb_dc_radius_ratio: float
    # ---- frequency-domain prior ----
    use_frequency_filter: bool
    fu_gamma_init: float
    ffc_spectral_mode: str
    ffc_use_mask_channel: bool
    freq_processor_reduction_ratio: int
    # ---- frequency-domain output fusion ----
    use_freq_output_fusion: bool
    freq_output_phase_protection: float
    freq_output_sideband_trust: float
    freq_output_amp_preservation: float
    # ---- down/up-sampling strategy ----
    antialias_blur_size: int
    upsample_blur_size: int
    downsample_type: str
    upsample_type: str
    freq_cutoff_ratio: float
    freq_transition_ratio: float
    learnable_fusion: bool
    carrier_freq_ratio: object
    downsample_kwargs: dict = field(default_factory=dict)
    upsample_kwargs: dict = field(default_factory=dict)
    # ---- input scale ----
    use_per_image_scale: bool = False
    per_image_scale_eps: float = 1e-6

    @classmethod
    def from_args(cls, args):

        names = set(cls.__dataclass_fields__)
        kw = {k: v for k, v in vars(args).items() if k in names}
        kw['downsample_kwargs'] = parse_kv_pairs(getattr(args, 'downsample_kwargs', []))
        kw['upsample_kwargs'] = parse_kv_pairs(getattr(args, 'upsample_kwargs', []))
        return cls(**kw)

    def build_model(self, input_shape, initial_sideband_bypass):
        """Expand all fields and pass them to the builder; the builder side has no fallback defaults."""
        return build_optimized_hologram_denoiser(
            input_shape=input_shape,
            initial_sideband_bypass=initial_sideband_bypass,
            **{f: getattr(self, f) for f in self.__dataclass_fields__},
        )

    def sideband_params(self):

        return {
            'min_radius_ratio': self.sb_min_radius_ratio,
            'max_radius_ratio': self.sb_max_radius_ratio,
            'fixed_radius_ratio': self.sb_fixed_radius_ratio,
            'max_radius_to_distance_ratio': self.sb_max_radius_to_distance_ratio,
            'search_region_ratio': self.sb_search_region_ratio,
            'fallback_radius_ratio': self.sb_fallback_radius_ratio,
            'dc_radius_ratio': self.sb_dc_radius_ratio,
        }

    def describe(self):
        """Print to the log header at training start for reproducibility."""
        L = ["Model config:"]
        L.append(f"  architecture:       embed_dims={self.embed_dims}, heads={self.num_heads}, "
                 f"windows={self.window_sizes}, mlp_ratio={self.mlp_ratio:g}")
        L.append(f"              bottleneck x {self.num_bottleneck_blocks}, "
                 f"ratio_global={self.ratio_global:g}, ffc_start_stage={self.ffc_start_stage}")
        L.append(f"  attention:     dropout={self.attn_dropout:g}, "
                 f"cross_attn={'on' if self.use_cross_attention else 'off'}"
                 f"(heads={self.cross_attn_num_heads}, q/kv downsampling="
                 f"{self.cross_attn_q_downsample}/{self.cross_attn_kv_downsample})")
        L.append(f"  sideband detection:   radius_ratio=[{self.sb_min_radius_ratio:g}, "
                 f"{self.sb_max_radius_ratio:g}], fixed={self.sb_fixed_radius_ratio:g}, "
                 f"max_r/d={self.sb_max_radius_to_distance_ratio:g}, "
                 f"search={self.sb_search_region_ratio:g}")
        L.append(f"  mask generation:   fallback={self.sb_fallback_radius_ratio:g}, "
                 f"dc={self.sb_dc_radius_ratio:g}")
        L.append(f"  frequency-domain prior:   {'on' if self.use_frequency_filter else 'off'}, "
                 f"FU mode={self.ffc_spectral_mode}"
                 f"{f'(gamma_init={self.fu_gamma_init:g})' if self.ffc_spectral_mode == 'residual' else ''}, "
                 f"mask channel={'on' if self.ffc_use_mask_channel else 'off'}, "
                 f"reduction_ratio={self.freq_processor_reduction_ratio}")
        L.append(f"  output fusion:   {'on' if self.use_freq_output_fusion else 'off'}, "
                 f"phase protection={self.freq_output_phase_protection:g}, "
                 f"sideband trust={self.freq_output_sideband_trust:g}, "
                 f"amplitude preservation={self.freq_output_amp_preservation:g}")
        L.append(f"  Down/up-sampling:   {self.downsample_type} + {self.upsample_type}, "
                 f"downsampling blur={self.antialias_blur_size}, upsampling blur={self.upsample_blur_size}")
        if self.downsample_type == 'learnable_double_blur':

            dk = self.downsample_kwargs
            cut = dk.get('freq_cutoff_ratio', self.freq_cutoff_ratio)
            tra = dk.get('freq_transition_ratio', self.freq_transition_ratio)
            fus = dk.get('learnable_fusion', self.learnable_fusion)
            car = dk.get('carrier_freq_ratio', self.carrier_freq_ratio)
            L.append(f"              frequency branch: cutoff={cut:g}, transition band={tra:g}, "
                     f"fusion weights {'learnable' if fus else 'fixed 0.5/0.5'}"
                     f"{f', carrier_freq_ratio={car:g}' if car else ''}")
        if self.downsample_kwargs:
            L.append(f"              extra downsampling params: {self.downsample_kwargs}")
        if self.upsample_kwargs:
            L.append(f"              extra upsampling params: {self.upsample_kwargs}")
        L.append(f"  input scale:   per-image mean normalization={'on' if self.use_per_image_scale else 'off'}, "
                 f"eps={self.per_image_scale_eps:g}")
        return '\n'.join(L)


def train_model(train_data, val_data, doserates, rates, epochs, batch_size,
                lr, save_dir, model_config, loss_config,
                stages=None,
                val_batch_size=None,
                visualization_interval=4,
                train_metric_samples=64,
                train_metric_batch_size=8,
                early_stop_start_epoch=40,
                early_stop_patience=5,
                psnr_min_delta=1e-4,
                ssim_min_delta=1e-5,
                save_every=1,
                max_train_samples=None,
                max_val_samples=None,
                bidirectional_low_dose=False,
                bidirectional_doserates=None,
                input_scale_mode='none',
                global_scale_value=None,
                ):
    """
    Full-image training entry point

    stages configuration notes:
      each stage dict may include the following loss-switch fields (all optional):
        loss_mode:           
        switch_at_epoch:     local epoch at which switching starts (only when loss_mode='poisson')
        poisson_transition:  number of epochs for gradual transition (0 = hard switch)
        keep_l1:             L1 weight retained after switching (uses loss_config.keep_l1 if omitted)
        keep_l2:             L2 weight retained after switching (uses loss_config.keep_l2 if omitted)
 
    Standard full-image training configuration:
    stages = [
        {'patch_size': None, 'batch_size': 40, 'epochs': 200, 'lr': 3e-4,
         'use_sideband': True, 'patches_per_image': 1,
         'loss_mode': 'l1l2', 'switch_at_epoch': None,
         'poisson_transition': 0, 'keep_l1': 0.1, 'keep_l2': 0.0},
    ]
    """
 
    if stages is None:
        stages = [
            {'patch_size': None, 'batch_size': batch_size, 'epochs': epochs,
             'lr': lr, 'use_sideband': True, 'patches_per_image': 1,
             'loss_mode': 'l1l2', 'switch_at_epoch': None,
             'poisson_transition': 0,
             'keep_l1': loss_config.keep_l1, 'keep_l2': loss_config.keep_l2}
        ]
 
    tf.config.run_functions_eagerly(False)
    os.makedirs(save_dir, exist_ok=True)
 
    combined_loss = loss_config.build_loss()
    print()
    print(model_config.describe())
    print()
    print(loss_config.describe())
 
    # ---- data generator ----
    print('Loading data...')
    print("Training target mode: Noise2Noise (noisy to noisy self-supervised)")

    train_generator = dg.DataGenerator_N2N_Patch(
        base_paths=train_data,
        doserates=doserates,
        rates=rates,
        data_type='train',
        batch_size=stages[0]['batch_size'],
        use_normalization=None,
        max_samples=max_train_samples,
        load_clean=False,
        patch_size=stages[0].get('patch_size', None),
        patches_per_image=stages[0].get('patches_per_image', 1),
        bidirectional_low_dose=bidirectional_low_dose,
        bidirectional_doserates=bidirectional_doserates,
    )

    input_scale_mode = (input_scale_mode or 'none').lower()
    global_scale = None
    if input_scale_mode in ('global', 'global_scale'):
        if global_scale_value is not None:
            global_scale = float(global_scale_value)
        else:
            finite_noise = train_generator.noise_images[
                np.isfinite(train_generator.noise_images)]
            if finite_noise.size == 0:
                raise ValueError("Cannot compute global_scale from training noisy images: no finite pixels")
            global_scale = float(np.mean(finite_noise))
        if not np.isfinite(global_scale) or global_scale <= 0.0:
            raise ValueError(f"global_scale must be a positive finite number, current value is {global_scale}")

        train_generator.set_global_scale(global_scale)
        scale_file = os.path.join(save_dir, 'global_scale.txt')
        with open(scale_file, 'w') as f:
            f.write(f"{global_scale:.12g}\n")
            f.write("mode=global\n")
            f.write("source=train_noisy_mean\n" if global_scale_value is None
                    else "source=user\n")
        print(f"\nGlobal-scale normalization enabled:")
        print(f"  scale = {global_scale:.8g}")
        print(f"  scale file: {scale_file}")
    elif input_scale_mode in ('none', 'off', 'false'):
        print("\nGlobal-scale normalization disabled; the model will train on raw intensities.")
    else:
        raise ValueError(
            f"Unknown input_scale_mode={input_scale_mode}; options: global / none")
 
    val_generator = dg.DataGenerator_N2N_Patch(
        base_paths=val_data,
        doserates=doserates,
        rates=rates,
        data_type='val',
        batch_size=val_batch_size or min(batch_size, 8),
        # use_normalization=True,
        use_normalization='global' if global_scale is not None else None,
        global_scale=global_scale,
        max_samples=max_val_samples,
        load_clean=True,
        patch_size=None,
    )
 
    # ---- Ensure full validation-set coverage ----
    # 1. Round steps up so every validation image is evaluated
    val_num = val_generator.num_samples
    val_bs = val_generator.batch_size
    val_steps_fixed = max((val_num + val_bs - 1) // val_bs, 1)
    val_generator.steps_per_epoch = val_steps_fixed
 
    # 2. Disable shuffle so each evaluation uses the same order and subset
    val_generator.on_epoch_end = lambda: None
 
    print(f"\nValidation-set configuration (fixed across stages):")
    print(f"  validation image count: {val_num}")
    print(f"  Batch size:  {val_bs}")
    print(f"  evaluation steps:    {val_steps_fixed} (rounded up to cover all images)")
    print(f"  Shuffle:     disabled")
 
    # ---- build model ----
    first_stage_bypass = not stages[0].get('use_sideband', True)
    base_model = model_config.build_model(
        input_shape=(None, None, 1),
        initial_sideband_bypass=first_stage_bypass)
    model = DenoiserTrainingModel(
        inputs=base_model.input,
        outputs=base_model.output,
        name=base_model.name)
 
    json_model_path = os.path.join(save_dir, 'model.json')
 
    logging.basicConfig(
        filename=os.path.join(save_dir, 'training_log.log'),
        filemode='w',
        level=logging.INFO,
        format='%(asctime)s - %(message)s'
    )
 
    # ---- callbacks ----
    psnr_ssim_cb = PSNR_SSIM_Callback(
        val_generator,
        steps=val_steps_fixed,        
        log_file=os.path.join(save_dir, 'log_PSNR_SSIM.csv'),
        epoch_offset=0,
        visualization_dir=os.path.join(save_dir, 'validation_visualizations'),
        visualization_interval=visualization_interval,
        prior_visualization_dir=os.path.join(save_dir, 'prior_visualizations'),
        sideband_params=model_config.sideband_params(),
        train_data_generator=train_generator,
        train_visualization_dir=os.path.join(save_dir, 'train_visualizations'),
        summary_log_file=os.path.join(save_dir, 'log_train_val_metrics.csv'),
        train_intensity_log_file=os.path.join(save_dir, 'train_intensity_stats.csv'),
        test_intensity_log_file=os.path.join(save_dir, 'test_intensity_stats.csv'),
        train_metric_samples=train_metric_samples,
        train_metric_batch_size=train_metric_batch_size,
        early_stop_start_epoch=early_stop_start_epoch,
        early_stop_patience=early_stop_patience,
        psnr_min_delta=psnr_min_delta,
        ssim_min_delta=ssim_min_delta,
    )
 
    loss_plot_cb = LossPlotCallback(
        loss_fn=combined_loss,
        save_dir=save_dir,
        epoch_offset=0,
    )
 
    csv_logger_cb = GlobalCSVLogger(
        filepath=os.path.join(save_dir, 'log_loss.csv'),
        epoch_offset=0,
    )

    best_ckpt = ModelCheckpoint(
        os.path.join(save_dir, 'best_model.keras'),
        monitor='denoised_PSNR',
        mode='max',
        save_best_only=True,
        verbose=1,
    )
 
    save_cb = SaveEveryEpoch(save_dir=save_dir, save_every=save_every)
 
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=stages[0]['lr'],
        clipnorm=1.0,
    )
    model.compile(
        optimizer=optimizer,
        loss=combined_loss,
        metrics=['mae', mse],
        jit_compile=False,
    )
 
    # ---- cosine-decay callback ----
    cosine_cb = StageCosineDecayCallback()
 
    # training loop:
    total_epochs_done = 0
    full_history = []
 
    for stage_idx, stage_cfg in enumerate(stages):
        patch_size = stage_cfg.get('patch_size', None)
        stage_bs = stage_cfg.get('batch_size', batch_size)
        stage_ep = stage_cfg.get('epochs', epochs)
        stage_lr = stage_cfg.get('lr', lr)
        use_sideband = stage_cfg.get('use_sideband', True)
        patches_per_img = stage_cfg.get('patches_per_image', 1)
        stage_num = stage_idx + 1
 
        # ---- loss-mode configuration ----
        loss_mode = stage_cfg.get('loss_mode', 'l1l2')
        switch_at_epoch = stage_cfg.get('switch_at_epoch', None)  # local epoch for switching
        poisson_transition = stage_cfg.get('poisson_transition', 0)

        keep_l1 = stage_cfg.get('keep_l1', loss_config.keep_l1)
        keep_l2 = stage_cfg.get('keep_l2', loss_config.keep_l2)
        stage_l1_weight = stage_cfg.get('l1_weight', loss_config.l1_weight)
        stage_l2_weight = stage_cfg.get('l2_weight', loss_config.l2_weight)
 
        print(f"\n{'=' * 70}")
        print(f"  Stage {stage_num}/{len(stages)}")
        print(f"   Patch:       {patch_size if patch_size else 'full image'}")
        print(f"   Batch:       {stage_bs}")
        print(f"   Epochs:      {stage_ep} (global {total_epochs_done + 1}~{total_epochs_done + stage_ep})")
        print(f"   LR:          {stage_lr}")
        print(f"   Sideband:    {'enabled' if use_sideband else 'disabled'}")
        print(f"   Patches/img: {patches_per_img}")
        print(f"   loss mode:    {loss_mode}")
        print(f"   initial weights:    L1={stage_l1_weight}, L2={stage_l2_weight}, SSIM={loss_config.ssim_weight}")
        if loss_mode == 'poisson' and switch_at_epoch is not None:
            print(f"   switch timing:    local epoch {switch_at_epoch} starts")
            if poisson_transition > 0:
                print(f"   gradual transition:    {poisson_transition} epochs")
        print(f"{'=' * 70}")
 
        # ---- switch loss mode ----
        if loss_mode == 'poisson':
            if switch_at_epoch is not None:
              
                combined_loss.switch_to_l1l2(
                    l1_weight=stage_l1_weight,
                    l2_weight=stage_l2_weight)
            elif poisson_transition > 0:
                # gradual transition from the start of the stage
                combined_loss.switch_to_l1l2(
                    l1_weight=stage_l1_weight,
                    l2_weight=stage_l2_weight)
            else:
                # use Poisson directly from the start of the stage
                combined_loss.switch_to_poisson(
                    poisson_weight=1.0,
                    keep_l1=keep_l1,
                    keep_l2=keep_l2,
                )
        elif loss_mode == 'l1l2':
            combined_loss.switch_to_l1l2(
                l1_weight=stage_l1_weight,
                l2_weight=stage_l2_weight)
        elif loss_mode == 'normalized':
            
            combined_loss.apply_config_weights(
                loss_mode_label='normalized',
                l1=stage_l1_weight,
                l2=stage_l2_weight)
        else:
            raise ValueError(
                f"Unknown loss_mode={loss_mode}; options: l1l2 / poisson / normalized")
 
        # ---- toggle sideband switch ----
        set_sideband_bypass(model, bypass=not use_sideband)
 
        train_generator.update_params(
            patch_size=patch_size,
            batch_size=stage_bs,
            patches_per_image=patches_per_img,
        )

 

        combined_loss.step_counter.assign(0)
        combined_loss.is_first_epoch.assign(True)
        combined_loss.initialized.assign(False)
        for k in combined_loss._loss_keys:
            combined_loss.epoch_loss_sum[k].assign(0.0)
        combined_loss.epoch_batch_count.assign(0)
 
        # ---- update callbacks (validation-related steps stay fixed)----
        psnr_ssim_cb.reset_for_new_stage(total_epochs_done, stage_num)
        psnr_ssim_cb.steps = val_steps_fixed 
        loss_plot_cb.reset_for_new_stage(total_epochs_done, stage_num)
        csv_logger_cb.reset_for_new_stage(total_epochs_done, stage_num)
 
        # ---- cosine decay ----
        total_steps = stage_ep * train_generator.steps_per_epoch
        cosine_cb.reset(init_lr=stage_lr, total_steps=total_steps)
        optimizer.learning_rate.assign(stage_lr)
 
        logging_cb = LoggingCallback(loss_fn=combined_loss)
 
        # ---- build callback list ----
        callbacks = [
            cosine_cb,
            csv_logger_cb,
            psnr_ssim_cb,
            best_ckpt,
            logging_cb,        
            loss_plot_cb,
            save_cb,
        ]

        switch_cb = loss_config.build_switch_callback(
            loss_fn=combined_loss,
            switch_at_epoch=switch_at_epoch,
            poisson_transition=poisson_transition,
            keep_l1=keep_l1,
            keep_l2=keep_l2,
            epoch_offset=total_epochs_done,
        )
        if isinstance(switch_cb, LS.AdaptivePoissonSwitchCallback):
            callbacks.append(switch_cb)
            print(f"   Poisson switch:  adaptive (patience={loss_config.switch_patience}, "
                  f"min_epoch={loss_config.switch_min_epoch}, "
                  f"latest fallback switch_at_epoch={switch_at_epoch}), "
                  f"transition {poisson_transition} epoch")
        elif switch_cb is not None:
            callbacks.insert(1, switch_cb)
            print(f"   Poisson switch:  fixed epoch={switch_at_epoch}, transition {poisson_transition} epoch")
 
        history = model.fit(
            train_generator,
            steps_per_epoch=train_generator.steps_per_epoch,
            epochs=stage_ep,
            verbose=1,
            validation_data=val_generator,
            callbacks=callbacks,
        )
 
        stage_dir = os.path.join(save_dir, f'stage_{stage_num}')
        os.makedirs(stage_dir, exist_ok=True)
        model.save(os.path.join(stage_dir, 'final_model.keras'))
        model.save_weights(os.path.join(stage_dir, 'model.weights.h5'))
 
        full_history.append(history.history)
        total_epochs_done += stage_ep
        print(f"\n Stage {stage_num} complete, accumulated {total_epochs_done} epochs")
 
    # ---- final save ----
    model.save_weights(os.path.join(save_dir, 'model.weights.h5'))
    model.save(os.path.join(save_dir, 'final_model.keras'))
    with open(json_model_path, 'w') as f:
        f.write(model.to_json())
 
    print(f"\n Training complete: {len(stages)} Stage, {total_epochs_done} epochs")
    return model, full_history



# command-line entry point


def parse_kv_pairs(items):
    import ast
    out = {}
    for item in items or []:
        if '=' not in item:
            raise ValueError(f"argument format must be KEY=VALUE, got: {item}")
        k, v = item.split('=', 1)
        try:
            out[k.strip()] = ast.literal_eval(v.strip())
        except (ValueError, SyntaxError):
            out[k.strip()] = v.strip()
    return out


def build_parser():
    parser = argparse.ArgumentParser(
        description='Hologram denoising training (Noise2Noise self-supervised)')

    # ---- data ----

    data_roots = ['....Data/Vacuum{}_dr{}/{}']
    parser.add_argument('--train_data_multi', nargs='+', default=data_roots,
                        type=str, help='training data path; multiple angles/data roots may be provided')
    parser.add_argument('--val_data_multi', nargs='+', default=data_roots,
                        type=str, help='validation data path; multiple angles/data roots may be provided')
    parser.add_argument('--doserates', nargs='+', default=['10', '20', '30'], type=str,
                        help='dose-rate list; must be strings because they are embedded in directory name Vacuum{rate}_dr{doserate}')

    parser.add_argument('--rates', nargs='+', default=['0.2'], type=str,
                        help='fringe-spacing list; 0.2-0.8 according to the configured fringe spacing. Must also be strings.')
    parser.add_argument('--max_train_samples', default=None, type=int,
                        help='limit the number of loaded training images; set small for quick tests')
    parser.add_argument('--max_val_samples', default=None, type=int,
                        help='limit the number of loaded validation images; set small for quick tests')

    parser.add_argument('--bidirectional_low_dose', default=False,
                        action=argparse.BooleanOptionalAction,
                        help='use bidirectional N2N inputs for low-dose training samples (A->B and B->A)')
    parser.add_argument('--bidirectional_doserates', nargs='+',
                        default=['10', '20'], type=str,
                        help='low-dose doserate list that enables bidirectional N2N')
    # ---- normalization ----
    parser.add_argument('--input_scale_mode', default='none',
                        choices=['global', 'none'],
                        help='input-intensity normalization mode at the data-generator level: none=no normalization,'
                             'global=normalize by a global scale (mean noisy-pixel value from the training set).'
                             'validation uses the same scalar in global mode,'
                             'and predictions are denormalized before metric calculation')
    parser.add_argument('--global_scale_value', default=None, type=float,
                        help='manually specify global_scale in global mode; if omitted, use the mean noisy-image pixel value from the training set')
    parser.add_argument('--use_per_image_scale', default=False,
                        action=argparse.BooleanOptionalAction,
                        help='whether the model internally normalizes each input image by its own mean and rescales the output to the original dose scale')
    parser.add_argument('--per_image_scale_eps', default=1e-6, type=float,
                        help='minimum per-image mean-normalization scale inside the model to avoid division by zero')

    # ---- training ----
    parser.add_argument('--model', default='HoloDenoiser', type=str, help='model name')
    parser.add_argument('--result_root', default='results', type=str,
                        help='output root; final files are saved to <result_root>/<model>')
    parser.add_argument('--save_dir', default=None, type=str,
                        help='directly specify output directory; overrides joining --result_root/--model')
    parser.add_argument('--batch_size', default=30, type=int, help='training batch size')
    parser.add_argument('--val_batch_size', default=None, type=int,
                        help='validation batch size; defaults to min(batch_size, 8)')
    parser.add_argument('--epoch', default=120, type=int, help='total number of training epochs')
    parser.add_argument('--lr', default=1e-3, type=float, help='initial Adam learning rate')
    parser.add_argument('--save_every', default=1, type=int,
                        help='save the model every N epochs; <=0 disables epoch-based saving')
    parser.add_argument('--patch_size', default=None, type=int,
                        help='training patch size; default None uses full images.')
    parser.add_argument('--patches_per_image', default=1, type=int,
                        help='when patch training is enabled, number of random patches sampled per image per epoch')

    # ---- model architecture ----
    parser.add_argument('--embed_dims', nargs='+', default=[32, 64, 96, 128, 256], type=int,
                        help='channel counts for encoder stages; use 8,16,32,64,218 when GPU memory is limited')
    parser.add_argument('--num_heads', nargs='+', default=[2, 2, 2, 4, 4], type=int,
                        help='number of attention heads per stage')
    parser.add_argument('--window_sizes', nargs='+', default=[4, 4, 4, 4, 4], type=int,
                        help='window size for window attention in each stage')
    parser.add_argument('--mlp_ratio', default=2.0, type=float,
                        help='channel expansion ratio for MLP blocks')
    parser.add_argument('--num_bottleneck_blocks', default=4, type=int,
                        help='number of Transformer blocks in the bottleneck; use 2 when GPU memory is limited')
    parser.add_argument('--ratio_global', default=0.5, type=float,
                        help='channel ratio for the global (frequency-domain) branch in FFC')
    parser.add_argument('--ffc_start_stage', default=2, type=int,
                        help='encoder/decoder stage index from which FFC is enabled; earlier stages use spatial residual blocks,'
                             'avoiding expensive FFTs at high resolution')
    parser.add_argument('--bottleneck_channels', default=None, type=int,
                        help='bottleneck channel count; None = use embed_dims[-1]')
    parser.add_argument('--bottleneck_mlp_ratio', default=None, type=float,
                        help='MLP expansion ratio in the bottleneck; None = reuse --mlp_ratio')
    parser.add_argument('--bottleneck_num_heads', default=None, type=int,
                        help='number of bottleneck attention heads; None = use num_heads[-1]')

    # ---- Transformer / attention ----
    parser.add_argument('--attn_dropout', default=0.1, type=float,
                        help='dropout ratio for window attention and GDFN feed-forward layers')
    parser.add_argument('--use_cross_attention', default=True, action=argparse.BooleanOptionalAction,
                        help='whether to enable cross-attention fusion for decoder skip connections')
    parser.add_argument('--cross_attn_num_heads', default=4, type=int,
                        help='number of attention heads in the cross-attention fusion module')
    parser.add_argument('--cross_attn_q_downsample', default=2, type=int,
                        help='average-pooling downsample ratio for queries in cross-attention to reduce memory use')
    parser.add_argument('--cross_attn_kv_downsample', default=4, type=int,
                        help='average-pooling downsample ratio in cross-attention')

    # ---- automatic sideband-detection module ----
    # corresponds to Model.py detect_sideband_fn / AutoSidebandDetector
    # tune this module for the corresponding hologram dataset
    parser.add_argument('--use_sideband', default=True, action=argparse.BooleanOptionalAction,
                        help='whether to enable the sideband prior (detection + masking + frequency-domain processing);'
                             'when disabled, BypassGate bypasses the whole prior branch')
    parser.add_argument('--sb_min_radius_ratio', default=0.05, type=float,
                        help='inner radius of the frequency-domain peak-search annulus, relative to min(H,W), excluding the DC neighborhood')
    parser.add_argument('--sb_max_radius_ratio', default=0.45, type=float,
                        help='outer-radius ratio of the frequency-domain peak-search annulus; near 0.5 is close to Nyquist')
    parser.add_argument('--sb_fixed_radius_ratio', default=0.10, type=float,
                        help='upper-limit ratio for sideband radius estimation to avoid including nearby structures')
    parser.add_argument('--sb_max_radius_to_distance_ratio', default=0.30, type=float,
                        help='upper limit of sideband radius relative to sideband-to-center distance, preventing overlap with the conjugate sideband')
    parser.add_argument('--sb_search_region_ratio', default=0.12, type=float,
                        help='neighborhood-radius ratio for estimating FWHM around the peak')

    # ---- sideband mask generation ----
    # corresponds to generate_sideband_mask_fn / SidebandMaskGenerator
    # tune this module for the corresponding hologram dataset
    parser.add_argument('--sb_fallback_radius_ratio', default=0.12, type=float,
                        help='fixed mask-radius ratio used as fallback when detection confidence is low')
    parser.add_argument('--sb_dc_radius_ratio', default=0.06, type=float,
                        help='Gaussian radius ratio for the DC region merged into the FFC mask')

    # ---- frequency-domain prior ----
    parser.add_argument('--use_frequency_filter', default=True, action=argparse.BooleanOptionalAction,
                        help='whether to enable the channel/spatial-attention prior in SidebandAwareFrequencyProcessor')
    parser.add_argument('--ffc_spectral_mode', default='residual',
                        choices=['residual', 'full'],
                        help='spectral transform mode for FourierUnit:'
                             'residual=predict only a linear residual F_out = F_in + gamma*delta_F(default),'
                             'use the original carrier/sideband spectrum as an anchor to suppress harmonics and intermodulation;'
                             'full 1x1Conv-LN-ReLU directly reconstruct the full spectrum,'
                             'more expressive but more likely to create harmonics under strong fringes')
    parser.add_argument('--fu_gamma_init', default=0.05, type=float,
                        help='initial gamma scaling for the FourierUnit frequency-domain residual; active only in residual mode.'
                             'smaller values stay closer to the identity mapping and suppress harmonics caused by frequency-domain nonlinearities under strong fringes')
    parser.add_argument('--ffc_use_mask_channel', default=True,
                        action=argparse.BooleanOptionalAction,
                        help='whether to concatenate the sideband mask as an extra channel into FourierUnit spectral features;'
                             'when disabled, the frequency transform is independent of the sideband prior, which supports ablation')
    parser.add_argument('--freq_processor_reduction_ratio', default=4, type=int,
                        help='channel compression ratio in the frequency-prior processor MLP')

    # ---- frequency-domain output fusion ----
    parser.add_argument('--use_freq_output_fusion', default=True, action=argparse.BooleanOptionalAction,
                        help='whether to enable the final frequency-aware output-fusion layer')
    parser.add_argument('--freq_output_phase_protection', default=0.4, type=float,
                        help='phase-protection strength in frequency-domain output fusion')
    parser.add_argument('--freq_output_sideband_trust', default=0.2, type=float,
                        help='weight for trusting the denoised result in sideband regions during frequency-domain output fusion')
    parser.add_argument('--freq_output_amp_preservation', default=0.1, type=float,
                        help='amplitude-preservation weight in frequency-domain output fusion')

    # ---- down/up-sampling strategy ----
    parser.add_argument('--antialias_blur_size', default=5, type=int,
                        help='anti-aliasing blur-kernel size for downsampling; ignored by strategies with built-in kernel sizes'
                             '(strict_lowpass uses fixed 7, overrideable with --downsample_kwargs)')
    parser.add_argument('--downsample_type', default='learnable_blur',
                        choices=list(DOWNSAMPLE_REGISTRY.keys()),
                        help='downsampling strategy: learnable_blur=learnable softmax Gaussian kernel + stride-2 convolution'
                             'learnable_double_blur=adds a parallel frequency-domain radial low-pass branch, then fuses the two branches with learnable weights'
                             'fixed_blur=frozen Gaussian prefilter; no_preblur=no prefilter (negative control);'
                             'strict_lowpass=full-resolution projection -> fixed binomial low-pass -> explicit subsampling')
    parser.add_argument('--downsample_kwargs', nargs='*', default=[], type=str, metavar='KEY=VALUE',
                        help='extra parameters for the downsampling strategy, e.g. padding_mode=REFLECT blur_kernel_size=7;'
                             'REFLECT requires each feature map entering downsampling to be >= kernel//2+1 pixels')
    
    parser.add_argument('--upsample_type', default='bilinear_blur',
                        choices=list(UPSAMPLE_REGISTRY.keys()),
                        help='upsampling strategy: bilinear_blur=bilinear + SAME binomial 3x3 smoothing (default);'
                             'bilinear_reflect=bilinear + REFLECT binomial smoothing;'
                             'bilinear_only=bilinear only, no post-smoothing (negative control)')
    parser.add_argument('--upsample_blur_size', default=3, type=int,
                        help='binomial kernel size for post-upsampling smoothing; active only for bilinear_reflect'
                             '(bilinear_blur uses fixed 3x3; bilinear_only does no smoothing)')
    parser.add_argument('--upsample_kwargs', nargs='*', default=[], type=str, metavar='KEY=VALUE',
                        help='extra parameters for the upsampling strategy, e.g. blur_kernel_size=5; supported only by bilinear_reflect')
    # The following four options are used only by the frequency branch of learnable_double_blur; other strategies silently ignore them
    parser.add_argument('--freq_cutoff_ratio', default=0.5, type=float,
                        help='normalized cutoff frequency for frequency-domain radial low-pass (1.0=Nyquist);'
                             'active only with --downsample_type learnable_double_blur')
    parser.add_argument('--freq_transition_ratio', default=0.1, type=float,
                        help='low-pass transition width; uses a sigmoid-smoothed transition instead of an ideal rectangular window to suppress ringing')
    parser.add_argument('--learnable_fusion', default=True,
                        action=argparse.BooleanOptionalAction,
                        help='whether fusion weights for the spatial/frequency branches are learnable;'
                             'disabled means each is fixed at 0.5')
    parser.add_argument('--carrier_freq_ratio', default=None, type=float,
                        help='carrier-frequency to Nyquist ratio. If provided, the frequency-domain low-pass cutoff is chosen automatically ')
    
    # ---- losses (defined in losses.py)----
    add_loss_arguments(parser)

    # ---- monitoring and visualization ----
    parser.add_argument('--visualization_interval', default=3, type=int,
                        help='save one 4x2 validation visualization every N epochs; <=0 disables this')
    parser.add_argument('--train_metric_samples', default=200, type=int,
                        help='number of fixed training images used per epoch for train PSNR/SSIM; -1 means all training images, 0 disables this')
    parser.add_argument('--train_metric_batch_size', default=20, type=int,
                        help='inference batch size for train PSNR/SSIM calculation')
    parser.add_argument('--early_stop_start_epoch', default=70, type=int,
                        help='enable PSNR/SSIM early stopping after this global epoch')
    parser.add_argument('--early_stop_patience', default=5, type=int,
                        help='stop training after this many consecutive epochs without PSNR and SSIM improvement')
    parser.add_argument('--psnr_min_delta', default=1e-4, type=float,
                        help='minimum PSNR increase counted as improvement for early stopping')
    parser.add_argument('--ssim_min_delta', default=1e-5, type=float,
                        help='minimum SSIM increase counted as improvement for early stopping')
    return parser


def build_stages(args):
    """Currently only one stage is used; keep the list structure for future multi-stage curriculum training."""
    return [
        {'patch_size': args.patch_size, 'batch_size': args.batch_size,
         'epochs': args.epoch, 'lr': args.lr,
         'use_sideband': args.use_sideband,
         'patches_per_image': args.patches_per_image,
         'loss_mode': args.loss_mode,
         'switch_at_epoch': args.switch_at_epoch if args.switch_at_epoch > 0 else None,
         'poisson_transition': args.poisson_transition,
         'keep_l1': args.keep_l1,
         'keep_l2': args.keep_l2,
         'l1_weight': args.l1_weight,
         'l2_weight': args.l2_weight},
    ]


def resolve_save_dir(args):
    """--save_dir takes precedence; otherwise build the path from <result_root>/<model>."""
    return args.save_dir or os.path.join(args.result_root, args.model)


def main(argv=None):
    args = build_parser().parse_args(argv)
    save_dir = resolve_save_dir(args)
    os.makedirs(save_dir, exist_ok=True)

    print("Start training model...")
    model, history = train_model(
        train_data=args.train_data_multi,
        val_data=args.val_data_multi,
        doserates=args.doserates,
        rates=args.rates,
        epochs=args.epoch,
        batch_size=args.batch_size,
        lr=args.lr,
        save_dir=save_dir,
        model_config=ModelConfig.from_args(args),
        stages=build_stages(args),
        loss_config=LossConfig.from_args(args),
        val_batch_size=args.val_batch_size,
        visualization_interval=args.visualization_interval,
        train_metric_samples=args.train_metric_samples,
        train_metric_batch_size=args.train_metric_batch_size,
        early_stop_start_epoch=args.early_stop_start_epoch,
        early_stop_patience=args.early_stop_patience,
        psnr_min_delta=args.psnr_min_delta,
        ssim_min_delta=args.ssim_min_delta,
        save_every=args.save_every,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        bidirectional_low_dose=args.bidirectional_low_dose,
        bidirectional_doserates=args.bidirectional_doserates,
        input_scale_mode=args.input_scale_mode,
        global_scale_value=args.global_scale_value,
    )
    print("Model training complete")
    return model, history


if __name__ == "__main__":
    main()

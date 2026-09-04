"""
Training monitoring and logging module

"""

import csv
import re
import logging
import os

import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from keras.callbacks import Callback
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
from PIL import Image

import Model_FFT_8_new_patch as ML
import visualize as VZ


class PSNR_SSIM_Callback(Callback):
 
    def __init__(self, val_data_generator, steps, log_file, epoch_offset=0,
                 visualization_dir=None, visualization_interval=4,
                 prior_visualization_dir=None,
                 sideband_params=None,
                 train_data_generator=None, train_visualization_dir=None,
                 summary_log_file=None,
                 train_intensity_log_file=None,
                 test_intensity_log_file=None,
                 train_metric_samples=64,
                 train_metric_batch_size=8,
                 early_stop_start_epoch=40,
                 early_stop_patience=5,
                 psnr_min_delta=1e-4,
                 ssim_min_delta=1e-5):
        super(PSNR_SSIM_Callback, self).__init__()
        self.val_data_generator = val_data_generator
        self.steps = steps
        self.log_file = log_file
        self.epoch_offset = epoch_offset       # [NEW] Global epoch offset
        self.visualization_dir = visualization_dir
        self.visualization_interval = visualization_interval
        self.prior_visualization_dir = prior_visualization_dir

        self.sideband_params = dict(sideband_params or {})
        self.train_data_generator = train_data_generator
        self.train_visualization_dir = train_visualization_dir
        self.summary_log_file = summary_log_file
        self.train_intensity_log_file = train_intensity_log_file
        self.test_intensity_log_file = test_intensity_log_file
        self.train_metric_samples = train_metric_samples
        self.train_metric_batch_size = max(int(train_metric_batch_size), 1)
        self._train_clean_cache = {}
        self._saved_prior_stages = set()
        self.early_stop_start_epoch = early_stop_start_epoch
        self.early_stop_patience = early_stop_patience
        self.psnr_min_delta = psnr_min_delta
        self.ssim_min_delta = ssim_min_delta
        self.early_stop_wait = 0
        self.best_psnr = -np.inf
        self.best_ssim = -np.inf
 
        if val_data_generator.clean_images is None:
            raise ValueError(
                "PSNR_SSIM_Callback requires val_data_generator.load_clean=True in N2N mode")
 
        metric_columns = [
            'epoch', 'stage', 'val_loss',
            'denoised_PSNR', 'denoised_SSIM',
        ]
        self.df = pd.DataFrame(columns=metric_columns)
        self._write_empty_csv(self.log_file, self.df, 'PSNR/SSIM')

        self.summary_columns = [
            'epoch', 'stage',
            'train_loss',
            'train_mae',
            'train_mse',
            'train_clean_PSNR',
            'train_clean_SSIM',
            'train_metric_samples',
            'learning_rate',
        ]
        self.summary_df = pd.DataFrame(columns=self.summary_columns)
        if self.summary_log_file:
            self._write_empty_csv(self.summary_log_file, self.summary_df, 'training metrics')

        self.intensity_columns = self._build_intensity_columns()
        self.train_intensity_df = pd.DataFrame(columns=self.intensity_columns)
        self.test_intensity_df = pd.DataFrame(columns=self.intensity_columns)
        if self.train_intensity_log_file:
            self._write_empty_csv(self.train_intensity_log_file, self.train_intensity_df, 'train intensity statistics')
        if self.test_intensity_log_file:
            self._write_empty_csv(self.test_intensity_log_file, self.test_intensity_df, 'test intensity statistics')
 
        self.current_stage = 1
        self.visualization_indices = self._select_visualization_indices(self.val_data_generator)
        self.train_visualization_indices = self._select_visualization_indices(
            self.train_data_generator) if self.train_data_generator is not None else []
        self.train_metric_indices = self._select_metric_indices(
            self.train_data_generator, self.train_metric_samples)
        if self.visualization_dir:
            os.makedirs(self.visualization_dir, exist_ok=True)
        if self.prior_visualization_dir:
            os.makedirs(self.prior_visualization_dir, exist_ok=True)
        if self.train_visualization_dir:
            os.makedirs(self.train_visualization_dir, exist_ok=True)
        # self._preload_validation_data()

    def _write_empty_csv(self, path, df, label):
        if not path:
            return
        try:
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            df.to_csv(path, index=False)
            print(f"{label} CSV initialized and old contents overwritten: {path}")
        except Exception as e:
            print(f"Failed to initialize {label} CSV: {e}")

    def _build_intensity_columns(self):
        columns = ['epoch', 'stage', 'dataset', 'num_images', 'pixel_count']
        for prefix in ['noisy', 'target', 'clean', 'pred']:
            columns.extend([
                f'{prefix}_mean',
                f'{prefix}_std',
                f'{prefix}_min',
                f'{prefix}_max',
                f'{prefix}_sum',
            ])
        columns.extend([
            'pred_noisy_mean_ratio',
            'pred_target_mean_ratio',
            'pred_clean_mean_ratio',
            'pred_noisy_sum_ratio',
            'pred_target_sum_ratio',
            'pred_clean_sum_ratio',
        ])
        return columns

    def _new_intensity_accumulator(self):
        return {
            'count': 0,
            'sum': 0.0,
            'sumsq': 0.0,
            'min': np.inf,
            'max': -np.inf,
        }

    def _new_intensity_summary(self):
        return {
            'num_images': 0,
            'pixel_count': 0,
            'noisy': self._new_intensity_accumulator(),
            'target': self._new_intensity_accumulator(),
            'clean': self._new_intensity_accumulator(),
            'pred': self._new_intensity_accumulator(),
        }

    def _as_image_batch(self, array):
        if array is None:
            return None
        array = np.asarray(array, dtype=np.float32)
        if array.ndim == 4 and array.shape[-1] == 1:
            array = array[..., 0]
        elif array.ndim == 2:
            array = array[np.newaxis, ...]
        return array

    def _update_accumulator(self, accumulator, values):
        values = np.asarray(values, dtype=np.float64)
        values = values[np.isfinite(values)]
        if values.size == 0:
            return
        accumulator['count'] += int(values.size)
        accumulator['sum'] += float(np.sum(values))
        accumulator['sumsq'] += float(np.sum(values * values))
        accumulator['min'] = min(accumulator['min'], float(np.min(values)))
        accumulator['max'] = max(accumulator['max'], float(np.max(values)))

    def _update_intensity_summary(self, summary, noisy=None, target=None, clean=None, pred=None):
        arrays = {
            'noisy': self._as_image_batch(noisy),
            'target': self._as_image_batch(target),
            'clean': self._as_image_batch(clean),
            'pred': self._as_image_batch(pred),
        }
        for array in arrays.values():
            if array is not None:
                summary['num_images'] += int(array.shape[0])
                summary['pixel_count'] += int(np.prod(array.shape))
                break
        for key, array in arrays.items():
            if array is not None:
                self._update_accumulator(summary[key], array)

    def _finalize_accumulator(self, accumulator):
        count = accumulator['count']
        if count <= 0:
            return {
                'mean': np.nan,
                'std': np.nan,
                'min': np.nan,
                'max': np.nan,
                'sum': np.nan,
            }
        mean = accumulator['sum'] / count
        var = max(accumulator['sumsq'] / count - mean * mean, 0.0)
        return {
            'mean': mean,
            'std': float(np.sqrt(var)),
            'min': accumulator['min'],
            'max': accumulator['max'],
            'sum': accumulator['sum'],
        }

    def _safe_ratio(self, numerator, denominator):
        if not np.isfinite(numerator) or not np.isfinite(denominator) or abs(denominator) < 1e-12:
            return np.nan
        return numerator / denominator

    def _load_clean_for_train_index(self, generator, idx):
        if generator is None:
            return None
        clean_images = getattr(generator, 'clean_images', None)
        if clean_images is not None and idx < len(clean_images):
            return np.asarray(clean_images[idx], dtype=np.float32)

        if idx in self._train_clean_cache:
            return self._train_clean_cache[idx]

        metadata = getattr(generator, 'metadata', None)
        if not metadata or idx >= len(metadata):
            return None
        meta = metadata[idx]
        if not isinstance(meta, dict):
            return None

        noise_file = meta.get('noise_file')
        rate = meta.get('rate')
        doserate = meta.get('doserate')
        if not noise_file or rate is None or doserate is None:
            return None

        try:
            if hasattr(generator, '_get_clean_path'):
                clean_file = generator._get_clean_path(noise_file, rate, doserate)
            else:
                filename = os.path.basename(noise_file)
                grandparent = os.path.dirname(os.path.dirname(os.path.dirname(noise_file)))
                clean_dir = os.path.join(grandparent, f"None{rate}_dr{doserate}_clean")
                parts = filename.replace('.tif', '').split('_')
                if parts and (
                    parts[-1].isdigit()
                    or parts[-1].startswith('val')
                    or parts[-1].startswith('test')
                ):
                    parts = parts[:-1]
                clean_file = os.path.join(clean_dir, '_'.join(parts) + '_clean.tif')
            if not os.path.exists(clean_file):
                return None
            clean = np.array(Image.open(clean_file)).astype(np.float32)
            self._train_clean_cache[idx] = clean
            return clean
        except Exception:
            return None

    def _psnr_ssim_to_clean(self, clean, pred):
        lo = float(np.min(clean))
        hi = float(np.max(clean))
        dr = max(hi - lo, 1e-12)
        clean_n = (clean - lo) / dr
        pred_n = (pred - lo) / dr
        return (
            psnr(clean_n, pred_n, data_range=1.0),
            ssim(clean_n, pred_n, data_range=1.0),
        )

    def _finalize_intensity_summary(self, global_epoch, dataset, summary):
        stats = {
            key: self._finalize_accumulator(summary[key])
            for key in ['noisy', 'target', 'clean', 'pred']
        }
        row = {
            'epoch': global_epoch,
            'stage': self.current_stage,
            'dataset': dataset,
            'num_images': summary['num_images'],
            'pixel_count': summary['pixel_count'],
        }
        for prefix in ['noisy', 'target', 'clean', 'pred']:
            for stat_name in ['mean', 'std', 'min', 'max', 'sum']:
                row[f'{prefix}_{stat_name}'] = stats[prefix][stat_name]
        row['pred_noisy_mean_ratio'] = self._safe_ratio(stats['pred']['mean'], stats['noisy']['mean'])
        row['pred_target_mean_ratio'] = self._safe_ratio(stats['pred']['mean'], stats['target']['mean'])
        row['pred_clean_mean_ratio'] = self._safe_ratio(stats['pred']['mean'], stats['clean']['mean'])
        row['pred_noisy_sum_ratio'] = self._safe_ratio(stats['pred']['sum'], stats['noisy']['sum'])
        row['pred_target_sum_ratio'] = self._safe_ratio(stats['pred']['sum'], stats['target']['sum'])
        row['pred_clean_sum_ratio'] = self._safe_ratio(stats['pred']['sum'], stats['clean']['sum'])
        return row

    def _append_intensity_stats(self, row, log_file, df_attr, label):
        if not log_file:
            return
        row_df = pd.DataFrame([row], columns=self.intensity_columns)
        current_df = getattr(self, df_attr)
        current_df = row_df.copy() if current_df.empty else pd.concat(
            [current_df, row_df], ignore_index=True)
        setattr(self, df_attr, current_df)
        try:
            current_df.to_csv(log_file, index=False)
        except Exception as e:
            print(f"Failed to save {label} intensity statistics CSV: {e}")

    def _load_summary_history(self):
        if not self.summary_log_file or not os.path.exists(self.summary_log_file):
            return pd.DataFrame(columns=self.summary_columns)
        try:
            df = pd.read_csv(self.summary_log_file)
            df = df[[c for c in self.summary_columns if c in df.columns]]
            for c in self.summary_columns:
                if c not in df.columns:
                    df[c] = np.nan
            return df[self.summary_columns]
        except Exception:
            return pd.DataFrame(columns=self.summary_columns)

    def _metadata_value(self, metadata, key):
        try:
            return float(metadata.get(key))
        except Exception:
            return None

    def _metadata_exposure_time(self, metadata):
        if not isinstance(metadata, dict):
            return None
        for key in ('exposure_time', 'et'):
            value = self._metadata_value(metadata, key)
            if value is not None:
                return value
        noise_file = metadata.get('noise_file')
        if not noise_file:
            return None
        match = re.search(r'_et([0-9]+(?:\.[0-9]+)?)', os.path.basename(noise_file))
        if not match:
            return None
        try:
            return float(match.group(1))
        except Exception:
            return None

    def _select_visualization_indices(self, generator=None, n_cols=4):
        if generator is None:
            return []
        metadata = getattr(generator, 'metadata', None)
        num_images = getattr(generator, 'num_images', None)
        if num_images is None:
            num_images = len(getattr(generator, 'noise_images', []))
        if not num_images:
            return []

        def append_unique(indices, idx):
            if idx is None or idx in indices:
                return
            if 0 <= idx < num_images:
                indices.append(idx)

        def select_by_key(key):
            if not metadata:
                return None
            value_to_idx = {}
            for idx, item in enumerate(metadata[:num_images]):
                value = self._metadata_value(item, key)
                if value is None:
                    continue
                if value not in value_to_idx:
                    value_to_idx[value] = idx
            values = sorted(value_to_idx)
            if len(values) < n_cols:
                return None
            positions = np.linspace(0, len(values) - 1, n_cols)
            selected_values = [values[int(round(p))] for p in positions]
            return [value_to_idx[v] for v in selected_values]

        selected = select_by_key('doserate') or select_by_key('rate')
        if selected is None:
            positions = np.linspace(0, num_images - 1, n_cols)
            selected = [int(round(p)) for p in positions]

        if metadata:
            high_dose_candidates = []
            for idx, item in enumerate(metadata[:num_images]):
                doserate = self._metadata_value(item, 'doserate')
                exposure = self._metadata_exposure_time(item)
                if doserate is None:
                    continue
                exposure_for_score = exposure if exposure is not None else 1.0
                dose_score = doserate * exposure_for_score
                high_dose_candidates.append((
                    dose_score,
                    doserate,
                    exposure if exposure is not None else -np.inf,
                    idx))

            preferred = [
                idx for dose_score, doserate, exposure, idx in high_dose_candidates
                if np.isclose(exposure, 0.5) or np.isclose(exposure, 5.0)
            ]
            if len(preferred) < 2:
                preferred = [
                    idx for dose_score, doserate, exposure, idx in sorted(
                        high_dose_candidates,
                        key=lambda item: (item[0], item[1], item[2]),
                        reverse=True)
                ]
            added_high_dose = 0
            for idx in preferred:
                before = len(selected)
                append_unique(selected, idx)
                if len(selected) > before:
                    added_high_dose += 1
                if added_high_dose >= 2:
                    break

        return selected

    def _select_metric_indices(self, generator=None, max_samples=64):
        if generator is None:
            return []
        num_images = getattr(generator, 'num_images', None)
        if num_images is None:
            num_images = len(getattr(generator, 'noise_images', []))
        if not num_images:
            return []

        if max_samples is None:
            max_samples = 64
        max_samples = int(max_samples)
        if max_samples == 0:
            return []
        if max_samples < 0 or max_samples >= num_images:
            return list(range(num_images))

        positions = np.linspace(0, num_images - 1, max_samples)
        return sorted(set(int(round(p)) for p in positions))

    # Display helpers delegate plotting to pure functions in visualize.py.
    def _normalize_for_display(self, image):
        return VZ.normalize_for_display(image)

    def _display_limits(self, image):
        return VZ.display_limits(image)

    def _imshow_with_colorbar(self, fig, ax, image, cmap='gray'):
        return VZ.imshow_with_colorbar(fig, ax, image, cmap=cmap)

    # Normalize/denormalize scale conversion stays in the callback; plotting does not.
    def _uses_global_scale(self, generator=None):
        generator = generator or self.val_data_generator
        mode = getattr(generator, 'use_normalization', None)
        return isinstance(mode, str) and mode.lower() in ('global', 'global_scale')

    def _global_scale(self, generator=None):
        generator = generator or self.val_data_generator
        scale = getattr(generator, 'global_scale', None)
        if scale is None:
            return None
        return float(scale)

    def _to_raw_scale(self, image, generator=None):
        if self._uses_global_scale(generator):
            scale = self._global_scale(generator)
            if scale is not None:
                return np.asarray(image, dtype=np.float32) * scale
        return np.asarray(image, dtype=np.float32)

    def _model_input_from_raw(self, noisy, generator):
        noisy = noisy.astype(np.float32)
        if self._uses_global_scale(generator):
            scale = self._global_scale(generator)
            if scale is None:
                raise RuntimeError("global-scale mode requires data_generator.global_scale")
            noisy = noisy / scale
        elif getattr(generator, 'use_normalization', None):
            lo = np.min(noisy)
            hi = np.max(noisy)
            dr = max(hi - lo, 1.0)
            noisy = (noisy - lo) / dr
        return noisy[np.newaxis, ..., np.newaxis]

    def _model_input_for_prior(self, noisy):
        return self._model_input_from_raw(noisy, self.val_data_generator)
    def _log_fft_magnitude(self, image_2d):
        return VZ.log_fft_magnitude(image_2d)


    def _save_prior_visualization(self, stage_num):
        if not self.prior_visualization_dir or not self.visualization_indices:
            return
        if stage_num in self._saved_prior_stages:
            return

        rows = []
        for idx in self.visualization_indices:
            noisy_raw = self.val_data_generator.noise_images[idx].astype(np.float32)
            model_input = self._model_input_for_prior(noisy_raw)
            sp = self.sideband_params
            peak_position, confidence, estimated_radius = ML.detect_sideband_fn(
                model_input,
                min_radius_ratio=sp['min_radius_ratio'],
                max_radius_ratio=sp['max_radius_ratio'],
                fixed_radius_ratio=sp['fixed_radius_ratio'],
                max_radius_to_distance_ratio=sp['max_radius_to_distance_ratio'],
                search_region_ratio=sp['search_region_ratio'])
            sideband_mask, conjugate_mask, combined_mask = ML.generate_sideband_mask_fn(
                model_input, peak_position, confidence, estimated_radius,
                fallback_radius_ratio=sp['fallback_radius_ratio'],
                dc_radius_ratio=sp['dc_radius_ratio'])

            model_img = model_input[0, ..., 0]
            rows.append({
                'idx': idx,
                'metadata': self.val_data_generator.metadata[idx],
                'noisy': noisy_raw,
                'fft_log': self._log_fft_magnitude(model_img),
                'sideband_mask': sideband_mask.numpy()[0],
                'conjugate_mask': conjugate_mask.numpy()[0],
                'combined_mask': combined_mask.numpy()[0],
                'peak_position': peak_position.numpy()[0],
                'confidence': float(confidence.numpy()[0]),
                'radius': float(estimated_radius.numpy()[0]),
            })

        save_path = os.path.join(
            self.prior_visualization_dir,
            f'stage_{stage_num}_prior_components.png')
        VZ.plot_prior_components(rows, stage_num, save_path)
        self._saved_prior_stages.add(stage_num)
        print(f"Prior component visualization saved: {save_path}")


    def _save_sample_visualization(self, global_epoch, generator, indices, save_dir, title_prefix):
        if not save_dir or not indices or generator is None:
            return
        if self.visualization_interval <= 0 or global_epoch % self.visualization_interval != 0:
            return

        noisy_images = []
        denoised_images = []
        titles = []
        for idx in indices:
            noisy = generator.noise_images[idx].astype(np.float32)
            model_input = self._model_input_from_raw(noisy, generator)
            pred = self.model.predict(model_input, batch_size=1, verbose=0)[0, ..., 0]
            pred = self._to_raw_scale(pred, generator)

            noisy_images.append(noisy)
            denoised_images.append(pred)
            meta = generator.metadata[idx] if hasattr(generator, 'metadata') else {}
            dose = meta.get('doserate', 'NA') if isinstance(meta, dict) else 'NA'
            rate = meta.get('rate', 'NA') if isinstance(meta, dict) else 'NA'
            titles.append(f"dr={dose}, r={rate}")

        save_path = os.path.join(save_dir, f'epoch_{global_epoch:04d}.png')
        VZ.plot_sample_grid(noisy_images, denoised_images, titles,
                            f'{title_prefix} Samples - Epoch {global_epoch}', save_path)
        print(f"{title_prefix} visualization saved: {save_path}")


    def _save_validation_visualization(self, global_epoch):
        self._save_sample_visualization(
            global_epoch,
            self.val_data_generator,
            self.visualization_indices,
            self.visualization_dir,
            'Validation')

    def _save_train_visualization(self, global_epoch):
        self._save_sample_visualization(
            global_epoch,
            self.train_data_generator,
            self.train_visualization_indices,
            self.train_visualization_dir,
            'Train')

    def _preload_validation_data(self):
        """Preload validation data; call again when the training stage changes."""
        print("Preparing validation data for PSNR/SSIM evaluation...")
        self.validation_data = []
        for i in range(min(self.steps, self.val_data_generator.steps_per_epoch)):
            try:
                val_x, val_y = self.val_data_generator[i]
                val_clean = self.val_data_generator.get_clean_batch(i)
                if val_x.shape[0] == self.val_data_generator.batch_size and val_clean is not None:
                    self.validation_data.append((val_x, val_y, val_clean))
                else:
                    print(f"Warning: batch {i} shape mismatch or missing clean data; skipped")
            except Exception as e:
                print(f"Error while reading validation batch {i}: {str(e)}")
        self.steps = len(self.validation_data)
        print(f"Prepared {self.steps} fixed batches for PSNR/SSIM evaluation")
 
    def reset_for_new_stage(self, epoch_offset, stage_num):

        self.epoch_offset = epoch_offset
        self.current_stage = stage_num
        self._preload_validation_data()
        self._save_prior_visualization(stage_num)
        print(f"PSNR/SSIM callback reset: epoch_offset={epoch_offset}, stage={stage_num}")

    def _safe_log_value(self, logs, key):
        if not logs or key not in logs:
            return np.nan
        try:
            return float(logs.get(key))
        except Exception:
            return np.nan

    def _current_learning_rate(self):
        try:
            lr = self.model.optimizer.learning_rate
            if callable(lr):
                lr = lr(self.model.optimizer.iterations)
            if hasattr(lr, 'numpy'):
                return float(lr.numpy())
            return float(tf.keras.backend.get_value(lr))
        except Exception:
            return np.nan

    def _append_summary_log(self, global_epoch, logs,
                            train_psnr=np.nan, train_ssim=np.nan,
                            train_metric_count=0):
        if not self.summary_log_file:
            return

        entry = pd.DataFrame({
            'epoch': [global_epoch],
            'stage': [self.current_stage],
            'train_loss': [self._safe_log_value(logs, 'loss')],
            'train_mae': [self._safe_log_value(logs, 'mae')],
            'train_mse': [self._safe_log_value(logs, 'mse')],
            'train_clean_PSNR': [train_psnr],
            'train_clean_SSIM': [train_ssim],
            'train_metric_samples': [train_metric_count],
            'learning_rate': [self._current_learning_rate()],
        })
        self.summary_df = entry.copy() if self.summary_df.empty else pd.concat(
            [self.summary_df, entry], ignore_index=True)
        try:
            self.summary_df.to_csv(self.summary_log_file, index=False)
        except Exception as e:
            print(f"Failed to save training metrics CSV: {e}")

    def _evaluate_train_clean_metrics(self, global_epoch):
        if self.train_data_generator is None or not self.train_metric_indices:
            return np.nan, np.nan, 0

        generator = self.train_data_generator
        psnr_values = []
        ssim_values = []
        summary = self._new_intensity_summary()

        batch_size = max(self.train_metric_batch_size, 1)
        for start in range(0, len(self.train_metric_indices), batch_size):
            batch_indices = self.train_metric_indices[start:start + batch_size]
            model_inputs = []
            noisy_batch = []
            target_batch = []
            clean_batch = []

            for idx in batch_indices:
                try:
                    clean = self._load_clean_for_train_index(generator, idx)
                    if clean is None:
                        continue
                    noisy = generator.noise_images[idx].astype(np.float32)
                    target = generator.real_images[idx].astype(np.float32)
                    model_inputs.append(self._model_input_from_raw(noisy, generator)[0])
                    noisy_batch.append(noisy)
                    target_batch.append(target)
                    clean_batch.append(clean)
                except Exception:
                    pass

            if not model_inputs:
                continue

            try:
                model_inputs = np.stack(model_inputs, axis=0)
                predictions = self.model.predict(
                    model_inputs,
                    batch_size=len(model_inputs),
                    verbose=0)
                predictions = self._to_raw_scale(predictions, generator)
                if predictions.ndim == 4 and predictions.shape[-1] == 1:
                    predictions = predictions[..., 0]

                noisy_arr = np.stack(noisy_batch, axis=0)
                target_arr = np.stack(target_batch, axis=0)
                clean_arr = np.stack(clean_batch, axis=0)
                self._update_intensity_summary(
                    summary,
                    noisy=noisy_arr,
                    target=target_arr,
                    clean=clean_arr,
                    pred=predictions,
                )

                for clean, pred in zip(clean_arr, predictions):
                    try:
                        current_psnr, current_ssim = self._psnr_ssim_to_clean(clean, pred)
                        if np.isfinite(current_psnr) and np.isfinite(current_ssim):
                            psnr_values.append(current_psnr)
                            ssim_values.append(current_ssim)
                    except Exception:
                        pass
            except Exception:
                pass

        if summary['num_images'] > 0:
            row = self._finalize_intensity_summary(global_epoch, 'train', summary)
            self._append_intensity_stats(
                row,
                self.train_intensity_log_file,
                'train_intensity_df',
                'train set')

        if not psnr_values or not ssim_values:
            return np.nan, np.nan, 0
        return float(np.mean(psnr_values)), float(np.mean(ssim_values)), len(psnr_values)
 
    def on_epoch_end(self, epoch, logs=None):
        global_epoch = epoch + 1 + self.epoch_offset   # [NEW] Global epoch index
 
        if not self.validation_data:
            print("Warning: no validation data available for PSNR/SSIM evaluation")
            return
 
        psnr_denoised_values = []
        ssim_denoised_values = []
        test_intensity_summary = self._new_intensity_summary()
        for batch_idx, (val_x, val_y, val_clean) in enumerate(self.validation_data):
            try:
                batch_size = val_x.shape[0]
                predictions = self.model.predict(val_x, batch_size=batch_size, verbose=0)
 
                if val_clean.shape != predictions.shape:
                    continue
 
                if val_clean.shape[-1] == 1:
                    noisy_2d = val_x[..., 0]
                    target_2d = val_y[..., 0]
                    clean_2d = val_clean[..., 0]
                    pred_2d = predictions[..., 0]
                else:
                    noisy_2d = val_x
                    target_2d = val_y
                    clean_2d = val_clean
                    pred_2d = predictions

                noisy_2d = self._to_raw_scale(noisy_2d, self.val_data_generator)
                target_2d = self._to_raw_scale(target_2d, self.val_data_generator)
                clean_2d = self._to_raw_scale(clean_2d, self.val_data_generator)
                pred_2d = self._to_raw_scale(pred_2d, self.val_data_generator)
                self._update_intensity_summary(
                    test_intensity_summary,
                    noisy=noisy_2d,
                    target=target_2d,
                    clean=clean_2d,
                    pred=pred_2d,
                )
 
                for i in range(clean_2d.shape[0]):
                    try:
                        y_clean = clean_2d[i]
                        y_pred = pred_2d[i]
 
                        lo = float(np.min(y_clean))
                        hi = float(np.max(y_clean))
                        dr = max(hi - lo, 1e-12)
 
                        clean_n = (y_clean - lo) / dr
                        pred_n = (y_pred - lo) / dr
 
                        current_psnr = psnr(clean_n, pred_n, data_range=1.0)
                        current_ssim = ssim(clean_n, pred_n, data_range=1.0)
                        if np.isfinite(current_psnr) and np.isfinite(current_ssim):
                            psnr_denoised_values.append(current_psnr)
                            ssim_denoised_values.append(current_ssim)
                    except:
                        pass
            except:
                pass

        if test_intensity_summary['num_images'] > 0:
            test_row = self._finalize_intensity_summary(
                global_epoch,
                'test',
                test_intensity_summary)
            self._append_intensity_stats(
                test_row,
                self.test_intensity_log_file,
                'test_intensity_df',
                'test set')
 
        if psnr_denoised_values and ssim_denoised_values:
            mean_psnr_d = np.mean(psnr_denoised_values)
            mean_ssim_d = np.mean(ssim_denoised_values)
            std_psnr_d = np.std(psnr_denoised_values)
            std_ssim_d = np.std(ssim_denoised_values)
            if logs is not None:
                logs['denoised_PSNR'] = float(mean_psnr_d)
                logs['denoised_SSIM'] = float(mean_ssim_d)
 
            print("")
            print(f"Global Epoch {global_epoch} (Stage {self.current_stage}) - "
                  f"based on {len(psnr_denoised_values)} samples")
            print(f"  Denoised: PSNR={mean_psnr_d:.4f}+/-{std_psnr_d:.4f}, "
                  f"SSIM={mean_ssim_d:.4f}+/-{std_ssim_d:.4f}")
            print("")
 
            current_val_loss = logs.get('val_loss', np.nan) if logs else np.nan
            log_entry = pd.DataFrame({
                'epoch': [global_epoch],
                'stage': [self.current_stage],
                'val_loss': [current_val_loss],
                'denoised_PSNR': [mean_psnr_d],
                'denoised_SSIM': [mean_ssim_d],
            })
            self.df = log_entry.copy() if self.df.empty else pd.concat(
                [self.df, log_entry], ignore_index=True)
 
            try:
                self.df.to_csv(self.log_file, index=False)
            except Exception as e:
                print(f"Failed to save PSNR/SSIM: {e}")

            train_psnr, train_ssim, train_metric_count = \
                self._evaluate_train_clean_metrics(global_epoch)
            if train_metric_count > 0:
                print(
                    f"  Train(clean subset): PSNR={train_psnr:.4f}, "
                    f"SSIM={train_ssim:.4f}, samples={train_metric_count}"
                )
            self._append_summary_log(
                global_epoch,
                logs,
                train_psnr=train_psnr,
                train_ssim=train_ssim,
                train_metric_count=train_metric_count)
            self._save_validation_visualization(global_epoch)
            self._save_train_visualization(global_epoch)
            self._check_metric_early_stop(global_epoch, mean_psnr_d, mean_ssim_d)
        else:
            print(f"Warning: Global Epoch {global_epoch} produced no valid metrics")

    def _check_metric_early_stop(self, global_epoch, mean_psnr, mean_ssim):
        psnr_improved = mean_psnr > self.best_psnr + self.psnr_min_delta
        ssim_improved = mean_ssim > self.best_ssim + self.ssim_min_delta

        if psnr_improved:
            self.best_psnr = mean_psnr
        if ssim_improved:
            self.best_ssim = mean_ssim

        if global_epoch <= self.early_stop_start_epoch:
            self.early_stop_wait = 0
            return

        if psnr_improved or ssim_improved:
            self.early_stop_wait = 0
            print(
                f"Metrics updated: best_PSNR={self.best_psnr:.4f}, "
                f"best_SSIM={self.best_ssim:.4f}"
            )
            return

        self.early_stop_wait += 1
        print(
            f"Early-stop monitor: PSNR/SSIM have not improved for {self.early_stop_wait}/"
            f"{self.early_stop_patience} consecutive epochs "
            f"(best_PSNR={self.best_psnr:.4f}, best_SSIM={self.best_ssim:.4f})"
        )
        if self.early_stop_wait >= self.early_stop_patience:
            print(
                f"Trigger early stopping: after epoch>{self.early_stop_start_epoch}, "
                f"PSNR and SSIM did not improve for {self.early_stop_patience} consecutive epochs."
            )
            self.model.stop_training = True
 



class LoggingCallback(tf.keras.callbacks.Callback):
 
    def __init__(self, loss_fn=None, log_freq=300):
        super().__init__()
        self.loss_fn = loss_fn
        self.log_freq = log_freq
        self.batch_in_epoch = 0
 
    def on_epoch_begin(self, epoch, logs=None):
        self.batch_in_epoch = 0
        logging.info("")
        logging.info(f"Epoch {epoch + 1} begins")
        if self.loss_fn:
            logging.info(f"  Current loss mode: {self.loss_fn._loss_mode}")
        logging.info("")
 
    def on_epoch_end(self, epoch, logs=None):
        if self.loss_fn and hasattr(self.loss_fn, 'on_epoch_end'):
            self.loss_fn.on_epoch_end()
 
        logging.info(f"\nEpoch {epoch + 1} ends:")
        logging.info(f"  Training loss: {logs.get('loss', 'N/A'):.6f}")
        logging.info(f"  Validation loss: {logs.get('val_loss', 'N/A'):.6f}")
        if 'mae' in logs:
            logging.info(f"  Training MAE: {logs.get('mae', 'N/A'):.6f}")
        if 'val_mae' in logs:
            logging.info(f"  Validation MAE: {logs.get('val_mae', 'N/A'):.6f}")
 
        if self.loss_fn and hasattr(self.loss_fn, 'last_losses'):
            try:
                lf = self.loss_fn
 
                # Raw loss breakdown
                logging.info(f"\nEpoch {epoch + 1} - raw loss breakdown [{lf._loss_mode}]:")
                logging.info(f"  L2 loss: {float(lf.last_losses['l2']):.6f}")
                logging.info(f"  SSIM loss: {float(lf.last_losses['ssim']):.6f}")
                logging.info(f"  L1 loss: {float(lf.last_losses['l1']):.6f}")
                if lf.use_sideband_loss:
                    logging.info(f"  Sideband phase loss: {float(lf.last_losses['sideband_phase']):.6f}")
                if lf.use_peak_fidelity:
                    logging.info(f"  Peak-fidelity loss: {float(lf.last_losses['peak_fidelity']):.6f}")
                if lf.use_poisson_nll:
                    logging.info(f"  Poisson NLL loss: {float(lf.last_losses['poisson_nll']):.6f}")
                logging.info(f"  Total loss: {float(lf.last_losses['total']):.6f}")
 
                # Normalized losses
                if lf.use_normalization and hasattr(lf, 'normalized_losses'):
                    logging.info(f"\nEpoch {epoch + 1} - normalized losses:")
                    logging.info(f"  L2: {float(lf.normalized_losses['l2']):.4f}")
                    logging.info(f"  SSIM: {float(lf.normalized_losses['ssim']):.4f}")
                    logging.info(f"  L1: {float(lf.normalized_losses['l1']):.4f}")
                    if lf.use_sideband_loss:
                        logging.info(f"  Sideband phase: {float(lf.normalized_losses['sideband_phase']):.4f}")
                    if lf.use_peak_fidelity:
                        logging.info(f"  Peak fidelity: {float(lf.normalized_losses['peak_fidelity']):.4f}")
                    if lf.use_poisson_nll:
                        logging.info(f"  Poisson NLL: {float(lf.normalized_losses['poisson_nll']):.4f}")
 
                    if lf.use_ema and lf.initialized:
                        logging.info(f"\nEMA normalization baselines (decay={lf.ema_decay}):")
                        for k in lf._loss_keys:
                            logging.info(f"  {k}: {float(lf.norm_values[k]):.6f}")
 
                # Loss weights
                logging.info(f"\nLoss weights:")
                logging.info(f"  L2: {lf.l2_weight:.3f}")
                logging.info(f"  SSIM: {lf.ssim_weight:.3f}")
                logging.info(f"  L1: {lf.l1_weight:.3f}")
                if lf.use_sideband_loss:
                    logging.info(f"  Sideband phase: {lf.sideband_phase_weight:.3f}")
                if lf.use_peak_fidelity:
                    logging.info(f"  Peak fidelity: {lf.peak_fidelity_weight:.3f}")
                if lf.use_poisson_nll:
                    logging.info(f"  Poisson NLL: {lf.poisson_nll_weight:.3f}")
 
                # Loss balance
                loss_values = [
                    float(lf.last_losses['l2']),
                    float(lf.last_losses['ssim']),
                    float(lf.last_losses['l1']),
                ]
                if lf.use_sideband_loss:
                    loss_values.append(float(lf.last_losses['sideband_phase']))
                if lf.use_peak_fidelity:
                    loss_values.append(float(lf.last_losses['peak_fidelity']))
                if lf.use_poisson_nll:
                    loss_values.append(float(lf.last_losses['poisson_nll']))
 
                non_zero = [v for v in loss_values if v > 1e-6]
                if len(non_zero) >= 2:
                    ratio = max(non_zero) / (min(non_zero) + 1e-6)
                    logging.info(f"\nRaw loss balance: max/min ratio = {ratio:.2f}")
                    if not lf.use_normalization and ratio > 10:
                        logging.warning(f"  Loss-term scales differ substantially; check weights or enable normalization")
 
                # Learning rate
                if hasattr(self.model.optimizer, 'learning_rate'):
                    lr = self.model.optimizer.learning_rate
                    if hasattr(lr, 'numpy'):
                        logging.info(f"\nCurrent learning rate: {float(lr.numpy()):.2e}")
                    elif callable(lr):
                        current_lr = lr(self.model.optimizer.iterations)
                        logging.info(f"\nCurrent learning rate: {float(current_lr):.2e}")
 
            except Exception as e:
                logging.error(f"Error while collecting loss statistics: {str(e)}")
                import traceback
                logging.error(traceback.format_exc())
 
        logging.info("")
 
    def on_train_batch_end(self, batch, logs=None):
        self.batch_in_epoch += 1
        total_batches = self.params.get('steps', 0)
        is_last = (batch == total_batches - 1) if total_batches > 0 else False
 
        if self.loss_fn and hasattr(self.loss_fn, 'is_last_batch'):
            self.loss_fn.is_last_batch.assign(is_last)
 
        # NormalizedLoss._log_step used to be called from the tf.executing_eagerly()
        # branch inside call(), but call() runs inside a tf.function graph.
        # That branch never executed in full training logs; no "Step N" entries appeared.
        # This callback now triggers it eagerly according to loss_fn.log_freq.
        if self.loss_fn is not None and hasattr(self.loss_fn, '_log_step'):
            lf_freq = getattr(self.loss_fn, 'log_freq', 100) or 100
            if (self.batch_in_epoch % lf_freq == 0) or is_last:
                try:
                    self.loss_fn._log_step()
                except Exception as e:
                    logging.debug(f"_log_step failed: {e}")

        should_log = (self.batch_in_epoch % self.log_freq == 0) or is_last
        if should_log and self.loss_fn and hasattr(self.loss_fn, 'last_losses'):
            try:
                lf = self.loss_fn
                msg = f"Batch {self.batch_in_epoch}"
                if is_last:
                    msg += " (last batch)"
                msg += f" [{lf._loss_mode}]"
                msg += f" - total loss: {float(lf.last_losses['total']):.6f}"
                msg += f"\n  (L2:{float(lf.last_losses['l2']):.4f}"
                msg += f", SSIM:{float(lf.last_losses['ssim']):.4f}"
                msg += f", L1:{float(lf.last_losses['l1']):.4f}"
                if lf.use_sideband_loss:
                    msg += f", SB_Phase:{float(lf.last_losses['sideband_phase']):.4f}"
                if lf.use_peak_fidelity:
                    msg += f", PeakFid:{float(lf.last_losses['peak_fidelity']):.4f}"
                if lf.use_poisson_nll:
                    msg += f", Poisson:{float(lf.last_losses['poisson_nll']):.4f}"
                msg += ")"
                logging.info(msg)
            except Exception:
                pass
 
    def on_train_begin(self, logs=None):
        logging.info("")
        logging.info("Training started")
        logging.info("")
        if self.loss_fn:
            lf = self.loss_fn
            logging.info(f"\nLoss function config: {type(lf).__name__}")
            logging.info(f"  Initial loss mode: {lf._loss_mode}")
            logging.info(f"\n  Loss weights:")
            logging.info(f"    L2: {lf.l2_weight:.3f}")
            logging.info(f"    SSIM: {lf.ssim_weight:.3f}")
            logging.info(f"    L1: {lf.l1_weight:.3f}")
            if lf.use_sideband_loss:
                logging.info(f"    Sideband phase: {lf.sideband_phase_weight:.3f}")
            if lf.use_peak_fidelity:
                logging.info(f"    Peak fidelity: {lf.peak_fidelity_weight:.3f}")
            if lf.use_poisson_nll:
                logging.info(f"    Poisson NLL: {lf.poisson_nll_weight:.3f}")
 
            logging.info(f"\n  Normalization: {'enabled' if lf.use_normalization else 'disabled'}")
            if lf.use_normalization:
                logging.info(f"    EMA: {lf.use_ema}, decay: {lf.ema_decay}")
                logging.info(f"    Update mode: {lf.norm_update_mode}, method: {lf.norm_method}")
 
            logging.info(f"\n  Sideband phase loss: {'enabled' if lf.use_sideband_loss else 'disabled'}")
            logging.info(f"  Peak-fidelity loss: {'enabled' if lf.use_peak_fidelity else 'disabled'}")
            logging.info(f"  Poisson NLL loss: {'enabled' if lf.use_poisson_nll else 'disabled'}")
            if lf.use_peak_fidelity:
                logging.info(f"    Asymmetric penalty coefficient: {lf.peak_attenuation_penalty}")
                logging.info(f"    Amplitude weighting exponent: {lf.amp_power}")
                logging.info(f"    Sideband size factor: {lf.sb_size_factor}")
 
    def on_train_end(self, logs=None):
        logging.info("")
        logging.info("Training finished")
        if self.loss_fn and hasattr(self.loss_fn, 'last_losses'):
            try:
                lf = self.loss_fn
                logging.info(f"\nFinal loss breakdown [{lf._loss_mode}]:")
                logging.info(f"  L2: {float(lf.last_losses['l2']):.6f}")
                logging.info(f"  SSIM: {float(lf.last_losses['ssim']):.6f}")
                logging.info(f"  L1: {float(lf.last_losses['l1']):.6f}")
                if lf.use_sideband_loss:
                    logging.info(f"  Sideband phase: {float(lf.last_losses['sideband_phase']):.6f}")
                if lf.use_peak_fidelity:
                    logging.info(f"  Peak fidelity: {float(lf.last_losses['peak_fidelity']):.6f}")
                if lf.use_poisson_nll:
                    logging.info(f"  Poisson NLL: {float(lf.last_losses['poisson_nll']):.6f}")
                logging.info(f"  Total loss: {float(lf.last_losses['total']):.6f}")
            except Exception as e:
                logging.warning(f"Error while collecting final statistics: {str(e)}")
        logging.info("")



# LossPlotCallback: six loss terms including Poisson NLL

class LossPlotCallback(tf.keras.callbacks.Callback):
    """Continuous multi-stage version: all stages write to the same CSV and plot.

    The CSV is reinitialized for each training run so old records do not leak into a reused save_dir.
    """
 
    def __init__(self, loss_fn, save_dir, epoch_offset=0):
        super().__init__()
        self.loss_fn = loss_fn
        self.save_dir = save_dir
        self.epoch_offset = epoch_offset
        self.current_stage = 1
 
        os.makedirs(save_dir, exist_ok=True)
 
        self.csv_file_raw = os.path.join(save_dir, 'loss_history_raw.csv')
        self.csv_file_normalized = os.path.join(save_dir, 'loss_history_normalized.csv')
 
        self.history = self._load_or_init_history()
 
        self.epoch_accumulator = {k: 0.0 for k in [
            'l2_raw', 'ssim_raw', 'l1_raw',
            'sideband_phase_raw', 'peak_fidelity_raw', 'poisson_nll_raw',
            'l2_norm', 'ssim_norm', 'l1_norm',
            'sideband_phase_norm', 'peak_fidelity_norm', 'poisson_nll_norm',
            'total'
        ]}
        self.batch_count = 0
 
        self._write_csv_header()
 
    def _load_or_init_history(self):
        keys = ['epoch', 'stage',
                'l2_raw', 'ssim_raw', 'l1_raw',
                'sideband_phase_raw', 'peak_fidelity_raw', 'poisson_nll_raw',
                'l2_norm', 'ssim_norm', 'l1_norm',
                'sideband_phase_norm', 'peak_fidelity_norm', 'poisson_nll_norm',
                'total', 'loss_mode']
        return {k: [] for k in keys}
 
    def _write_csv_header(self):
        import csv
        headers = ['epoch', 'stage', 'loss_mode',
                    'l2_raw', 'ssim_raw', 'l1_raw',
                    'sideband_phase_raw', 'peak_fidelity_raw', 'poisson_nll_raw',
                    'total']
        with open(self.csv_file_raw, 'w', newline='') as f:
            csv.writer(f).writerow(headers)
 
        norm_headers = ['epoch', 'stage', 'loss_mode',
                        'l2_norm', 'ssim_norm', 'l1_norm',
                        'sideband_phase_norm', 'peak_fidelity_norm', 'poisson_nll_norm',
                        'total']
        with open(self.csv_file_normalized, 'w', newline='') as f:
            csv.writer(f).writerow(norm_headers)
 
    def reset_for_new_stage(self, epoch_offset, stage_num):
        self.epoch_offset = epoch_offset
        self.current_stage = stage_num
        print(f"LossPlot callback reset: epoch_offset={epoch_offset}, stage={stage_num}")
 
 
    def on_epoch_begin(self, epoch, logs=None):
        for k in self.epoch_accumulator:
            self.epoch_accumulator[k] = 0.0
        self.batch_count = 0
 
    def on_batch_end(self, batch, logs=None):
        if self.loss_fn and hasattr(self.loss_fn, 'last_losses'):
            try:
                lf = self.loss_fn
                self.epoch_accumulator['l2_raw'] += float(lf.last_losses['l2'])
                self.epoch_accumulator['ssim_raw'] += float(lf.last_losses['ssim'])
                self.epoch_accumulator['l1_raw'] += float(lf.last_losses['l1'])
                self.epoch_accumulator['sideband_phase_raw'] += float(lf.last_losses['sideband_phase'])
                self.epoch_accumulator['peak_fidelity_raw'] += float(lf.last_losses['peak_fidelity'])
                self.epoch_accumulator['poisson_nll_raw'] += float(lf.last_losses['poisson_nll'])
                self.epoch_accumulator['total'] += float(lf.last_losses['total'])
 
                if lf.use_normalization and hasattr(lf, 'normalized_losses'):
                    self.epoch_accumulator['l2_norm'] += float(lf.normalized_losses['l2'])
                    self.epoch_accumulator['ssim_norm'] += float(lf.normalized_losses['ssim'])
                    self.epoch_accumulator['l1_norm'] += float(lf.normalized_losses['l1'])
                    self.epoch_accumulator['sideband_phase_norm'] += float(lf.normalized_losses['sideband_phase'])
                    self.epoch_accumulator['peak_fidelity_norm'] += float(lf.normalized_losses['peak_fidelity'])
                    self.epoch_accumulator['poisson_nll_norm'] += float(lf.normalized_losses['poisson_nll'])
                self.batch_count += 1
            except:
                pass
 
    def on_epoch_end(self, epoch, logs=None):
        global_epoch = epoch + 1 + self.epoch_offset
 
        if self.batch_count > 0:
            try:
                import csv
                n = self.batch_count
                raw_keys = ['l2_raw', 'ssim_raw', 'l1_raw',
                            'sideband_phase_raw', 'peak_fidelity_raw',
                            'poisson_nll_raw', 'total']
                raw_avg = {k: self.epoch_accumulator[k] / n for k in raw_keys}
 
                loss_mode = self.loss_fn._loss_mode if self.loss_fn else 'unknown'
 
                self.history['epoch'].append(global_epoch)
                self.history['stage'].append(self.current_stage)
                self.history['loss_mode'].append(loss_mode)
                for k, v in raw_avg.items():
                    self.history[k].append(v)
 
                with open(self.csv_file_raw, 'a', newline='') as f:
                    csv.writer(f).writerow([
                        global_epoch, self.current_stage, loss_mode,
                        raw_avg['l2_raw'], raw_avg['ssim_raw'],
                        raw_avg['l1_raw'], raw_avg['sideband_phase_raw'],
                        raw_avg['peak_fidelity_raw'], raw_avg['poisson_nll_raw'],
                        raw_avg['total']
                    ])
 
                if self.loss_fn.use_normalization:
                    norm_keys = ['l2_norm', 'ssim_norm', 'l1_norm',
                                 'sideband_phase_norm', 'peak_fidelity_norm',
                                 'poisson_nll_norm']
                    norm_avg = {k: self.epoch_accumulator[k] / n for k in norm_keys}
                    for k, v in norm_avg.items():
                        self.history[k].append(v)
 
                    with open(self.csv_file_normalized, 'a', newline='') as f:
                        csv.writer(f).writerow([
                            global_epoch, self.current_stage, loss_mode,
                            norm_avg['l2_norm'], norm_avg['ssim_norm'],
                            norm_avg['l1_norm'], norm_avg['sideband_phase_norm'],
                            norm_avg['peak_fidelity_norm'], norm_avg['poisson_nll_norm'],
                            raw_avg['total']
                        ])
                else:
                    # Pad missing values so history lengths stay aligned
                    for k in ['l2_norm', 'ssim_norm', 'l1_norm',
                              'sideband_phase_norm', 'peak_fidelity_norm',
                              'poisson_nll_norm']:
                        self.history[k].append(0.0)
 
                try:
                    self._plot_raw_losses()
                except Exception as e:
                    print(f"Plotting failed: {e}")
            except Exception as e:
                print(f"Failed to record loss: {e}")
 
    def _get_active_components(self):
        lf = self.loss_fn
        components = []
        if lf.l2_weight > 0 or lf._raw_weights['l2'] > 0:
            components.append(('l2_raw', 'l2_norm', '#45B7D1', 'L2 Loss', '^'))
        if lf.ssim_weight > 0 or lf._raw_weights['ssim'] > 0:
            components.append(('ssim_raw', 'ssim_norm', '#FFA07A', 'SSIM Loss', 'd'))
        if lf.l1_weight > 0 or lf._raw_weights['l1'] > 0:
            components.append(('l1_raw', 'l1_norm', '#98D8C8', 'L1 Loss', 'v'))
        if lf.use_sideband_loss and (lf.sideband_phase_weight > 0 or lf._raw_weights['sideband_phase'] > 0):
            components.append(('sideband_phase_raw', 'sideband_phase_norm',
                               '#9B59B6', 'Sideband Phase', '*'))
        if lf.use_peak_fidelity and (lf.peak_fidelity_weight > 0 or lf._raw_weights['peak_fidelity'] > 0):
            components.append(('peak_fidelity_raw', 'peak_fidelity_norm',
                               '#E74C3C', 'Peak Fidelity', '*'))

        components.append(('poisson_nll_raw', 'poisson_nll_norm',
                           '#F39C12', 'Poisson NLL', 'P'))
        return components
 
    def _plot_raw_losses(self):
        save_path = os.path.join(self.save_dir, 'loss_curves_raw.png')
        result = VZ.plot_raw_losses(self.history, self._get_active_components(), save_path)
        if result:
            print(f"Loss curve saved: {result}")



class GlobalCSVLogger(tf.keras.callbacks.Callback):
    """Multi-stage CSV logger with global epoch numbering; overwrites old files for each training run."""
 
    def __init__(self, filepath, epoch_offset=0):
        super().__init__()
        self.filepath = filepath
        self.epoch_offset = epoch_offset
        self.current_stage = 1
        self._header_written = False
        parent = os.path.dirname(filepath)
        if parent:
            os.makedirs(parent, exist_ok=True)
        open(self.filepath, 'w').close()
 
    def reset_for_new_stage(self, epoch_offset, stage_num):
        self.epoch_offset = epoch_offset
        self.current_stage = stage_num
 
    def on_epoch_end(self, epoch, logs=None):
        import csv
        logs = logs or {}
        global_epoch = epoch + 1 + self.epoch_offset
 
        row = {'global_epoch': global_epoch, 'stage': self.current_stage}
        row.update({k: f"{v:.6f}" for k, v in logs.items()})
 
        if not self._header_written:
            with open(self.filepath, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=row.keys())
                writer.writeheader()
                writer.writerow(row)
            self._header_written = True
        else:
            with open(self.filepath, 'a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=row.keys())
                writer.writerow(row)


class DenoiserTrainingModel(tf.keras.Model):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.train_loss_tracker = tf.keras.metrics.Mean(name='loss')
        self.mae_tracker = tf.keras.metrics.Mean(name='mae')
        self.mse_tracker = tf.keras.metrics.Mean(name='mse')

    @property
    def metrics(self):
        return [self.train_loss_tracker, self.mae_tracker, self.mse_tracker]

    def train_step(self, data):
        x, y, sample_weight = keras.utils.unpack_x_y_sample_weight(data)

        if hasattr(self.loss, 'in_training'):
            self.loss.in_training.assign(True)
        with tf.GradientTape() as tape:
            y_pred = self(x, training=True)
            loss = self.compute_loss(
                x=x, y=y, y_pred=y_pred, sample_weight=sample_weight)
            loss_for_grad = (
                self.optimizer.scale_loss(loss)
                if hasattr(self.optimizer, 'scale_loss') else loss
            )

        gradients = tape.gradient(loss_for_grad, self.trainable_variables)
        loss_for_log = loss
        if hasattr(self.loss, 'last_losses') and 'total' in self.loss.last_losses:
            loss_for_log = self.loss.last_losses['total']
        self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))

        y_f32 = tf.cast(y, tf.float32)
        pred_f32 = tf.cast(y_pred, tf.float32)
        self.train_loss_tracker.update_state(loss_for_log)
        self.mae_tracker.update_state(tf.reduce_mean(tf.abs(y_f32 - pred_f32)))
        self.mse_tracker.update_state(tf.reduce_mean(tf.square(y_f32 - pred_f32)))
        return {metric.name: metric.result() for metric in self.metrics}

    def test_step(self, data):
        x, y, sample_weight = keras.utils.unpack_x_y_sample_weight(data)

        if hasattr(self.loss, 'in_training'):
            self.loss.in_training.assign(False)
        y_pred = self(x, training=False)
        loss = self.compute_loss(
            x=x, y=y, y_pred=y_pred, sample_weight=sample_weight)
        loss_for_log = loss
        if hasattr(self.loss, 'last_losses') and 'total' in self.loss.last_losses:
            loss_for_log = self.loss.last_losses['total']

        y_f32 = tf.cast(y, tf.float32)
        pred_f32 = tf.cast(y_pred, tf.float32)
        self.train_loss_tracker.update_state(loss_for_log)
        self.mae_tracker.update_state(tf.reduce_mean(tf.abs(y_f32 - pred_f32)))
        self.mse_tracker.update_state(tf.reduce_mean(tf.square(y_f32 - pred_f32)))
        return {metric.name: metric.result() for metric in self.metrics}






# Training-control callbacks

class SaveEveryEpoch(tf.keras.callbacks.Callback):
    def __init__(self, save_dir, save_every=1):
        super().__init__()
        self.save_dir = save_dir
        self.save_every = save_every
 
    def on_epoch_end(self, epoch, logs=None):
        if self.save_every <= 0 or (epoch + 1) % self.save_every != 0:
            return
        self.model.save(os.path.join(self.save_dir, 'model.keras'))
        self.model.save_weights(os.path.join(self.save_dir, 'model.weights.h5'))
 

# Cosine-decay callback

class StageCosineDecayCallback(tf.keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.init_lr = 1e-3
        self.total_steps = 1
        self.current_step = 0
        self.alpha = 1e-6
 
    def reset(self, init_lr, total_steps):
        self.init_lr = init_lr
        self.total_steps = total_steps
        self.current_step = 0
 
    def on_train_batch_begin(self, batch, logs=None):
        t = self.current_step
        lr = self.alpha + 0.5 * (self.init_lr - self.alpha) * (
                1.0 + np.cos(np.pi * t / self.total_steps))
        self.model.optimizer.learning_rate.assign(lr)
        self.current_step += 1


__all__ = [
    'PSNR_SSIM_Callback',
    'LoggingCallback', 'GlobalCSVLogger', 'LossPlotCallback',
    'DenoiserTrainingModel',
    'SaveEveryEpoch', 'StageCosineDecayCallback',
]

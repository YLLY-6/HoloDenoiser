"""
Noise2Noise unsupervised data generator

Folder structure:
  Vacuum{rate}_dr{doserate}_noise2{train/val/test}/: noise image 1 (input)
  Vacuum{rate}_dr{doserate}_noise2/: noise image 2 (independent sample, N2N target)
  Vacuum{rate}_dr{doserate}_clean/: clean image (for evaluation only)

Training: input=noise1, target=noise2 (two independent noisy images)
Evaluation: use clean images to compute PSNR / SSIM
"""

import numpy as np
import os
from glob import glob
from tensorflow.keras.utils import Sequence
from PIL import Image


class DataGenerator_N2N_Patch(Sequence):
    def __init__(self, base_paths, doserates, rates, data_type, batch_size,
                 use_normalization=True, max_samples=None, load_clean=False,
                 patch_size=None, patches_per_image=1, global_scale=None,
                 bidirectional_low_dose=False,
                 bidirectional_doserates=None):
        """
        Args:
            patch_size:        patch crop size (square). None = full image.
            patches_per_image: number of patches sampled from each image per epoch.
                               setting this to 4-8 can improve small-dataset utilization.
                               only meaningful when patch_size is not None.
        """
        super().__init__()
        self.base_paths = base_paths
        self.doserates = doserates
        self.rates = rates
        self.batch_size = batch_size
        self.data_type = data_type
        self.use_normalization = use_normalization
        self.global_scale = None
        if global_scale is not None:
            self.set_global_scale(global_scale, quiet=True)
        self.max_samples = max_samples
        self.load_clean = load_clean
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        self.bidirectional_low_dose = bool(bidirectional_low_dose) and data_type == 'train'
        if bidirectional_doserates is None:
            bidirectional_doserates = ['10', '20']
        self.bidirectional_doserates = {str(v) for v in bidirectional_doserates}
        self.bidirectional_sample_count = 0

        # Load full images into memory
        self.noise1_images, self.noise2_images, self.clean_images, self.metadata = \
            self._load_all_images()

        self.num_images = len(self.noise1_images)   # number of source images
        self._build_sample_index()                  # build oversampling index
        self._update_steps()

        # data augmentation
        self.augmentation_modes = {
            0: 'original',
            1: 'rotate_90',
            2: 'rotate_180',
            3: 'rotate_270',
            4: 'flip_h',
            5: 'flip_v',
            6: 'flip_h_rot90',
            7: 'flip_v_rot90',
        }

        print(f"\n{'='*60}")
        print(f"Patch data generator initialized [{data_type}]")
        print(f"  source image count:       {self.num_images}")
        print(f"  patches per image:   {self.patches_per_image}")
        print(f"  effective sample count:       {self.num_samples}")
        if self.bidirectional_low_dose:
            print(f"  low-dose bidirectional N2N:  enabled, doserate={sorted(self.bidirectional_doserates)}, "
                  f"reverse samples={self.bidirectional_sample_count}")
        print(f"  Patch size:       {patch_size if patch_size else 'full image'}")
        print(f"  Batch size:         {batch_size}")
        if self._uses_global_scale():
            print(f"  Global scale:     {self.global_scale:.8g}")
        print(f"  steps per epoch:    {self.steps_per_epoch}")
        print(f"{'='*60}\n")

    def _uses_global_scale(self):
        return isinstance(self.use_normalization, str) and \
            self.use_normalization.lower() in ('global', 'global_scale')

    def set_global_scale(self, global_scale, quiet=False):
        global_scale = float(global_scale)
        if not np.isfinite(global_scale) or global_scale <= 0.0:
            raise ValueError(f"global_scale must be a positive finite number, current value is {global_scale}")
        self.global_scale = global_scale
        self.use_normalization = 'global'
        if not quiet:
            print(f"  global-scale normalization enabled: scale={self.global_scale:.8g}")

    def _normalize_with_current_mode(self, image, reference_noise=None):
        image = image.astype(np.float32)
        if self._uses_global_scale():
            if self.global_scale is None:
                raise RuntimeError("use_normalization='global' requires setting global_scale first")
            return image / self.global_scale

        if self.use_normalization:
            ref = image if reference_noise is None else reference_noise
            lo = np.min(ref)
            hi = np.max(ref)
            dr = max(hi - lo, 1.0)
            return (image - lo) / dr

        return image

    # Oversampling index

    def _build_sample_index(self):
        """
        Build the oversampling index table:
            self.sample_index[k] = (source image index, whether to swap noise1/noise2)

        For example num_images=3, patches_per_image=4 gives sample_index length 12:
            [(0, False) x4, (1, False) x4, (2, False) x4]

        Shuffle this index table at the start of each epoch; multiple samples from the same image
        are distributed across batches, with an independent _random_crop position each time.
        """
        ppi = self.patches_per_image if self.patch_size is not None else 1
        sample_index = []
        bidirectional_count = 0
        for img_idx in range(self.num_images):
            sample_index.extend([(img_idx, False)] * ppi)
            if self._use_bidirectional_pair(img_idx):
                sample_index.extend([(img_idx, True)] * ppi)
                bidirectional_count += ppi
        self.sample_index = sample_index
        self.num_samples = len(self.sample_index)
        self.bidirectional_sample_count = bidirectional_count

    def _use_bidirectional_pair(self, img_idx):
        if not self.bidirectional_low_dose:
            return False
        if img_idx >= len(self.metadata):
            return False
        doserate = str(self.metadata[img_idx].get('doserate', ''))
        return doserate in self.bidirectional_doserates

    def _parse_sample_record(self, record):
        if isinstance(record, tuple):
            return int(record[0]), bool(record[1])
        if isinstance(record, (list, np.ndarray)) and len(record) == 2:
            return int(record[0]), bool(record[1])
        return int(record), False

    def _update_steps(self):
        if self.num_samples > 0 and self.batch_size > 0:
            self.steps_per_epoch = max(self.num_samples // self.batch_size, 1)
        else:
            self.steps_per_epoch = 0

    def update_params(self, patch_size=None, batch_size=None, patches_per_image=None):
        if patch_size is not None:
            self.patch_size = patch_size
        if batch_size is not None:
            self.batch_size = batch_size
        if patches_per_image is not None:
            self.patches_per_image = patches_per_image

        self._build_sample_index()
        self._update_steps()

        print(f"  Update: patch_size={self.patch_size}, "
              f"batch_size={self.batch_size}, "
              f"patches_per_image={self.patches_per_image}, "
              f"reverse samples={self.bidirectional_sample_count}, "
              f"effective samples={self.num_samples}, "
              f"steps/epoch={self.steps_per_epoch}")

    # Image loading

    def _load_all_images(self):
        noise1_images = []
        noise2_images = []
        clean_images = []
        metadata = []

        for base_path in self.base_paths:
            for doserate in self.doserates:
                for rate in self.rates:
                    if self.max_samples and len(noise1_images) >= self.max_samples:
                        break
                    noise1_dir = self._format_path(base_path, rate, doserate, self.data_type)
                    if not os.path.exists(noise1_dir):
                        continue

                    noise1_files = sorted(glob(os.path.join(noise1_dir, '*.tif')))
                    if not noise1_files:
                        continue

                    clean_cache = {}
                    for noise1_file in noise1_files:
                        noise2_file = self._get_noise2_path(noise1_file, rate, doserate)
                        clean_file = self._get_clean_path(noise1_file, rate, doserate)

                        if not os.path.exists(noise2_file):
                            continue
                        if self.load_clean and not os.path.exists(clean_file):
                            continue

                        try:
                            noise1_arr = np.array(Image.open(noise1_file)).astype(np.float32)
                            noise2_arr = np.array(Image.open(noise2_file)).astype(np.float32)

                            clean_arr = None
                            if self.load_clean:
                                if clean_file in clean_cache:
                                    clean_arr = clean_cache[clean_file]
                                else:
                                    clean_arr = np.array(Image.open(clean_file)).astype(np.float32)
                                    clean_cache[clean_file] = clean_arr

                            if noise1_arr.size == 0 or noise2_arr.size == 0:
                                continue

                            noise1_images.append(noise1_arr)
                            noise2_images.append(noise2_arr)
                            if self.load_clean and clean_arr is not None:
                                clean_images.append(clean_arr)
                            metadata.append({
                                'doserate': doserate, 'rate': rate,
                                'noise1_file': noise1_file,
                                'noise2_file': noise2_file,
                            })
                            if self.max_samples and len(noise1_images) >= self.max_samples:
                                break
                        except Exception as e:
                            print(f"  Read failed: {noise1_file}, error: {e}")
                if self.max_samples and len(noise1_images) >= self.max_samples:
                    break
            if self.max_samples and len(noise1_images) >= self.max_samples:
                break

        if self.max_samples and len(noise1_images) > self.max_samples:
            idx = np.random.choice(len(noise1_images), self.max_samples, replace=False)
            noise1_images = [noise1_images[i] for i in idx]
            noise2_images = [noise2_images[i] for i in idx]
            if self.load_clean:
                clean_images = [clean_images[i] for i in idx]
            metadata = [metadata[i] for i in idx]

        clean_arr = np.array(clean_images) if self.load_clean and clean_images else None
        return np.array(noise1_images), np.array(noise2_images), clean_arr, metadata

    def _format_path(self, base_path, rate, doserate, data_type):
        result = base_path
        if result.count('{}') >= 3:
            result = result.replace('{}', str(rate), 1) \
                           .replace('{}', str(doserate), 1) \
                           .replace('{}', str(data_type), 1)
        return result

    def _get_noise2_path(self, noise1_path, rate, doserate):
        filename = os.path.basename(noise1_path)
        dataset_root = os.path.dirname(os.path.dirname(noise1_path))
        noise2_dir = os.path.join(dataset_root, f"Vacuum{rate}_dr{doserate}_noise2")
        stem = filename.replace('.tif', '')
        if stem.endswith('_noise1'):
            stem = stem[:-len('_noise1')]
        name = stem + '_noise2.tif'
        return os.path.join(noise2_dir, name)

    def _get_clean_path(self, noise1_path, rate, doserate):
        filename = os.path.basename(noise1_path)
        dataset_root = os.path.dirname(os.path.dirname(noise1_path))
        clean_dir = os.path.join(dataset_root, f"Vacuum{rate}_dr{doserate}_clean")
        parts = filename.replace('.tif', '').split('_')
        if parts and parts[-1] == 'noise1':
            parts = parts[:-1]
        if parts and (parts[-1].isdigit() or parts[-1].startswith('val') or parts[-1].startswith('test')):
            parts = parts[:-1]
        name = '_'.join(parts) + '_clean.tif'
        return os.path.join(clean_dir, name)

    # Random Crop

    def _random_crop(self, *images):
        if self.patch_size is None:
            return images

        h, w = images[0].shape[:2]
        ps = self.patch_size

        if h < ps or w < ps:
            return images

        top = np.random.randint(0, h - ps + 1)
        left = np.random.randint(0, w - ps + 1)

        return tuple(img[top:top+ps, left:left+ps] for img in images)

    # data augmentation

    def _augment(self, img, mode):
        if img is None:
            return img
        img = img.copy()
        if mode == 0:
            return img
        elif mode == 1:
            return np.rot90(img, 1)
        elif mode == 2:
            return np.rot90(img, 2)
        elif mode == 3:
            return np.rot90(img, 3)
        elif mode == 4:
            return np.fliplr(img)
        elif mode == 5:
            return np.flipud(img)
        elif mode == 6:
            return np.rot90(np.fliplr(img), 1)
        elif mode == 7:
            return np.rot90(np.flipud(img), 1)
        return img

    # Batch assembly

    def __getitem__(self, idx):
        # Read the source image index for this batch from sample_index
        start = idx * self.batch_size
        end = min((idx + 1) * self.batch_size, self.num_samples)

        batch_noise1_out = []
        batch_noise2_out = []

        for k in range(start, end):
            # Indirectly index source images through sample_index
            img_idx, swap_pair = self._parse_sample_record(self.sample_index[k])

            if swap_pair:
                noise1_img = self.noise2_images[img_idx]
                noise2_img = self.noise1_images[img_idx]
            else:
                noise1_img = self.noise1_images[img_idx]
                noise2_img = self.noise2_images[img_idx]

            # 1. Random crop; when an image is sampled multiple times, each crop position is independent.
            noise1_img, noise2_img = self._random_crop(noise1_img, noise2_img)

            # 2. data augmentation
            if self.data_type == 'train':
                mode = np.random.randint(0, len(self.augmentation_modes))
            else:
                mode = 0
            noise1_img = self._augment(noise1_img, mode)
            noise2_img = self._augment(noise2_img, mode)

            # 3. normalization
            if self._uses_global_scale():
                noise1_img = self._normalize_with_current_mode(noise1_img)
                noise2_img = self._normalize_with_current_mode(noise2_img)
            elif self.use_normalization:
                noise1_ref = noise1_img
                noise1_img = self._normalize_with_current_mode(noise1_img, noise1_ref)
                noise2_img = self._normalize_with_current_mode(noise2_img, noise1_ref)

            batch_noise1_out.append(noise1_img.astype(np.float32))
            batch_noise2_out.append(noise2_img.astype(np.float32))

        noise1_arr = np.array(batch_noise1_out)
        noise2_arr = np.array(batch_noise2_out)

        if noise1_arr.ndim == 3:
            noise1_arr = np.expand_dims(noise1_arr, -1)
            noise2_arr = np.expand_dims(noise2_arr, -1)

        return noise1_arr, noise2_arr

    def get_clean_batch(self, idx):
        """Get a clean batch (for evaluation, without cropping)"""
        if self.clean_images is None:
            return None

        start = idx * self.batch_size
        end = min((idx + 1) * self.batch_size, self.num_samples)

        batch_out = []
        for k in range(start, end):
            img_idx, swap_pair = self._parse_sample_record(self.sample_index[k])
            img_clean = self.clean_images[img_idx].copy()
            img_noise = self.noise2_images[img_idx] if swap_pair else self.noise1_images[img_idx]

            if self._uses_global_scale():
                img_clean = self._normalize_with_current_mode(img_clean)
            elif self.use_normalization:
                img_clean = self._normalize_with_current_mode(img_clean, img_noise)

            batch_out.append(img_clean.astype(np.float32))

        arr = np.array(batch_out)
        if arr.ndim == 3:
            arr = np.expand_dims(arr, -1)
        return arr

    def __len__(self):
        return self.steps_per_epoch

    def on_epoch_end(self):

        if self.num_samples > 0:
            np.random.shuffle(self.sample_index)

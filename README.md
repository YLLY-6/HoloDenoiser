# HoloDenoiser
Deep-learning-based denoising for improved phase precision in electron holography of electromagnetic fields in nanoscale materials

# HoloDenoiser

**Deep-learning-based denoising for improved phase precision in electron holography of electromagnetic fields in nanoscale materials**

[![Paper](https://img.shields.io/badge/Paper-Advanced%20Science-blue)](https://doi.org/10.1002/advs.77380)
[![Dataset](https://img.shields.io/badge/Dataset-Zenodo-1682D4)](https://doi.org/10.5281/zenodo.22226803)
---

## Overview

Off-axis electron holography recovers the phase of the electron wave and therefore gives direct access to electromagnetic fields inside nanoscale materials. Its practical resolution, however, is limited by phase noise: the electron dose that a specimen can tolerate is finite, and low-dose holograms carry a phase error large enough to obscure the weak fields of interest.

**HoloDenoiser** is a deep-learning denoiser built specifically for this problem. Rather than treating a hologram as an ordinary image, the network exploits the structure that off-axis holography imposes on it — the interference carrier and its sidebands in the Fourier domain — and combines image-domain processing with explicit frequency-domain priors. The result is a substantial gain in phase precision at fixed dose, without the resolution loss that conventional smoothing incurs.

Training follows a Noise2Noise scheme, so no noise-free ground truth is required: the model learns from pairs of independent noisy acquisitions of the same field of view.

## Key Features

- **Carrier-aware architecture** — automatic sideband detection and mask generation inject the holographic prior directly into the network.
- **Hybrid spatial–spectral processing** — image-domain convolutional blocks operate alongside Fourier-domain modules.
- **Noise2Noise training** — learns from noisy pairs alone, removing the need for clean references.
- **Comprehensive loss library** — L1, L2, Poisson NLL, sideband, SSIM, and phase losses, individually or in combination.
- **Rich training diagnostics** — loss curves, FFT evolution, and reconstruction previews logged throughout training.
- **Multi-dose-rate training** — a single model trains across several dose rates and exposure settings.

## Repository Structure

```
HoloDenoiser/
├── Train_model.py                 # Main training entry point
├── callbacks.py                   # Training callbacks: metric logging, early stopping, visualization hooks
├── visualize.py                   # Plotting and visualization utilities
├── requirements.txt               # Python dependencies
├── Data_load/
│   └── data_generator_tif.py      # TIFF data loader for Noise2Noise training
├── Loss_funtion/
│   └── losses.py                  # Loss configuration and custom loss functions
└── Model/
    ├── Model.py                   # HoloDenoiser model assembly
    └── Components.py              # Model layers, frequency-domain modules, sideband utilities
```

| Module | Purpose |
| --- | --- |
| `Data_load/` | Data reader for TIFF-format holograms, arranged into Noise2Noise pairs |
| `Loss_funtion/` | Implementations of L1, L2, Poisson NLL, sideband, SSIM, and phase losses |
| `Model/` | Network definition, including carrier-prior detection and sideband masking |
| `visualize.py` | Records and visualizes the training process, including loss history and FFT evolution |
| `Train_model.py` | Training driver and command-line interface |

## Installation

Create a Python environment and install the dependencies:

```bash
git clone https://github.com/YLLY-6/HoloDenoiser.git
cd HoloDenoiser
pip install -r requirements.txt
```

The tested dependency set is pinned in `requirements.txt`. The principal deep-learning dependencies are **TensorFlow 2.16.1** and **Keras 3.7.0**. A CUDA-capable GPU is strongly recommended.

## Usage

Basic training command:

```bash
python Train_model.py \
  --train_data_multi "/path/to/Data/Vacuum{}_dr{}/{}" \
  --val_data_multi   "/path/to/Data/Vacuum{}_dr{}/{}" \
  --rates 0.2 \
  --doserates 10 20 30 \
  --epoch 120 \
  --batch_size 30 \
  --model HoloDenoiser
```

### Arguments

| Argument | Description |
| --- | --- |
| `--train_data_multi` | Path template for the training set; the `{}` placeholders are filled with the acquisition parameters below |
| `--val_data_multi` | Path template for the validation set, using the same convention |
| `--rates` | Sampling rate applied when constructing the training pairs |
| `--doserates` | Dose rates to include in training; several values may be given to train one model across conditions |
| `--epoch` | Number of training epochs |
| `--batch_size` | Mini-batch size |
| `--model` | Model architecture to instantiate |

## Model Components

HoloDenoiser couples spatial image-domain processing with frequency-domain hologram priors. Its principal components are:

- **Automatic sideband detection** — locates the interference carrier in the Fourier domain without manual intervention
- **Sideband mask generation** — builds the corresponding spectral masks used downstream
- **Fourier-domain processing blocks** — operate directly on the spectral representation of the hologram
- **Anti-aliased downsampling and upsampling** — preserve carrier fidelity across scales
- **Cross-attention skip fusion** — merges encoder and decoder features adaptively
- **Frequency-aware output fusion** — recombines spatial and spectral predictions
- **Optional per-image intensity scaling** — accommodates varying exposure conditions

## Dataset

The experimental data are archived on Zenodo:

**https://doi.org/10.5281/zenodo.22226803**

The release contains electron holography data from vacuum regions and from a semiconductor **GaAs p–n junction** sample. The vacuum data span a range of exposure times at dose rates of 10 and 20, acquired in both **Counting** and **Linear** camera modes. Region-of-interest extractions are provided alongside the raw acquisitions.

| File | Contents |
| --- | --- |
| `Extracted.zip` | Region-of-interest extracted data |
| `GaAs.7z` | GaAs p–n junction holograms |
| `VacuumCounting-dose10-exposure control.zip` | Vacuum, Counting mode, dose rate 10 |
| `VacuumCounting-dose20-exposure control.zip` | Vacuum, Counting mode, dose rate 20 |
| `VacuumLinear-dose10-exposure control.zip` | Vacuum, Linear mode, dose rate 10 |
| `VacuumLinear-dose20-exposure control.zip` | Vacuum, Linear mode, dose rate 20 |

> **Simulated data.** The simulation protocol and the accompanying methodology are described in full in the paper and its supporting information; no worked example is reproduced here.

## Citation

If you find this work useful, please cite:

> Y. Luo, L. Wang, Z. Yu, et al. "Deep-Learning-Based Denoising for Improved Phase Precision in Electron Holography of Electromagnetic Fields in Nanoscale Materials." *Advanced Science* (2026): e77380. https://doi.org/10.1002/advs.77380

```bibtex
@article{luo2026holodenoiser,
  title   = {Deep-Learning-Based Denoising for Improved Phase Precision in Electron
             Holography of Electromagnetic Fields in Nanoscale Materials},
  author  = {Luo, Y. and Wang, L. and Yu, Z. and others},
  journal = {Advanced Science},
  year    = {2026},
  pages   = {e77380},
  doi     = {10.1002/advs.77380}
}
```

## Contact

Questions, bug reports, and feature requests are welcome through the [issue tracker](https://github.com/YLLY-6/HoloDenoiser/issues).

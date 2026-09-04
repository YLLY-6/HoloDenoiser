"""
Visualization module - hologram denoising
"""


import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


# Display helpers
def normalize_for_display(image):
    image = np.asarray(image, dtype=np.float32)
    lo, hi = np.percentile(image, [1, 99])
    if hi <= lo:
        lo, hi = float(np.min(image)), float(np.max(image))
    if hi <= lo:
        return np.zeros_like(image, dtype=np.float32)
    return np.clip((image - lo) / (hi - lo), 0.0, 1.0)

def display_limits(image):
    image = np.asarray(image, dtype=np.float32)
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(finite, [1, 99])
    if hi <= lo:
        lo, hi = float(np.min(finite)), float(np.max(finite))
    if hi <= lo:
        lo -= 0.5
        hi += 0.5
    return float(lo), float(hi)

def imshow_with_colorbar(fig, ax, image, cmap='gray'):
    vmin, vmax = display_limits(image)
    im = ax.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.025)
    cbar.ax.tick_params(labelsize=7)
    return im

def log_fft_magnitude(image_2d):
    fft = np.fft.fftshift(np.fft.fft2(image_2d))
    return np.log1p(np.abs(fft)).astype(np.float32)


def plot_sample_grid(noisy_images, denoised_images, titles, suptitle, save_path):
    """Save a 4xN comparison grid: noisy, denoised, noisy FFT, and denoised FFT."""
    n = len(noisy_images)
    fig, axes = plt.subplots(4, n, figsize=(4.0 * n, 13.6))
    if n == 1:
        axes = np.array(axes).reshape(4, 1)

    for col, (noisy, denoised, title) in enumerate(zip(noisy_images, denoised_images, titles)):
        imshow_with_colorbar(fig, axes[0, col], noisy, cmap='gray')
        axes[0, col].set_title(title, fontsize=10)
        axes[0, col].set_ylabel('Noisy' if col == 0 else '')
        axes[0, col].set_xticks([])
        axes[0, col].set_yticks([])

        imshow_with_colorbar(fig, axes[1, col], denoised, cmap='gray')
        axes[1, col].set_ylabel('Denoised' if col == 0 else '')
        axes[1, col].set_xticks([])
        axes[1, col].set_yticks([])

        imshow_with_colorbar(fig, axes[2, col], log_fft_magnitude(noisy), cmap='magma')
        axes[2, col].set_ylabel('Noisy FFT' if col == 0 else '')
        axes[2, col].set_xticks([])
        axes[2, col].set_yticks([])

        imshow_with_colorbar(fig, axes[3, col], log_fft_magnitude(denoised), cmap='magma')
        axes[3, col].set_ylabel('Denoised FFT' if col == 0 else '')
        axes[3, col].set_xticks([])
        axes[3, col].set_yticks([])

    fig.suptitle(suptitle, fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return save_path
# Physics-prior component grid (sideband masks, etc.)
def plot_prior_components(rows, stage_num, save_path):
    """Save an Nx6 prior visualization: Noisy / FFT / sideband mask / conjugate mask / merged mask / mask overlay on FFT.
    """
    col_titles = [
        'Noisy',
        'FFT log magnitude',
        'Sideband mask',
        'Conjugate mask',
        'Combined mask',
        'Combined on FFT',
    ]
    fig, axes = plt.subplots(len(rows), len(col_titles),
                             figsize=(3.2 * len(col_titles), 3.0 * len(rows)))
    if len(rows) == 1:
        axes = np.array(axes).reshape(1, len(col_titles))

    for row_idx, item in enumerate(rows):
        meta = item['metadata'] if isinstance(item['metadata'], dict) else {}
        dose = meta.get('doserate', 'NA')
        rate = meta.get('rate', 'NA')
        peak_y, peak_x = item['peak_position']
        row_label = (
            f"dr={dose}, r={rate}\n"
            f"conf={item['confidence']:.2f}, rad={item['radius']:.1f}\n"
            f"peak=({peak_y:.1f},{peak_x:.1f})"
        )

        images = [
            (item['noisy'], 'gray'),
            (item['fft_log'], 'magma'),
            (item['sideband_mask'], 'viridis'),
            (item['conjugate_mask'], 'viridis'),
            (item['combined_mask'], 'viridis'),
            (item['fft_log'], 'gray'),
        ]

        for col_idx, (image, cmap) in enumerate(images):
            ax = axes[row_idx, col_idx]
            ax.imshow(normalize_for_display(image), cmap=cmap)
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=10)
            if col_idx == 0:
                ax.set_ylabel(row_label, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])

        h, w = item['fft_log'].shape[:2]
        sb_y = peak_y + h / 2.0
        sb_x = peak_x + w / 2.0
        conj_y = -peak_y + h / 2.0
        conj_x = -peak_x + w / 2.0
        for col_idx in [1, 2, 4, 5]:
            axes[row_idx, col_idx].scatter(sb_x, sb_y, marker='x', s=42, c='red', linewidths=1.4)
        for col_idx in [1, 3, 4, 5]:
            axes[row_idx, col_idx].scatter(conj_x, conj_y, marker='x', s=42, c='cyan', linewidths=1.4)

        axes[row_idx, 5].imshow(
            normalize_for_display(item['combined_mask']),
            cmap='jet',
            alpha=0.45)

    fig.suptitle(f'Physics Priors - Stage {stage_num}', fontsize=14)
    fig.tight_layout()
    fig.suptitle(f'Physics Priors - Stage {stage_num}', fontsize=14)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return save_path


# Loss curves
def plot_raw_losses(history, components, save_path):
    """
    Plot each loss term and the total loss by epoch.
    """
    epochs = history['epoch']
    stages = history['stage']
    n_comp = len(components)
    if n_comp == 0 or not epochs:
        return None

    # Compute stage-boundary positions
    stage_boundaries = []
    for i in range(1, len(stages)):
        if stages[i] != stages[i - 1]:
            stage_boundaries.append(epochs[i])

    # Compute loss-mode switch positions
    loss_modes = history.get('loss_mode', [])
    mode_boundaries = []
    for i in range(1, len(loss_modes)):
        if loss_modes[i] != loss_modes[i - 1]:
            mode_boundaries.append((epochs[i], str(loss_modes[i])))

    n_comp_rows = (n_comp + 1) // 2
    n_rows = n_comp_rows + 1
    fig = plt.figure(figsize=(14, 4 * n_rows))
    gs = fig.add_gridspec(n_rows, 2, hspace=0.35, wspace=0.3)

    def plot_one(ax, data, color, title, marker='o'):
        ax.plot(epochs, data, marker=marker, linewidth=2, color=color,
                markersize=4, markerfacecolor='white', markeredgewidth=1.5)
        for xb in stage_boundaries:
            ax.axvline(x=xb, color='gray', linestyle='--', alpha=0.5, linewidth=0.8)
        # loss-mode switch line
        for xb, mode in mode_boundaries:
            ax.axvline(x=xb, color='red', linestyle=':', alpha=0.7, linewidth=1.2)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel('Global Epoch', fontsize=10)
        ax.set_ylabel('Raw Loss', fontsize=10)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))

    for i, (raw_key, _, color, title, marker) in enumerate(components):
        row, col = divmod(i, 2)
        ax = fig.add_subplot(gs[row, col])
        plot_one(ax, history[raw_key], color, f'{title} (Raw)', marker)

    # Total
    ax_total = fig.add_subplot(gs[n_rows - 1, :])
    ax_total.plot(epochs, history['total'], marker='o', linewidth=3,
                  color='#2C3E50', markersize=5, markerfacecolor='white',
                  markeredgewidth=2, alpha=0.9)
    for xb in stage_boundaries:
        ax_total.axvline(x=xb, color='gray', linestyle='--', alpha=0.5, linewidth=0.8)
    for xb, mode in mode_boundaries:
        ax_total.axvline(x=xb, color='red', linestyle=':', alpha=0.7, linewidth=1.2)
        ax_total.text(xb, ax_total.get_ylim()[1] * 0.85 if ax_total.get_ylim()[1] > 0 else 0.5,
                      f'switch {mode}', fontsize=8, color='red', rotation=90, va='top')

    ax_total.set_title('Total Loss (all stages)', fontsize=14, fontweight='bold')
    ax_total.set_xlabel('Global Epoch', fontsize=11)
    ax_total.set_ylabel('Loss', fontsize=11)
    ax_total.grid(True, alpha=0.3, linestyle='--')
    ax_total.fill_between(epochs, history['total'], alpha=0.15, color='#2C3E50')

    unique_stages = sorted(set(stages))
    for s in unique_stages:
        stage_epochs = [e for e, st in zip(epochs, stages) if st == s]
        if stage_epochs:
            mid = (min(stage_epochs) + max(stage_epochs)) / 2
            ax_total.text(mid, ax_total.get_ylim()[1] * 0.95,
                          f'Stage {int(s)}', ha='center', fontsize=9,
                          color='gray', fontstyle='italic')

    fig.suptitle('Loss Components (all stages)', fontsize=16, fontweight='bold', y=0.98)
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()
    return save_path
__all__ = [
    'normalize_for_display', 'display_limits', 'imshow_with_colorbar',
    'log_fft_magnitude', 'plot_sample_grid',
    'plot_prior_components', 'plot_raw_losses',
]

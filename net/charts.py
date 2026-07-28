from __future__ import annotations

import base64
import io

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

SURFACE = '#faf8f3'
INK = '#24222b'
MUTED = '#8b8794'
GRID = '#e6e1d5'
FUCHSIA = '#c026d3'
FUCHSIA_SOFT = '#ecc4f2'
TEAL = '#0d9488'
ROSE = '#e11d48'

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 11,
    'axes.edgecolor': '#cfc9ba', 'axes.linewidth': 0.9,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.9,
    'text.color': INK, 'axes.labelcolor': INK,
    'xtick.color': MUTED, 'ytick.color': MUTED,
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'svg.fonttype': 'none',
})

_FUCHSIA_MAP = LinearSegmentedColormap.from_list('fuchsia', ['#faf8f3', FUCHSIA])


def _b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor=SURFACE)
    plt.close(fig)
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()


def _clean(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.set_axisbelow(True)


def loss_curve(results) -> str:
    h = results['history']
    ep = [d['epoch'] for d in h]
    tl = [d['train_loss'] for d in h]
    vl = [d['val_loss'] for d in h]
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    ax.plot(ep, tl, color=FUCHSIA, lw=2.2, marker='o', ms=4, label='train loss')
    ax.plot(ep, vl, color=TEAL, lw=2.2, marker='s', ms=4, label='val loss')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Cross-entropy loss')
    ax.set_xticks(ep)
    ax.legend(frameon=False, loc='upper right', fontsize=10)
    _clean(ax)
    return _b64(fig)


def acc_curve(results) -> str:
    h = results['history']
    ep = [d['epoch'] for d in h]
    va = [d['val_acc'] * 100 for d in h]
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    ax.plot(ep, va, color=FUCHSIA, lw=2.4, marker='o', ms=4, label='val accuracy')
    ax.axhline(results['test_acc'] * 100, color=TEAL, lw=1.4, ls='--',
               label=f"test {results['test_acc']*100:.2f}%")
    ax.set_xlabel('Epoch'); ax.set_ylabel('Accuracy (%)')
    ax.set_xticks(ep)
    ax.legend(frameon=False, loc='lower right', fontsize=10)
    _clean(ax)
    return _b64(fig)


def confusion(results) -> str:
    cm = np.array(results['confusion'])
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    ax.imshow(cm, cmap=_FUCHSIA_MAP, aspect='equal')
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xlabel('Predicted digit'); ax.set_ylabel('True digit')
    thresh = cm.max() * 0.55
    for i in range(10):
        for j in range(10):
            v = cm[i, j]
            if v:
                ax.text(j, i, str(v), ha='center', va='center', fontsize=7.5,
                        color='#fff' if v > thresh else INK)
    ax.grid(False)
    ax.set_title('Confusion matrix (10k test)', fontsize=12, color=INK, pad=10)
    return _b64(fig)


def per_digit(results) -> str:
    acc = [a * 100 for a in results['per_digit_acc']]
    worst = results['worst_digit']
    colors = [ROSE if i == worst else FUCHSIA for i in range(10)]
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    ax.bar(range(10), acc, color=colors, width=0.66, zorder=2)
    for i, a in enumerate(acc):
        ax.text(i, a + 0.15, f'{a:.1f}', ha='center', fontsize=8.5, color=INK)
    ax.set_xticks(range(10)); ax.set_xlabel('Digit'); ax.set_ylabel('Accuracy (%)')
    ax.set_ylim(min(acc) - 2, 100.5)
    ax.grid(axis='x', visible=False)
    _clean(ax)
    return _b64(fig)


def _digit_grid(xs, trues, preds, cols, title, mark_wrong):
    n = len(xs)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.05, rows * 1.2))
    axes = np.array(axes).reshape(-1)
    for k, ax in enumerate(axes):
        ax.axis('off')
        if k < n:
            ax.imshow(xs[k].reshape(28, 28), cmap='gray_r')
            ok = trues[k] == preds[k]
            color = TEAL if ok else ROSE
            label = f'{preds[k]}' if not mark_wrong else f'{preds[k]}≠{trues[k]}'
            ax.set_title(label, fontsize=10, color=color, pad=2,
                         fontweight='bold' if mark_wrong else 'normal')
    fig.suptitle(title, fontsize=12, color=INK, y=1.02)
    fig.patch.set_facecolor(SURFACE)
    return _b64(fig)


def predictions_grid(samples) -> str:
    return _digit_grid(samples['correct_x'], samples['correct_y'], samples['correct_p'],
                       8, 'Correct predictions (green = model output)', False)


def misclassified_grid(samples) -> str:
    return _digit_grid(samples['wrong_x'], samples['wrong_y'], samples['wrong_p'],
                       6, 'Every misclassification the model still makes (pred ≠ true)', True)


def training_charts(results) -> dict:
    return {'loss': loss_curve(results), 'acc': acc_curve(results),
            'confusion': confusion(results), 'per_digit': per_digit(results)}

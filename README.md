# Day 21 · MNIST Digit Classifier (PyTorch) 📊

**PyTorch fundamentals — tensors, autograd & the training loop.** Phase 3 opens
with deep learning from first principles: a 3-layer MLP built in **pure PyTorch**
(no Keras, no fastai), trained on **MNIST** with a hand-written training loop. The
point isn't the accuracy — it's the *mechanics*: tensors, `autograd`, `nn.Module`,
a `DataLoader`, and the five-line loop that powers every neural network. Wrapped
in a **multi-page app** ("Synapse") with a live draw-a-digit canvas.

> Phase 3 · Advanced — the day backprop stops being scary calculus and becomes
> `loss.backward()`.

## What this project demonstrates (the Day 21 checklist)

| Concept | Where to look |
|---------|---------------|
| `torch.Tensor` — dtype, device, `from_numpy` | [`net/ml.py`](net/ml.py) |
| Autograd — `.backward()`, `.grad` (tested) | `net/ml.py`, [`net/tests.py`](net/tests.py) |
| `nn.Module` — `__init__`, `forward`, `parameters` | `net/ml.py` (`MLP`) |
| `nn.Linear`, `nn.ReLU`, `nn.Dropout` | `net/ml.py` |
| `nn.CrossEntropyLoss` | `net/ml.py` |
| `torch.optim.Adam` — `zero_grad()`, `step()` | `net/ml.py` |
| `TensorDataset`, `DataLoader` — batch_size, shuffle | `net/ml.py` |
| The training loop — forward · loss · backward · step | `net/ml.py` (`train_and_evaluate`) |
| `torch.save` / `torch.load` — best checkpoint | `net/ml.py` |

## The result (`torch.manual_seed(42)`, CPU)

A 3-layer MLP **784 → 256 → 128 → 10** (ReLU + Dropout 0.2), **235,146
parameters**, trained 12 epochs with Adam (lr 1e-3), CrossEntropyLoss, batches of
128 over 55,000 images:

| Metric | Value |
|--------|-------|
| Best validation accuracy (checkpoint) | **98.28%** |
| **Test accuracy** (10,000 unseen digits) | **98.01%** |
| Errors | 199 / 10,000 |
| Hardest digit | 8 (96.4% recall) |

## Three lessons the code encodes

1. **Backprop is five lines.** `zero_grad → forward → loss → backward → step`.
   `.backward()` walks the computation graph and fills `.grad` on all 235,146
   parameters automatically — no manual calculus. That loop *is* deep learning.
2. **Dropout closes the overfitting gap.** Without it, train loss fell to ~0.012
   while val loss climbed to ~0.09 — memorising. Adding `nn.Dropout(0.2)` shrank
   the gap and pushed test accuracy from 97.9% to 98.0%.
3. **The mistakes are the interesting part.** The misclassified grid shows the
   199 remaining errors are genuinely ambiguous (a 4 that looks like a 9, a
   hastily-closed 7). A plain MLP flattens the 2-D image and loses all spatial
   structure — which is exactly the gap convolutions (Day 22) fill.

## Pages & endpoint

| URL | Page |
|-----|------|
| `/` | Overview — the five-line loop + the result |
| `/architecture/` | The `nn.Module`, layer-by-layer parameter counts, the forward pass |
| `/training/` | Loss & accuracy curves, confusion matrix, per-digit accuracy, sample + misclassified galleries |
| `/playground/` | **Draw a digit** on a canvas → live softmax prediction |
| `POST /api/predict/` | JSON `{"pixels": [...784 floats 0-1...]}` → prediction + probabilities |

The playground canvas preprocesses like real MNIST — crop to the ink's bounding
box, scale to 20px, and centre by centre-of-mass — so hand-drawn digits actually
match the training distribution.

## The front end — "Synapse" (multi-page, new nav)

The big change from Day 20: a **dark left sidebar** rail (instead of a top bar)
against a warm light canvas. The theme is a flat **"neural sketch-lab"** — charcoal
sidebar + cream content, a **fuchsia** accent, teal = correct / rose = wrong,
geometric display + mono numerals, and **segmented "LED" probability bars** on the
playground (a genuinely new bar style). **No gradients, no glow.**

## Run it

```bash
cd Day_21_MNIST_Digit_Classifier

python -m venv venv
venv\Scripts\activate            # Windows
pip install -r requirements.txt  # Django + torch + scikit-learn + pandas + matplotlib

python manage.py migrate
python manage.py train           # downloads MNIST (once) + trains 12 epochs
python manage.py runserver
```

- Portal → <http://127.0.0.1:8000/> · Playground → <http://127.0.0.1:8000/playground/>
- CPU is fine — training the whole thing takes a couple of minutes.

### Tests

```bash
python manage.py test
```

6 tests exercise the model on tiny random tensors — forward shape, the exact
parameter count (235,146), that autograd populates every `.grad`, that one
optimizer step reduces the loss, plus the pages and endpoint — all **without**
downloading MNIST or training (that heavy path is `manage.py train`).

## Project layout

```
config/               Django project — settings, urls
net/
  ml.py               the MLP (nn.Module), MNIST loader, training loop,
                      torch.save checkpoint, predict_pixels()
  charts.py           flat matplotlib figures (loss/acc/confusion/per-digit/galleries)
  views.py            4 page views + /api/predict/ (draw-a-digit)
  tests.py            6 offline unit + page tests
  templates/net/      base (sidebar) + overview/architecture/training/playground
  static/net/         app.css (Synapse theme) · app.js (canvas + preprocessing)
  management/commands/train.py
artifacts/            model.pt + results.json + samples.npz  (created by `train`)
```

---
*Part of the [50-Day Django × Data Science Roadmap](../roadmap.html) · Day 21 —
PyTorch Fundamentals: Tensors, Autograd & the Training Loop.*

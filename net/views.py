import json

import numpy as np
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt, ensure_csrf_cookie
from django.views.decorators.http import require_POST

from . import charts, ml

_CACHE = {'mtime': None, 'charts': None}

NAV = [
    ('overview', 'Overview', '/', 'M3 12l9-9 9 9M5 10v10h14V10'),
    ('architecture', 'Architecture', '/architecture/', 'M4 6h16M4 12h16M4 18h16'),
    ('training', 'Training', '/training/', 'M4 19V5m5 14V9m5 10V4m5 15v-7'),
    ('playground', 'Playground', '/playground/', 'M4 4h16v16H4zM8 8l8 8M16 8l-8 8'),
]


def _charts():
    mtime = ml.RESULTS_PATH.stat().st_mtime if ml.RESULTS_PATH.exists() else 0
    if _CACHE['mtime'] != mtime:
        results = ml.load_results()
        bundle = dict(charts.training_charts(results))
        if ml.SAMPLES_PATH.exists():
            s = np.load(ml.SAMPLES_PATH)
            bundle['predictions'] = charts.predictions_grid(s)
            bundle['misclassified'] = charts.misclassified_grid(s)
        _CACHE['charts'] = bundle
        _CACHE['mtime'] = mtime
    return _CACHE['charts']


def _ctx(active):
    return {'nav': NAV, 'active': active, 'trained': ml.is_ready(),
            'results': ml.load_results()}


def overview(request):
    return render(request, 'net/overview.html', _ctx('overview'))


def architecture(request):
    ctx = _ctx('architecture')
    if ctx['results']:
        arch = ctx['results']['arch']
        # Per-layer parameter counts: (in+1)*out for a Linear layer.
        layers = []
        for i in range(len(arch) - 1):
            fin, fout = arch[i], arch[i + 1]
            layers.append({'idx': i + 1, 'fin': fin, 'fout': fout,
                           'params': (fin + 1) * fout,
                           'act': 'ReLU' if i < len(arch) - 2 else '— (logits)'})
        ctx['layers'] = layers
    return render(request, 'net/architecture.html', ctx)


def training(request):
    ctx = _ctx('training')
    if ctx['results']:
        ctx['charts'] = _charts()
        ctx['final_loss'] = ctx['results']['history'][-1]['train_loss']
    return render(request, 'net/training.html', ctx)


@ensure_csrf_cookie
def playground(request):
    return render(request, 'net/playground.html', _ctx('playground'))


@csrf_exempt  # stateless inference
@require_POST
def predict_api(request):
    if not ml.is_ready():
        return JsonResponse({'error': 'Model not trained. Run: python manage.py train'}, status=503)
    try:
        payload = json.loads(request.body or '{}')
        pixels = payload['pixels']
        if not isinstance(pixels, list) or len(pixels) != 784:
            raise ValueError('pixels must be a list of 784 values')
    except (ValueError, KeyError, TypeError) as exc:
        return JsonResponse({'error': f'Bad request ({exc}).'}, status=400)
    return JsonResponse(ml.predict_pixels(pixels))

import numpy as np
import torch
from django.test import TestCase

from . import ml


class ModelTests(TestCase):
    def test_forward_shape(self):
        model = ml.MLP()
        out = model(torch.randn(4, 784))
        self.assertEqual(tuple(out.shape), (4, 10))

    def test_param_count(self):
        # (784+1)*256 + (256+1)*128 + (128+1)*10 = 235,146
        self.assertEqual(ml.MLP().n_params(), 235146)

    def test_autograd_flows(self):
        model = ml.MLP()
        x = torch.randn(8, 784)
        y = torch.randint(0, 10, (8,))
        loss = torch.nn.CrossEntropyLoss()(model(x), y)
        loss.backward()
        # Every parameter should have received a gradient.
        self.assertTrue(all(p.grad is not None for p in model.parameters()))

    def test_one_train_step_reduces_loss(self):
        torch.manual_seed(0)
        model = ml.MLP()
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        x = torch.randn(32, 784); y = torch.randint(0, 10, (32,))
        crit = torch.nn.CrossEntropyLoss()
        l0 = crit(model(x), y).item()
        for _ in range(5):
            opt.zero_grad(); loss = crit(model(x), y); loss.backward(); opt.step()
        self.assertLess(crit(model(x), y).item(), l0)


class PageEndpointTests(TestCase):
    def test_pages_render_untrained(self):
        for url in ('/', '/architecture/', '/training/', '/playground/'):
            self.assertEqual(self.client.get(url).status_code, 200, url)

    def test_predict_rejects_bad_payload(self):
        res = self.client.post('/api/predict/', {'pixels': [0.1, 0.2]},
                               content_type='application/json')
        self.assertIn(res.status_code, (400, 503))

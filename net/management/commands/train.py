"""Train the MNIST MLP in PyTorch and persist the checkpoint + results.

Run: `python manage.py train`
Downloads MNIST via OpenML on first run (cached), trains the full loop, and
writes artifacts/model.pt + results.json + samples.npz.
"""
from django.core.management.base import BaseCommand

from net import ml


class Command(BaseCommand):
    help = 'Train the PyTorch MNIST MLP and save the checkpoint.'

    def handle(self, *args, **options):
        self.stdout.write(f'Device: {ml.DEVICE}  ·  downloading + training '
                          f'({ml.EPOCHS} epochs)...\n')

        def progress(epoch, total, tl, vl, va):
            self.stdout.write(
                f'  epoch {epoch:2d}/{total}  ·  train_loss {tl:.4f}  ·  '
                f'val_loss {vl:.4f}  ·  val_acc {va*100:.2f}%')

        r = ml.train_and_evaluate(progress=progress)
        self.stdout.write(self.style.SUCCESS(
            f"\n  arch {r['arch']}  ·  {r['n_params']:,} params  ·  "
            f"best val {r['best_val_acc']*100:.2f}%"))
        self.stdout.write(self.style.SUCCESS(
            f"  TEST ACCURACY {r['test_acc']*100:.2f}%  "
            f"({r['n_misclassified']} / {r['n_test']:,} wrong)  ·  "
            f"worst digit: {r['worst_digit']}"))

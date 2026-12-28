"""Fit a small browser crop proposer using the compact patient partition."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def fit(data, output, epochs, threads):
    torch.manual_seed(42)
    torch.set_num_threads(threads)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    manifest = (data / 'manifest.csv').read_bytes()
    fingerprint = hashlib.sha256(manifest).hexdigest()
    classifier_export = json.loads((output / 'models.json').read_text(encoding='utf-8'))
    if fingerprint != classifier_export['manifestSha256']:
        raise ValueError('Use the prepared data and split from the compact comparison.')
    rows = list(csv.DictReader(manifest.decode().splitlines()))
    patients = {split: {row['patient_id'] for row in rows if row['split'] == split}
                for split in ('train', 'val', 'test')}
    if sum(map(len, patients.values())) != len(set.union(*patients.values())) or not all(patients.values()):
        raise ValueError('Training, validation and test patients must be disjoint.')

    full = np.load(data / 'full.npy', mmap_mode='r')
    masks = np.load(data / 'masks.npy', mmap_mode='r')

    def split_data(split):
        ids = [int(row['index']) for row in rows if row['split'] == split]
        inputs = torch.from_numpy(full[ids]).float().unsqueeze(1).div_(255).to(device)
        targets = torch.from_numpy(masks[ids] > 0).unsqueeze(1).float()
        return inputs, F.max_pool2d(targets, 4).to(device)

    train_x, train_y = split_data('train')
    val_x, val_y = split_data('val')
    channels = (1, 8, 12, 16, 24, 24, 16, 1)
    layers = []
    for index, (in_channels, out_channels) in enumerate(zip(channels, channels[1:])):
        kernel = 5 if index == 0 else 1 if out_channels == 1 else 3
        layers.append(nn.Conv2d(in_channels, out_channels, kernel, stride=2 if index < 2 else 1, padding=kernel // 2))
        if out_channels != 1:
            layers.append(nn.ReLU())
    model = nn.Sequential(*layers).to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    positive_weight = torch.tensor(4.0, device=device)
    best_score = -1.0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in torch.randperm(len(train_x), device=device).split(32):
            images, target = train_x[batch], train_y[batch]
            flips = torch.rand(len(batch), device=device) < 0.5
            images[flips] = images[flips].flip(-1)
            target[flips] = target[flips].flip(-1)
            logits = model(images.contiguous(memory_format=torch.channels_last))
            prob = logits.sigmoid()
            dice = (2 * (prob * target).sum((1, 2, 3)) + 1) / ((prob + target).sum((1, 2, 3)) + 1)
            loss = F.binary_cross_entropy_with_logits(logits, target, pos_weight=positive_weight) + 1 - dice.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            probabilities = torch.cat([model(part).sigmoid() for part in val_x.split(32)])
            scores = []
            for cutoff in (0.35, 0.45, 0.55, 0.65):
                selected = probabilities >= cutoff
                overlap = (selected * val_y).sum((1, 2, 3))
                scores.append((float((2 * overlap / (selected + val_y).sum((1, 2, 3))).mean()), cutoff))
        score, cutoff = max(scores)
        history.append({'epoch': epoch, 'validationDice': round(score, 6), 'threshold': cutoff})
        print(f'{epoch}/{epochs} validation Dice {score:.4f} at {cutoff:.2f}', flush=True)
        if score > best_score:
            best_score = score
            best_epoch, threshold = epoch, cutoff
            best = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}

    model.load_state_dict(best)
    values, exported = [], []
    for layer in model:
        if not isinstance(layer, nn.Conv2d):
            continue
        params = {'op': 'conv', 'in': layer.in_channels, 'out': layer.out_channels, 'groups': 1,
                  'kernel': layer.kernel_size[0], 'stride': layer.stride[0], 'pad': layer.padding[0],
                  'activation': 'ReLU' if layer.out_channels > 1 else None, 'w': len(values)}
        values.extend(layer.weight.detach().cpu().flatten().tolist())
        params['b'] = len(values)
        values.extend(layer.bias.detach().cpu().tolist())
        exported.append(params)
    weights = np.asarray(values, dtype='<f4').tobytes()
    metadata = {'id': 'localizer', 'mean': [0], 'std': [1], 'floats': len(values), 'layers': exported,
                'weightsSha256': hashlib.sha256(weights).hexdigest(), 'threshold': threshold,
                'manifestSha256': fingerprint, 'bestEpoch': best_epoch,
                'patients': {split: len(ids) for split, ids in patients.items()}, 'history': history}
    (output / 'localizer.bin').write_bytes(weights)
    (output / 'localizer.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1] / 'public/engine')
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--threads', type=int, default=6)
    args = parser.parse_args()
    fit(args.data, args.output, args.epochs, args.threads)

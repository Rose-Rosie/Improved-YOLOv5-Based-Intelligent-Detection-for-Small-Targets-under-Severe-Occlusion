#!/usr/bin/env python3
"""Compute SAK-means anchors for a YOLO dataset.

SAK-means here is a K-medoids-style anchor clustering method: each cluster
center is an actual bbox width/height sample, not the arithmetic mean.
"""

import argparse
import random
from pathlib import Path

import numpy as np
import yaml


def load_wh(data_yaml, img_size):
    data_yaml = Path(data_yaml)
    with open(data_yaml, errors='ignore') as f:
        data = yaml.safe_load(f)

    root = Path(data.get('path', data_yaml.parent))
    if not root.is_absolute():
        root = Path.cwd() / root

    train = Path(data['train'])
    image_dir = train if train.is_absolute() else root / train
    parts = ['labels' if p == 'images' else p for p in image_dir.parts]
    label_dir = Path(*parts)
    labels = sorted(label_dir.glob('*.txt'))

    wh = []
    for label_file in labels:
        for line in label_file.read_text().splitlines():
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 5:
                continue
            _, _, _, w, h = map(float, parts)
            wh.append([w * img_size, h * img_size])

    wh = np.array(wh, dtype=np.float32)
    wh = wh[(wh >= 2.0).any(1)]
    if len(wh) == 0:
        raise RuntimeError(f'No valid labels found in {label_dir}')
    return wh


def ratio_similarity(points, centers):
    r = points[:, None, :] / centers[None, :, :]
    return np.minimum(r, 1 / r).min(2)


def distance(points, centers):
    return 1.0 - ratio_similarity(points, centers)


def init_medoids(points, n, seed):
    rng = np.random.default_rng(seed)
    medoids = [int(rng.integers(len(points)))]
    while len(medoids) < n:
        d = distance(points, points[medoids]).min(1)
        prob = d ** 2
        prob_sum = prob.sum()
        if prob_sum == 0:
            candidates = [i for i in range(len(points)) if i not in medoids]
            medoids.append(int(rng.choice(candidates)))
        else:
            medoids.append(int(rng.choice(len(points), p=prob / prob_sum)))
    return np.array(medoids, dtype=np.int64)


def sakmeans(points, n=9, seed=0, iters=100):
    medoid_idx = init_medoids(points, n, seed)
    medoids = points[medoid_idx].copy()

    for _ in range(iters):
        labels = distance(points, medoids).argmin(1)
        new_medoids = medoids.copy()

        for c in range(n):
            cluster = points[labels == c]
            if len(cluster) == 0:
                new_medoids[c] = points[random.randrange(len(points))]
                continue
            d = distance(cluster, cluster).sum(1)
            new_medoids[c] = cluster[d.argmin()]

        if np.allclose(new_medoids, medoids):
            break
        medoids = new_medoids

    return medoids[np.argsort(medoids.prod(1))]


def anchor_metrics(wh, anchors, thr=4.0):
    sim = ratio_similarity(wh, anchors)
    best = sim.max(1)
    threshold = 1 / thr
    bpr = (best > threshold).mean()
    aat = (sim > threshold).sum(1).mean()
    fitness = (best * (best > threshold)).mean()
    return bpr, aat, fitness, best.mean()


def format_anchors(anchors):
    return ', '.join(f'{round(w)},{round(h)}' for w, h in anchors)


def print_grouped(anchors):
    grouped = anchors.reshape(3, 3, 2)
    for i, group in enumerate(grouped, 3):
        values = ', '.join(f'{round(w)},{round(h)}' for w, h in group)
        print(f'  - [{values}]  # P{i}/{"8" if i == 3 else "16" if i == 4 else "32"}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/mask.yaml')
    parser.add_argument('--img', type=int, default=640)
    parser.add_argument('--n', type=int, default=9)
    parser.add_argument('--thr', type=float, default=4.0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--iters', type=int, default=100)
    args = parser.parse_args()

    wh = load_wh(args.data, args.img)
    default = np.array([[10, 13], [16, 30], [33, 23],
                        [30, 61], [62, 45], [59, 119],
                        [116, 90], [156, 198], [373, 326]], dtype=np.float32)
    anchors = sakmeans(wh, n=args.n, seed=args.seed, iters=args.iters)

    print(f'labels: {len(wh)}')
    print(f'width range: {wh[:, 0].min():.1f}-{wh[:, 0].max():.1f}, height range: {wh[:, 1].min():.1f}-{wh[:, 1].max():.1f}')

    for name, k in [('default', default), ('sakmeans', anchors)]:
        bpr, aat, fitness, best_mean = anchor_metrics(wh, k, args.thr)
        print(f'{name}: BPR={bpr:.4f}, anchors/target={aat:.2f}, fitness={fitness:.4f}, best_mean={best_mean:.4f}')
        print(f'{name} anchors: {format_anchors(k)}')

    print('sakmeans yaml anchors:')
    print_grouped(anchors)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Train <=5KB HOG/color detectors using only 29 train and six validation frames."""
from __future__ import annotations

import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import warnings

import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.detection.common import nms, pairwise_iou
from src.detection.tiny5k_features import (
    Tiny5KFeaturesDetector, patch_features, regression_features, save_model, scan_features,
)
from src.evaluation.detection import evaluate_detection


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def load_subset(path, split, roi):
    data = json.loads(path.read_text())
    images = [i for i in data['images'] if i.get('split') == split]
    ids = {i['id'] for i in images}
    selected = {**data, 'images': images, 'annotations': [a for a in data['annotations'] if a['image_id'] in ids]}
    items = []
    for im in images:
        p = ROOT / im['file_name']
        sha = digest(p)
        if im.get('sha256') and sha != im['sha256']:
            raise RuntimeError(f'Image checksum changed: {p}')
        image = cv2.imread(str(p))
        if image is None:
            raise FileNotFoundError(p)
        ih, iw = image.shape[:2]
        x, y, w, h = roi
        x0, y0, x1, y1 = round(x * iw), round(y * ih), round((x + w) * iw), round((y + h) * ih)
        crop = image[y0:y1, x0:x1]
        boxes = []
        for ann in selected['annotations']:
            if ann['image_id'] != im['id'] or ann.get('iscrowd'):
                continue
            bx, by, bw, bh = ann['bbox']
            box = np.array([bx - x0, by - y0, bx + bw - x0, by + bh - y0], np.float32)
            box[[0, 2]] = box[[0, 2]].clip(0, crop.shape[1])
            box[[1, 3]] = box[[1, 3]].clip(0, crop.shape[0])
            if (box[2:] - box[:2]).min() <= 2:
                raise ValueError('Training or validation GT falls outside the declared ROI')
            boxes.append(box)
        items.append({'metadata': im, 'image': crop, 'boxes': np.array(boxes, np.float32).reshape(-1, 4),
                      'offset': [x0, y0, x0, y0], 'sha256': sha, 'file_name': im['file_name']})
    return items, selected


def targets(proposals, ground):
    pw = proposals[:, 2:] - proposals[:, :2]
    pc = (proposals[:, 2:] + proposals[:, :2]) / 2
    gw = ground[:, 2:] - ground[:, :2]
    gc = (ground[:, 2:] + ground[:, :2]) / 2
    return np.concatenate([(gc - pc) / pw, np.log(gw / pw)], 1).astype(np.float32)


def training_examples(items, anchors, rng):
    features, labels, regression, provenance = [], [], [], []
    for index, item in enumerate(items):
        image, ground = item['image'], item['boxes']
        positive, negative = 0, 0
        for boxes, feat, anchor_id in scan_features(image, anchors):
            clipped = boxes.copy()
            clipped[:, [0, 2]] = clipped[:, [0, 2]].clip(0, image.shape[1])
            clipped[:, [1, 3]] = clipped[:, [1, 3]].clip(0, image.shape[0])
            overlap = pairwise_iou(clipped, ground)
            best, best_id = overlap.max(1), overlap.argmax(1)
            pos = np.flatnonzero(best >= .60)
            neg = np.flatnonzero(best <= .25)
            if len(pos) > 30:
                pos = rng.choice(pos, 30, replace=False)
            if len(neg) > 45:
                neg = rng.choice(neg, 45, replace=False)
            ids = np.concatenate([pos, neg])
            features.append(feat[ids])
            labels.append(np.concatenate([np.ones(len(pos)), np.zeros(len(neg))]))
            target = np.zeros((len(ids), 4), np.float32)
            target[:len(pos)] = targets(boxes[pos], ground[best_id[pos]])
            regression.append(target)
            positive += len(pos); negative += len(neg)
        # Additional object-aligned appearances remain derived from the same
        # train originals. Their number is not an independent-image count.
        aug_patches, aug_boxes, aug_ground = [], [], []
        for box in ground:
            center, size = (box[:2] + box[2:]) / 2, box[2:] - box[:2]
            for copy in range(5):
                new_size = size * np.exp(rng.normal(0, .07, 2))
                new_center = center + rng.uniform(-.06, .06, 2) * size
                proposal = np.concatenate([new_center - new_size / 2, new_center + new_size / 2])
                matrix = np.array([[new_size[0] / 32, 0, proposal[0]], [0, new_size[1] / 64, proposal[1]]], np.float32)
                patch = cv2.warpAffine(image, matrix, (32, 64), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))
                if copy:
                    value = (patch.astype(np.float32) - 128) * rng.uniform(.85, 1.15) + 128 + rng.uniform(-12, 12)
                    value = 255 * np.power(np.clip(value, 0, 255) / 255, rng.uniform(.9, 1.1))
                    if copy == 4:
                        value = cv2.GaussianBlur(value, (3, 3), .6)
                    patch = np.clip(value, 0, 255).astype(np.uint8)
                aug_patches.append(patch); aug_boxes.append(proposal); aug_ground.append(box)
        features.append(patch_features(aug_patches))
        labels.append(np.ones(len(aug_patches)))
        regression.append(targets(np.array(aug_boxes), np.array(aug_ground)))
        positive += len(aug_patches)
        provenance.append({'image_id': item['metadata']['id'], 'file_name': item['file_name'],
                           'sha256': item['sha256'], 'positive_windows': positive, 'negative_windows': negative,
                           'augmented_positive_patches': len(aug_patches)})
        print(json.dumps({'stage': 'train_features', 'image': index + 1, 'total': len(items),
                          'positive': positive, 'negative': negative}), flush=True)
    return (np.concatenate(features).astype(np.float32), np.concatenate(labels).astype(np.int32),
            np.concatenate(regression).astype(np.float32), provenance)


def fit_classifier(full, y, color, c):
    x = full if color else full[:, :756]
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    model = LogisticRegression(C=c, class_weight='balanced', max_iter=250,
                               solver='lbfgs', random_state=20270103)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.fit(z, y)
    w = model.coef_[0] / scaler.scale_
    b = model.intercept_[0] - w @ scaler.mean_
    classifier = np.r_[w, b].astype(np.float32)
    logits = x @ classifier[:-1] + classifier[-1]
    return classifier, logits, {'iterations': model.n_iter_.tolist(), 'warnings': [str(w.message) for w in caught]}


def fit_regressor(full, logits, y, target):
    pos = y == 1
    x = regression_features(full[pos], logits[pos])
    scaler = StandardScaler().fit(x)
    ridge = Ridge(alpha=10.).fit(scaler.transform(x), target[pos])
    w = ridge.coef_ / scaler.scale_[None, :]
    b = ridge.intercept_ - w @ scaler.mean_
    return np.column_stack([w, b]).astype(np.float32)


def evaluate_candidate(path, validation, coco):
    det = Tiny5KFeaturesDetector(path, threshold=.001)
    candidates = {}
    latency = []
    for item in validation:
        start = time.perf_counter()
        p = det.proposals(item['image'], floor=.001)
        latency.append((time.perf_counter() - start) * 1000)
        if len(p):
            p[:, :4] += item['offset']
        candidates[item['metadata']['id']] = p
    results = []
    for nms_iou in (.30, .45):
        proposals = {}
        for iid, p in candidates.items():
            keep = nms(p[:, :4], p[:, 4], nms_iou, 100)
            proposals[iid] = p[keep]
        ap = evaluate_detection(coco, proposals)
        for threshold in (.05, .10, .15, .20, .25, .30, .35, .40, .50, .60, .70, .80):
            filtered = {iid: p[p[:, 4] >= threshold] for iid, p in proposals.items()}
            op = evaluate_detection(coco, filtered)
            results.append({'threshold': threshold, 'nms_iou': nms_iou,
                            'operating': {k: op[k] for k in ('tp', 'fp', 'fn', 'precision', 'recall', 'f1')},
                            'map50': ap['map50'], 'map50_95': ap['map50_95']})
    # NMS and model selection use AP; the operating threshold uses F1 and then
    # fewer false positives. All criteria are declared before validation reads.
    selected = max(results, key=lambda r: (r['map50'], r['map50_95'], r['operating']['f1'],
                                          -r['operating']['fp'], r['threshold']))
    return selected, results, latency


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tag', default='initial')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    report_dir = ROOT / 'reports/v3/features' / args.tag
    report_dir.mkdir(parents=True, exist_ok=True)
    roi = [0., .22, .96, .58]
    seed = 20270103
    protocol = {
        'date_local': '2027-01-01', 'timezone': 'Asia/Tokyo', 'seed': seed,
        'training_annotations': 'data/annotations/capping_train_reviewed.json',
        'validation_annotations': 'data/annotations/capping_manual_coco.json',
        'train_split': 'train', 'validation_split': 'validation', 'roi': roi,
        'feature_grid': ['HOG', 'HOG+BGR spatial means'], 'C_grid': [.03, .3, 3.],
        'anchor_learning': 'Three k-means centers of log(width/ROI-width,height/ROI-width) on training GT; each at scales 0.90,1.0,1.10.',
        'hog': {'window': [32, 64], 'cell': 8, 'block_cells': 2, 'bins': 9, 'stride': 4, 'dimension': 756},
        'color': {'grid': [4, 8], 'dimension': 96, 'values': 'all BGR channels, no hand-selected color threshold'},
        'regressor': '34 appearance features (coarse BGR24, mean orientation9, learned classifier logit1) plus bias; four Ridge targets; alpha10.',
        'classifier': 'LogisticRegression, balanced class weight, max_iter250; StandardScaler folded algebraically into FP32 coefficients.',
        'positive_iou': .60, 'negative_iou_max': .25,
        'sampling_per_image_anchor': {'maximum_positive': 30, 'maximum_negative': 45},
        'additional_train_patch_copies_per_box': 5,
        'nms_grid': [.30, .45], 'threshold_grid': [.05, .1, .15, .2, .25, .3, .35, .4, .5, .6, .7, .8],
        'selection': 'Validation AP50 then AP50:95 then operating F1, fewer FP, higher threshold; six classifier candidates retained.',
        'cpu_threads': 2, 'opencv_threads': 1,
        'scope': 'Adaptation to the original Capping line, not independent factory or production acceptance.',
        'test_and_fresh_images_opened': 0, 'pretrained_teacher_used': False,
        'runtime_dependencies': ['numpy', 'opencv'],
        'binary_budget_bytes': 5000,
        'binary_includes': ['all classifier weights and bias', 'all box-regression weights and biases',
                            'learned anchor shapes', 'HOG geometry', 'color geometry', 'NMS and score settings',
                            'normalization constants', 'size and numerical clipping settings'],
        'external_model_or_json_sidecar_required': False,
    }
    write_json(report_dir / 'protocol.json', protocol)
    start = time.perf_counter()
    train, train_coco = load_subset(ROOT / protocol['training_annotations'], 'train', roi)
    validation, val_coco = load_subset(ROOT / protocol['validation_annotations'], 'validation', roi)
    assert len(train) == 29 and sum(len(t['boxes']) for t in train) == 116
    assert len(validation) == 6 and len(val_coco['annotations']) == 22
    rng = np.random.default_rng(seed)
    shapes = np.concatenate([(item['boxes'][:, 2:] - item['boxes'][:, :2]) / item['image'].shape[1] for item in train])
    with threadpool_limits(limits=2):
        km = KMeans(n_clusters=3, random_state=seed, n_init=10).fit(np.log(shapes))
        centers = np.exp(km.cluster_centers_)
        centers = centers[np.argsort(centers[:, 1])]
        anchors = np.concatenate([centers * factor for factor in (.90, 1., 1.10)]).astype(np.float32)
        full, y, target, provenance = training_examples(train, anchors, rng)
        write_json(report_dir / 'training_data.json', {
            'source_images': 29, 'source_boxes': 116, 'training_rows': len(y),
            'positive_rows': int(y.sum()), 'negative_rows': int((y == 0).sum()),
            'feature_dimension': full.shape[1], 'anchors': anchors.tolist(), 'images': provenance,
            'validation_images': [{'file_name': v['file_name'], 'sha256': v['sha256']} for v in validation],
            'annotation_sha256': {p: digest(ROOT / p) for p in [protocol['training_annotations'], protocol['validation_annotations']]},
            'original_images_count_does_not_include_augmented_patches': True,
        })
        records = []
        for color in (False, True):
            for c in (.03, .3, 3.):
                name = f"features_{'hogcolor' if color else 'hog'}_c{str(c).replace('.', '')}_{args.tag}"
                tic = time.perf_counter()
                classifier, logits, fitting = fit_classifier(full, y, color, c)
                regressor = fit_regressor(full, logits, y, target)
                initial_path = ROOT / f'models/v3/{name}_preselection.bin'
                size = save_model(initial_path, anchors=anchors, classifier=classifier, regressor=regressor, color=color)
                selected, sweep, latency = evaluate_candidate(initial_path, validation, val_coco)
                path = ROOT / f'models/v3/{name}.bin'
                size = save_model(path, anchors=anchors, classifier=classifier, regressor=regressor, color=color,
                                  config={'threshold': selected['threshold'], 'nms_iou': selected['nms_iou']})
                record = {'name': name, 'color': color, 'C': c, 'model_path': str(path.relative_to(ROOT)),
                          'model_bytes': size, 'model_sha256': digest(path), 'selected': selected,
                          'validation_sweep': sweep, 'validation_proposal_latency_ms': latency,
                          'fitting': fitting, 'elapsed_seconds': time.perf_counter() - tic,
                          'scope': 'six-image same-recording validation only; former test/fresh not opened'}
                write_json(report_dir / f'{name}.json', record)
                records.append(record)
                print(json.dumps({'stage': 'candidate_complete', 'name': name, 'bytes': size,
                                  'selected': selected, 'elapsed_seconds': record['elapsed_seconds']}), flush=True)
        ranking = lambda r: (r['selected']['map50'], r['selected']['map50_95'], r['selected']['operating']['f1'], -r['model_bytes'])
        best = max(records, key=ranking)
        finalists = [max([r for r in records if r['color'] == color], key=ranking) for color in (False, True)]
    freeze = {
        'selected': best['name'], 'model_path': best['model_path'], 'model_sha256': best['model_sha256'],
        'model_bytes': best['model_bytes'], 'detector_class': 'src.detection.tiny5k_features.Tiny5KFeaturesDetector',
        'threshold': best['selected']['threshold'], 'nms_iou': best['selected']['nms_iou'],
        'roi': roi, 'selection_metrics': best['selected'],
        'selection_scope': 'validation only, same original recording; target-line adaptation',
        'candidate_records': [r['name'] for r in records],
        'finalists': [{k: r[k] for k in ('name', 'model_path', 'model_sha256', 'model_bytes', 'selected')} for r in finalists],
        'test_and_fresh_images_opened': 0, 'teacher_used': False,
        'binary_complete_without_sidecar_or_external_model': True,
        'runtime_sha256': digest(ROOT / 'src/detection/tiny5k_features.py'),
        'trainer_sha256': digest(__file__), 'protocol_sha256': digest(report_dir / 'protocol.json'),
        'elapsed_seconds': time.perf_counter() - start,
    }
    write_json(report_dir / 'freeze.json', freeze)
    print(json.dumps({'stage': 'complete', **freeze}), flush=True)


if __name__ == '__main__':
    main()

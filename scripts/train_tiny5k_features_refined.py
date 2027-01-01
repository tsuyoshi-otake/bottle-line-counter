#!/usr/bin/env python3
"""Declared train-only hard-negative and score-calibration follow-on.

Initial results remain intact. Same C grid and validation threshold grid; no
former-test, fresh-photo, full-video, or passage-event data is opened.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_tiny5k_features import (
    digest, evaluate_candidate, fit_classifier, fit_regressor, load_subset,
    training_examples, write_json,
)
from src.detection.common import nms, pairwise_iou
from src.detection.tiny5k_features import Tiny5KFeaturesDetector, save_model, scan_features


def hard_negatives(items, anchors, classifier, color):
    all_features = []
    audit = []
    for item in items:
        pool_f, pool_margin = [], []
        for boxes, full, _ in scan_features(item['image'], anchors):
            clipped = boxes.copy()
            clipped[:, [0, 2]] = clipped[:, [0, 2]].clip(0, item['image'].shape[1])
            clipped[:, [1, 3]] = clipped[:, [1, 3]].clip(0, item['image'].shape[0])
            overlap = pairwise_iou(clipped, item['boxes']).max(1)
            eligible = np.flatnonzero(overlap <= .30)
            features = full if color else full[:, :756]
            logits = features[eligible] @ classifier[:-1] + classifier[-1]
            order = np.argsort(-logits, kind='stable')[:100]
            pool_f.append(full[eligible[order]]); pool_margin.append(logits[order])
        joined = np.concatenate(pool_f)
        margins = np.concatenate(pool_margin)
        top = np.argsort(-margins, kind='stable')[:100]
        all_features.append(joined[top])
        audit.append({'image_id': item['metadata']['id'], 'file_name': item['file_name'],
                      'hard_negative_windows': len(top), 'maximum_margin': float(margins[top].max()),
                      'minimum_selected_margin': float(margins[top].min())})
    return np.concatenate(all_features).astype(np.float32), audit


def train_score_calibration(path, items):
    """Fit actual post-NMS train-detection TP frequency, without class balancing."""
    det = Tiny5KFeaturesDetector(path)
    # Low temperature preserves ranking rather than saturating float32 scores.
    # It is only a reversible numerical carrier for the raw learned logit here.
    transport_scale = .02
    det.config['score_scale'] = transport_scale
    det.config['score_bias'] = 0.
    margins, labels, image_audit = [], [], []
    for item in items:
        p = det.proposals(item['image'], floor=.001)
        keep = nms(p[:, :4], p[:, 4], .40, 100)
        p = p[keep]
        ground = item['boxes']
        overlap = pairwise_iou(p[:, :4], ground)
        matched = set()
        local = []
        for index in range(len(p)):
            eligible = [j for j in range(len(ground)) if j not in matched and overlap[index, j] >= .50]
            if eligible:
                best = max(eligible, key=lambda j: overlap[index, j])
                matched.add(best); local.append(1)
            else:
                local.append(0)
        probabilities = np.clip(p[:, 4].astype(np.float64), 1e-7, 1 - 1e-7)
        raw = np.log(probabilities / (1 - probabilities)) / transport_scale
        margins.extend(raw.tolist()); labels.extend(local)
        image_audit.append({'image_id': item['metadata']['id'], 'predictions': len(p), 'tp': sum(local),
                            'fp': len(p) - sum(local), 'fn': len(ground) - sum(local)})
    x = np.asarray(margins).reshape(-1, 1)
    y = np.asarray(labels)
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=10., class_weight=None, max_iter=200, random_state=20270103).fit(scaler.transform(x), y)
    a = float(model.coef_[0, 0] / scaler.scale_[0])
    b = float(model.intercept_[0] - a * scaler.mean_[0])
    if a <= 0:
        raise RuntimeError('Train detections have nonpositive calibration slope; candidate rejected')
    calibrated = 1 / (1 + np.exp(-np.clip(a * x[:, 0] + b, -30, 30)))
    return a, b, {
        'method': 'Unbalanced one-dimensional logistic calibration on train-only post-NMS TP/FP labels',
        'training_images': len(items), 'training_detections': len(y), 'tp': int(y.sum()),
        'fp': int((y == 0).sum()), 'positive_prior': float(y.mean()),
        'scale': a, 'bias': b, 'calibration_brier_on_fit_data': float(np.mean((calibrated - y)**2)),
        'scope': 'Fitted training calibration; not an independent probability-calibration test',
        'nms_iou': .40, 'matching_iou': .50, 'maximum_detections_per_image': 100,
        'numerical_transport_scale': transport_scale, 'per_image': image_audit,
    }


def main():
    cv2.setNumThreads(1)
    report = ROOT / 'reports/v3/features/refined'
    report.mkdir(parents=True, exist_ok=True)
    initial_protocol = json.loads((ROOT / 'reports/v3/features/initial/protocol.json').read_text())
    extension = {
        **initial_protocol,
        'extension': 'Train-only hard negative mining and empirical post-NMS score calibration',
        'reason': 'Initial balanced classifiers were overconfident under dense scanning; all initial six results remain retained.',
        'initial_results_known': 'Six-image validation only; no former-test/fresh/video/event results consulted.',
        'pilot_classifier': {'C': .3, 'purpose': 'train-only hard negative mining in each feature family'},
        'hard_negative_mining': {'iterations': 1, 'maximum_windows_per_train_image': 100, 'maximum_gt_iou': .30},
        'calibration': 'Unbalanced logistic on raw score versus one-to-one GT matching of NMS-filtered TRAIN detections; two coefficients stored in binary.',
        'retained_initial_trials': 6, 'additional_classifier_trials': 6,
        'finalist_selection': 'Highest validation AP50/AP50:95/F1 within each refined feature family; all refined and initial outcomes retained.',
        'root_threshold_grid_changed': False,
    }
    write_json(report / 'protocol.json', extension)
    roi = extension['roi']; start = time.perf_counter()
    train, _ = load_subset(ROOT / extension['training_annotations'], 'train', roi)
    validation, val_coco = load_subset(ROOT / extension['validation_annotations'], 'validation', roi)
    rng = np.random.default_rng(extension['seed'])
    shapes = np.concatenate([(t['boxes'][:, 2:] - t['boxes'][:, :2]) / t['image'].shape[1] for t in train])
    records = []
    with threadpool_limits(limits=2):
        km = KMeans(n_clusters=3, random_state=extension['seed'], n_init=10).fit(np.log(shapes))
        centers = np.exp(km.cluster_centers_); centers = centers[np.argsort(centers[:, 1])]
        anchors = np.concatenate([centers * factor for factor in (.90, 1., 1.10)]).astype(np.float32)
        full, labels, target, provenance = training_examples(train, anchors, rng)
        write_json(report / 'training_data.json', {'images': provenance, 'source_images': 29, 'source_boxes': 116,
                                                  'initial_windows': len(labels), 'anchors': anchors.tolist(),
                                                  'validation_images': [{'file_name': v['file_name'], 'sha256': v['sha256']} for v in validation]})
        for color in (False, True):
            pilot, _, _ = fit_classifier(full, labels, color, .3)
            hard, audit = hard_negatives(train, anchors, pilot, color)
            write_json(report / f"mining_{'hogcolor' if color else 'hog'}.json", {'training_only': True, 'rows': audit, 'total': len(hard)})
            x = np.concatenate([full, hard])
            y = np.concatenate([labels, np.zeros(len(hard), np.int32)])
            t = np.concatenate([target, np.zeros((len(hard), 4), np.float32)])
            for c in (.03, .3, 3.):
                tic = time.perf_counter()
                name = f"features_{'hogcolor' if color else 'hog'}_c{str(c).replace('.', '')}_refined"
                classifier, logits, fitting = fit_classifier(x, y, color, c)
                regressor = fit_regressor(x, logits, y, t)
                raw_path = ROOT / f'models/v3/{name}_uncalibrated.bin'
                save_model(raw_path, anchors=anchors, classifier=classifier, regressor=regressor, color=color)
                a, b, calibration = train_score_calibration(raw_path, train)
                calibrated_path = ROOT / f'models/v3/{name}_preselection.bin'
                save_model(calibrated_path, anchors=anchors, classifier=classifier, regressor=regressor, color=color,
                           config={'score_scale': a, 'score_bias': b})
                selected, sweep, latency = evaluate_candidate(calibrated_path, validation, val_coco)
                final_path = ROOT / f'models/v3/{name}.bin'
                size = save_model(final_path, anchors=anchors, classifier=classifier, regressor=regressor, color=color,
                                  config={'score_scale': a, 'score_bias': b,
                                          'threshold': selected['threshold'], 'nms_iou': selected['nms_iou']})
                record = {'name': name, 'color': color, 'C': c, 'model_path': str(final_path.relative_to(ROOT)),
                          'model_sha256': digest(final_path), 'model_bytes': size, 'selected': selected,
                          'validation_sweep': sweep, 'validation_proposal_latency_ms': latency,
                          'fitting': fitting, 'calibration': calibration,
                          'train_windows': len(y), 'hard_negative_windows': len(hard),
                          'elapsed_seconds': time.perf_counter() - tic,
                          'scope': 'train-only refinement, same-recording six-image validation selection'}
                write_json(report / f'{name}.json', record); records.append(record)
                print(json.dumps({'stage': 'candidate_complete', 'name': name, 'bytes': size,
                                  'selected': selected, 'score_calibration': [a, b],
                                  'elapsed_seconds': record['elapsed_seconds']}), flush=True)
        ranking = lambda r: (r['selected']['map50'], r['selected']['map50_95'], r['selected']['operating']['f1'], -r['model_bytes'])
        finalists = [max([r for r in records if r['color'] == color], key=ranking) for color in (False, True)]
    freeze = {
        'schema_version': 'tiny5k-features-two-family-validation-freeze',
        'date_local': '2027-01-01', 'timezone': 'Asia/Tokyo',
        'finalists': [{k: r[k] for k in ('name', 'model_path', 'model_sha256', 'model_bytes', 'selected')} for r in finalists],
        'candidate_records': [r['name'] for r in records], 'initial_trials_retained': 6,
        'detector_class': 'src.detection.tiny5k_features.Tiny5KFeaturesDetector',
        'threshold_rewriter': 'src.detection.tiny5k_features.rewrite_threshold(blob, threshold)',
        'roi': roi, 'scope': 'Same-recording validation-selected appearance adaptation; not production or new-factory accuracy.',
        'test_and_fresh_images_opened': 0, 'full_video_and_event_evaluations': 0, 'pretrained_teacher_used': False,
        'binary_complete_without_sidecar_or_external_model': True,
        'runtime_sha256': digest(ROOT / 'src/detection/tiny5k_features.py'),
        'trainer_sha256': digest(__file__), 'base_trainer_sha256': digest(ROOT / 'scripts/train_tiny5k_features.py'),
        'protocol_sha256': digest(report / 'protocol.json'), 'elapsed_seconds': time.perf_counter() - start,
    }
    write_json(report / 'freeze.json', freeze)
    print(json.dumps({'stage': 'complete', **freeze}), flush=True)


if __name__ == '__main__':
    main()

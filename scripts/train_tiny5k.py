#!/usr/bin/env python3
"""Train exactly the declared <=5 KB candidates using train29 / validation6.

All checkpoints are selected by quantized validation predictions. Former test
images and fresh-source photographs are not opened. A teacher, where declared,
is used only on augmented views of the same 29 training frames.
"""
from __future__ import annotations
import os
os.environ['ORT_DISABLE_TELEMETRY'] = '1'
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import argparse
import hashlib
import json
import random
import time
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from scripts.train_bottlenet_v2 import augment, load_items, loss_fn, targets
from src.detection.bottlenet_v2 import load_model_v2
from src.detection.common import pairwise_iou
from src.detection.tiny5k import decode
from src.detection.tiny5k_codec import byte_budget, default_metadata
from src.detection.tiny5k_network import Tiny5kNetwork

THRESHOLDS = [.05, .10, .15, .20, .25, .30, .35, .40, .50, .60, .70]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@torch.no_grad()
def validate(model, items, metadata):
    model.eval()
    model.set_quantized(True)
    outputs = []
    for item in items:
        x = torch.from_numpy(np.ascontiguousarray(item['image'].transpose(2, 0, 1)[None], np.float32) * np.float32(metadata['input_scale']))
        outputs.append((model(x)[0].numpy(), item['boxes']))
    rows = []
    for threshold in THRESHOLDS:
        tp = fp = fn = 0
        matches = []
        for raw, gt in outputs:
            pred = decode(raw, metadata, threshold=threshold)
            ious = pairwise_iou(pred[:, :4], gt)
            used = set()
            for j in np.argsort(-pred[:, 4]):
                available = [k for k in range(len(gt)) if k not in used and ious[j, k] >= .5]
                if available:
                    k = max(available, key=lambda k: ious[j, k])
                    used.add(k)
                    tp += 1
                    matches.append(float(ious[j, k]))
                else:
                    fp += 1
            fn += len(gt)-len(used)
        rows.append({'threshold': threshold, 'tp': tp, 'fp': fp, 'fn': fn,
                     'precision': tp/max(tp+fp, 1), 'recall': tp/max(tp+fn, 1),
                     'f1': 2*tp/max(2*tp+fp+fn, 1),
                     'mean_matched_iou': float(np.mean(matches)) if matches else 0.})
    selected = max(rows, key=lambda row: (row['f1'], -row['fp'], row['mean_matched_iou'], row['threshold']))
    return selected, rows


def distillation_loss(raw, teacher):
    probability = teacher[:, 0].sigmoid()
    heat = ((raw[:, 0].sigmoid()-probability)**2 * (1+20*probability)).mean()*20
    weight = probability.square()[:, None]
    denom = weight.sum().clamp(min=1.)
    offset = (F.smooth_l1_loss(raw[:, 1:3].sigmoid(), teacher[:, 1:3].sigmoid(), reduction='none')*weight).sum()/denom
    sizes = (F.smooth_l1_loss(raw[:, 3:5], teacher[:, 3:5], reduction='none')*weight).sum()/denom
    return .5*heat + .3*(offset+sizes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', choices=['dw8', 'power8', 'dense4'], required=True)
    parser.add_argument('--name')
    parser.add_argument('--epochs', type=int, default=240)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=6)
    parser.add_argument('--seed', type=int, default=20270101)
    parser.add_argument('--lr', type=float, default=.003)
    parser.add_argument('--teacher', default=None)
    parser.add_argument('--train-annotations', default='data/annotations/capping_train_reviewed.json')
    parser.add_argument('--validation-annotations', default='data/annotations/capping_manual_validation.json')
    parser.add_argument('--config', default='configs/capping.json')
    args = parser.parse_args()
    if args.threads not in (1, 2):
        raise ValueError('Training is capped at two CPU threads')
    if args.variant == 'dense4' and args.teacher is None:
        args.teacher = 'models/v2/standard_strong.pt'
    if args.variant != 'dense4' and args.teacher is not None:
        raise ValueError('The preregistered teacher condition is dense4 only')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    name = args.name or f'cnn_{args.variant}'
    checkpoint = ROOT/'models/v3'/f'{name}.pt'
    report_path = ROOT/'reports/v3/cnn'/f'training_{name}.json'
    plan_path = ROOT/'reports/v3/cnn'/f'plan_{name}.json'
    if any(p.exists() for p in (checkpoint, report_path, plan_path)):
        raise FileExistsError('Use a new experiment name; existing results are immutable')
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = default_metadata(args.variant, args.seed)
    config = json.loads((ROOT/args.config).read_text())
    metadata['recommended_roi'] = config['roi']
    budget = byte_budget(metadata)
    if budget['total_bytes'] > 5000:
        raise ValueError('Candidate does not satisfy the deployment byte budget')
    size = (metadata['input_width'], metadata['input_height'])
    train = load_items(ROOT/args.train_annotations, 'train', config['roi'], size)
    validation = load_items(ROOT/args.validation_annotations, 'validation', config['roi'], size)
    if len(train) != 29 or len(validation) != 6:
        raise ValueError('Only the approved train29/validation6 split is permitted')
    if {x['sha256'] for x in train} & {x['sha256'] for x in validation}:
        raise ValueError('Train and validation have duplicate bytes')
    sources = [Path(__file__), ROOT/'src/detection/tiny5k_network.py', ROOT/'src/detection/tiny5k_codec.py',
               ROOT/'src/detection/tiny5k.py', ROOT/'scripts/train_bottlenet_v2.py']
    provenance = {
        'sources': {str(path.relative_to(ROOT)): digest(path) for path in sources},
        'train_annotation_sha256': digest(ROOT/args.train_annotations),
        'validation_annotation_sha256': digest(ROOT/args.validation_annotations),
        'train_images': [{k: x[k] for k in ('id', 'file_name', 'sha256')} for x in train],
        'validation_images': [{k: x[k] for k in ('id', 'file_name', 'sha256')} for x in validation],
        'teacher_path': args.teacher,
        'teacher_sha256': digest(ROOT/args.teacher) if args.teacher else None,
        'teacher_training_only': bool(args.teacher),
    }
    qat_start = 20 if args.variant == 'dense4' else 40
    plan = {'name': name, 'hyperparameters': vars(args), 'metadata': metadata, 'byte_budget': budget,
            'qat_start_epoch': qat_start, 'validation_thresholds': THRESHOLDS,
            'selection': 'Quantized validation F1, minimum FP, maximum matched IoU; no development-test selection',
            'augmentation': 'Existing v2 strong: train-only negatives, horizontal shifts, scale, light/contrast/gamma, blur/noise/highlights',
            'training_loss': 'Existing heatmap focal + 0.5 offset + 0.5 log size + 2 GIoU; optional declared teacher loss',
            'distillation': {'heat_weight': .5, 'regression_weight': .3, 'teacher_inputs': 'Only augmented train29 views'} if args.teacher else None,
            'provenance': provenance, 'scope': 'Same Capping recording and four physical bottles; no independent generalization claim'}
    plan_path.write_text(json.dumps(plan, indent=2)+'\n')
    model = Tiny5kNetwork(metadata=metadata)
    teacher = None
    if args.teacher:
        teacher, _ = load_model_v2(ROOT/args.teacher)
        teacher.requires_grad_(False)
        teacher.eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr*.05)
    history = []
    best = (-1, -1, -1)
    start = time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        model.set_quantized(epoch+1 >= qat_start)
        order = rng.permutation(len(train))
        losses, supervised_losses, kd_losses = [], [], []
        for offset in range(0, len(order), args.batch_size):
            xs, hs, rs, ms = [], [], [], []
            for idx in order[offset:offset+args.batch_size]:
                item = train[int(idx)]
                x, boxes = augment(item['image'], item['boxes'], rng, 'strong')
                h, r, m = targets(boxes, size)
                xs.append(x); hs.append(h); rs.append(r); ms.append(m)
            x, h, r, m = [torch.from_numpy(np.stack(values)) for values in (xs, hs, rs, ms)]
            optimizer.zero_grad(set_to_none=True)
            raw = model(x)
            supervised = loss_fn(raw, h, r, m)
            kd = raw.sum()*0
            if teacher is not None:
                with torch.no_grad():
                    teacher_raw = teacher(x)
                kd = distillation_loss(raw, teacher_raw)
            loss = supervised + kd
            if not torch.isfinite(loss):
                raise RuntimeError('Training loss became nonfinite')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
            optimizer.step()
            losses.append(float(loss.detach())); supervised_losses.append(float(supervised.detach())); kd_losses.append(float(kd.detach()))
        schedule.step()
        row = {'epoch': epoch+1, 'loss': float(np.mean(losses)),
               'supervised_loss': float(np.mean(supervised_losses)), 'distillation_loss': float(np.mean(kd_losses)),
               'elapsed_s': time.perf_counter()-start, 'lr': schedule.get_last_lr()[0], 'qat': epoch+1 >= qat_start}
        if epoch % 4 == 0 or epoch == args.epochs-1:
            metric, thresholds = validate(model, validation, metadata)
            row['validation'] = metric
            key = (metric['f1'], -metric['fp'], metric['mean_matched_iou'])
            if key > best:
                best = key
                selected_metadata = dict(metadata, threshold=metric['threshold'])
                torch.save({'architecture': model.architecture, 'state_dict': model.state_dict(),
                            'metadata': selected_metadata, 'epoch': epoch+1, 'validation': metric,
                            'validation_thresholds': thresholds, 'provenance': provenance,
                            'selection': plan['selection'], 'teacher_training_only': bool(teacher)}, checkpoint)
        history.append(row)
        if epoch == 0 or (epoch+1) % 10 == 0:
            print(json.dumps(row), flush=True)
    selected = torch.load(checkpoint, map_location='cpu', weights_only=True)
    report = dict(plan)
    report.update(elapsed_s=time.perf_counter()-start, history=history,
                  train_unique_frames=len(train), validation_unique_frames=len(validation),
                  former_test_read=False, fresh_images_read=False,
                  trainable_parameters=sum(p.numel() for p in model.parameters()),
                  best_epoch=selected['epoch'], best=selected['validation'],
                  checkpoint_sha256=digest(checkpoint), training_completed=True)
    report_path.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: report[k] for k in ('name', 'elapsed_s', 'trainable_parameters', 'best_epoch', 'best', 'checkpoint_sha256')}), flush=True)


if __name__ == '__main__':
    main()

"""Independent mathematical checks for reporting logic, not model benchmarks."""
from contextlib import redirect_stdout
from copy import deepcopy
import importlib.util
import io
import math
import unittest

import numpy as np

from src.evaluation.detection import evaluate_detection
from src.evaluation.events import evaluate_events
from src.evaluation.pipeline import evaluate_pipeline, in_split
from src.evaluation.tracking import evaluate_sampled_tracking


def coco(frames):
    data = {'info': {'frame_rate': 25}, 'images': [], 'annotations': [], 'categories': [{'id': 1, 'name': 'bottle'}]}
    aid = 1
    for frame_index, boxes in frames:
        data['images'].append({'id': frame_index, 'frame_index': frame_index, 'timestamp': frame_index / 25,
                               'width': 200, 'height': 100})
        for track_id, box in enumerate(boxes, 1):
            x1,y1,x2,y2=box
            data['annotations'].append({'id': aid, 'image_id': frame_index, 'category_id':1,
                'bbox':[x1,y1,x2-x1,y2-y1], 'area':(x2-x1)*(y2-y1), 'iscrowd':0, 'track_id':track_id})
            aid += 1
    return data


def event(t, point=(0,50), direction=1, **kwargs):
    return {'timestamp':t,'point':list(point),'direction':direction,**kwargs}


class DetectionEvaluationTests(unittest.TestCase):
    def test_perfect_boxes_across_all_iou_thresholds(self):
        gt=coco([(0,[[0,0,10,10],[20,10,40,30]]),(1,[])])
        result=evaluate_detection(gt,{0:[[0,0,10,10,.8],[20,10,40,30,.7]],1:[]})
        self.assertEqual((result['tp'],result['fp'],result['fn']),(2,0,0))
        self.assertEqual((result['precision'],result['recall'],result['f1']),(1,1,1))
        self.assertEqual(result['map50'],1)
        self.assertEqual(result['map50_95'],1)

    def test_localization_changes_map50_95(self):
        result=evaluate_detection(coco([(0,[[0,0,10,10]])]),{0:[[0,0,6,10,.9]]})
        self.assertEqual(result['map50'],1)
        self.assertAlmostEqual(result['map50_95'],.3)

    def test_score_order_matters_and_empty_image_false_positive_counts(self):
        gt=coco([(0,[[0,0,10,10]]),(1,[])])
        good=evaluate_detection(gt,{0:[[0,0,10,10,.9]],1:[[50,0,60,10,.2]]})
        bad=evaluate_detection(gt,{0:[[0,0,10,10,.2]],1:[[50,0,60,10,.9]]})
        self.assertEqual(good['map50'],1)
        self.assertEqual(bad['map50'],.5)
        self.assertEqual(bad['fp'],1)
        self.assertEqual(bad['f1'],2/3)

    def test_duplicate_box_cannot_match_same_gt_twice(self):
        gt=coco([(0,[[0,0,10,10],[20,0,30,10]])])
        result=evaluate_detection(gt,{0:[[0,0,10,10,.9],[0,0,10,10,.8],[20,0,30,10,.7]]})
        self.assertEqual((result['tp'],result['fp'],result['fn']),(2,1,0))
        self.assertAlmostEqual(result['map50'],(51+50*2/3)/101)

    def test_no_gt_does_not_become_perfect(self):
        result=evaluate_detection(coco([(0,[])]),{0:[]})
        self.assertIsNone(result['map50'])
        self.assertIsNone(result['precision'])
        self.assertIsNone(result['recall'])
        self.assertIsNone(result['f1'])

    def test_ambiguous_ignore_and_invalid_boxes_are_not_silently_dropped(self):
        gt=coco([(0,[[0,0,10,10]])])
        gt['annotations'][0]['ignore']=1
        with self.assertRaises(ValueError):
            evaluate_detection(gt,{0:[]})
        with self.assertRaises(ValueError):
            evaluate_detection(coco([(0,[])]),{0:[[1,0,0,10,.9]]})

    @unittest.skipUnless(importlib.util.find_spec('pycocotools'), 'Optional differential reference pycocotools unavailable')
    def test_101_point_ap_matches_pycocotools_with_score_ties(self):
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
        rng=np.random.default_rng(146)
        frames=[];predictions={};reference=[]
        for frame_id in range(12):
            boxes=[];rows=[]
            for i in range(frame_id%4):
                x,y=rng.uniform(0,100),rng.uniform(0,50)
                box=[x,y,x+20,y+30];boxes.append(box)
                jitter=rng.normal(0,3,4)
                candidate=(np.array(box)+jitter).tolist()
                row=candidate+[float(rng.choice([.2,.5,.8]))];rows.append(row)
                if i==1:
                    rows.append([*candidate,.3])
            rows.append([130,60,150,80,float(rng.choice([.2,.5,.8]))])
            frames.append((frame_id,boxes));predictions[frame_id]=rows
            for x1,y1,x2,y2,score in rows:
                reference.append({'image_id':frame_id,'category_id':1,'bbox':[x1,y1,x2-x1,y2-y1],'score':score})
        ground=coco(frames)
        own=evaluate_detection(ground,predictions)
        with redirect_stdout(io.StringIO()):
            gt=COCO();gt.dataset=deepcopy(ground);gt.createIndex()
            dt=gt.loadRes(reference)
            evaluator=COCOeval(gt,dt,'bbox');evaluator.evaluate();evaluator.accumulate()
        ap=evaluator.eval['precision'][:,:,0,0,2]
        self.assertAlmostEqual(own['map50'],float(ap[0].mean()),places=12)
        self.assertAlmostEqual(own['map50_95'],float(ap.mean()),places=12)


def add_crowd(data, image_id, bbox, annotation_id=None):
    x1,y1,x2,y2=bbox
    data['annotations'].append({'id':annotation_id or max([a['id'] for a in data['annotations']]+[0])+1,
        'image_id':image_id,'category_id':1,'bbox':[x1,y1,x2-x1,y2-y1],
        'area':(x2-x1)*(y2-y1),'iscrowd':1,'ignore':1})


class CrowdEvaluationTests(unittest.TestCase):
    def test_one_crowd_can_ignore_multiple_small_detections_by_ioa(self):
        ground=coco([(0,[[150,0,160,10]])]);add_crowd(ground,0,[0,0,100,100])
        result=evaluate_detection(ground,{0:[[150,0,160,10,.8],[10,10,20,20,.9],[30,30,40,40,.7]]})
        self.assertEqual((result['tp'],result['fp'],result['fn']),(1,0,0))
        self.assertEqual(result['ignored_prediction_count_at_50'],2)
        self.assertEqual(result['prediction_count'],3)
        self.assertEqual(result['evaluated_prediction_count_at_50'],1)
        self.assertEqual(result['map50_95'],1)
        self.assertEqual(result['crowd_region_count'],1)
        self.assertIsNone(result['annotation_coverage']['labelable_individual_fraction'])
        self.assertAlmostEqual(result['annotation_coverage']['crowd_union_area_fraction'],.5)

    def test_regular_match_takes_priority_even_when_crowd_overlap_is_higher(self):
        ground=coco([(0,[[10,10,20,20]])]);add_crowd(ground,0,[0,0,100,100])
        result=evaluate_detection(ground,{0:[[10,10,30,20,.9]]})
        self.assertEqual(result['tp'],1)
        self.assertEqual(result['ignored_prediction_count_at_50'],0)
        self.assertEqual(result['map50'],1)
        self.assertAlmostEqual(result['map50_95'],.1)

    def test_duplicate_regular_can_be_absorbed_by_crowd_per_coco_protocol(self):
        ground=coco([(0,[[10,10,20,20]])]);add_crowd(ground,0,[0,0,100,100])
        result=evaluate_detection(ground,{0:[[10,10,20,20,.9],[10,10,20,20,.8]]})
        self.assertEqual((result['tp'],result['fp'],result['ignored_prediction_count_at_50']),(1,0,1))

    def test_prediction_with_insufficient_crowd_ioa_remains_false_positive(self):
        ground=coco([(0,[[150,0,160,10]])]);add_crowd(ground,0,[0,0,100,100])
        result=evaluate_detection(ground,{0:[[95,0,115,10,.9]]})
        self.assertEqual((result['tp'],result['fp'],result['fn']),(0,1,1))
        self.assertEqual(result['ignored_prediction_count_at_50'],0)
        self.assertEqual(result['map50'],0)

    def test_crowd_union_area_does_not_double_count_overlaps(self):
        ground=coco([(0,[])]);add_crowd(ground,0,[-10,0,100,100]);add_crowd(ground,0,[50,0,150,100])
        result=evaluate_detection(ground,{0:[]})
        coverage=result['annotation_coverage']
        self.assertEqual(coverage['crowd_union_area_px'],15000)
        self.assertEqual(coverage['crowd_union_area_fraction'],.75)
        self.assertEqual(coverage['images_excluded_due_to_crowd'],0)
        self.assertEqual(coverage['crowd_only_images'],1)

    def test_only_unresolved_regions_do_not_produce_perfect_ap(self):
        ground=coco([(0,[])]);add_crowd(ground,0,[0,0,100,100])
        result=evaluate_detection(ground,{0:[[10,10,20,20,.8]]})
        self.assertEqual(result['gt_count'],0)
        self.assertEqual(result['ignored_prediction_count_at_50'],1)
        self.assertIsNone(result['map50'])
        self.assertIsNone(result['f1'])

    @unittest.skipUnless(importlib.util.find_spec('pycocotools'), 'Optional pycocotools reference unavailable')
    def test_crowd_ap_and_tp_fp_ignore_flags_match_pycocotools(self):
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
        ground=coco([(0,[[10,10,20,20],[150,0,160,10]]),(1,[]),(2,[[140,20,160,50]])])
        add_crowd(ground,0,[0,0,100,100]);add_crowd(ground,1,[0,0,100,100]);add_crowd(ground,2,[20,10,80,80])
        predictions={0:[[10,10,20,20,.8],[10,10,30,20,.9],[30,30,40,40,.9],[150,0,160,10,.5],[95,0,115,10,.7]],
                     1:[[0,0,5,5,.9],[150,50,160,60,.5],[10,10,20,20,.5]],
                     2:[[140,20,160,50,.4],[20,20,40,40,.9],[70,20,90,40,.8]]}
        reference=[]
        for image_id,rows in predictions.items():
            for x1,y1,x2,y2,score in rows:
                reference.append({'image_id':image_id,'category_id':1,'bbox':[x1,y1,x2-x1,y2-y1],'score':score})
        own=evaluate_detection(ground,predictions)
        with redirect_stdout(io.StringIO()):
            gt=COCO();gt.dataset=deepcopy(ground);gt.createIndex();dt=gt.loadRes(reference)
            evaluator=COCOeval(gt,dt,'bbox');evaluator.evaluate();evaluator.accumulate()
        ap=evaluator.eval['precision'][:,:,0,0,2]
        self.assertAlmostEqual(own['map50'],float(ap[0].mean()),places=12)
        self.assertAlmostEqual(own['map50_95'],float(ap.mean()),places=12)
        for i,entry in enumerate(own['ap_by_iou']):
            self.assertAlmostEqual(entry['ap'],float(ap[i].mean()),places=12)
        relevant=[row for row in evaluator.evalImgs if row is not None and row['aRng']==evaluator.params.areaRng[0]]
        tp=sum(int(np.sum((row['dtMatches'][0]>0)&~row['dtIgnore'][0])) for row in relevant)
        fp=sum(int(np.sum((row['dtMatches'][0]==0)&~row['dtIgnore'][0])) for row in relevant)
        ignored=sum(int(np.sum(row['dtIgnore'][0])) for row in relevant)
        self.assertEqual((own['tp'],own['fp'],own['ignored_prediction_count_at_50']),(tp,fp,ignored))


class EventEvaluationTests(unittest.TestCase):
    line={'pixel_a':[0,0],'pixel_b':[0,100],'direction':1}

    def test_hungarian_finds_maximum_cardinality(self):
        result=evaluate_events([event(.22),event(.02)],[event(0),event(.4)],line=self.line)
        self.assertEqual((result['tp'],result['fp'],result['fn']),(2,0,0))
        self.assertEqual(result['f1'],1)

    def test_duplicate_and_miss_cancel_in_total_but_not_event_f1(self):
        result=evaluate_events([event(1),event(1.1)],[event(1),event(2)],line=self.line)
        self.assertEqual(result['absolute_error'],0)
        self.assertEqual(result['net_count_agreement'],1)
        self.assertEqual((result['duplicate_count'],result['missed_count'],result['false_count']),(1,1,0))
        self.assertEqual(result['f1'],.5)

    def test_false_event_and_miss_cancel_without_becoming_duplicate(self):
        result=evaluate_events([event(1),event(3)],[event(1),event(2)],line=self.line)
        self.assertEqual(result['absolute_error'],0)
        self.assertEqual((result['duplicate_count'],result['missed_count'],result['false_count']),(0,1,1))
        self.assertEqual(result['f1'],.5)

    def test_direction_time_and_line_coordinate_gates(self):
        for prediction in [event(1,direction=-1),event(1.251),event(1,point=(0,131)),event(1,point=(81,50))]:
            with self.subTest(prediction=prediction):
                result=evaluate_events([prediction],[event(1)],line=self.line)
                self.assertEqual((result['tp'],result['fp'],result['fn']),(0,1,1))
        boundary=evaluate_events([event(1.25,point=(0,130))],[event(1)],line=self.line)
        self.assertEqual(boundary['tp'],1)

    def test_empty_event_denominators_are_explicit(self):
        empty=evaluate_events([],[],line=self.line)
        self.assertIsNone(empty['relative_error'])
        self.assertIsNone(empty['f1'])
        missed=evaluate_events([],[event(1)],line=self.line)
        self.assertEqual(missed['f1'],0)
        self.assertEqual(missed['relative_error'],1)
        false=evaluate_events([event(1)],[],line=self.line)
        self.assertEqual(false['f1'],0)
        self.assertIsNone(false['relative_error'])
        self.assertEqual(false['false_count'],1)

    def test_point_is_required_instead_of_silently_using_time_only(self):
        with self.assertRaises(ValueError):
            evaluate_events([{'timestamp':1}],[event(1)])


class PipelineEvaluationTests(unittest.TestCase):
    def test_temporal_boundary_and_embargo_policy(self):
        expected={8.999:'train',9.8:'validation',12.7:'validation',13.5:'test',20:'test'}
        for timestamp,split in expected.items():
            for candidate in ['train','validation','test']:
                self.assertEqual(in_split(timestamp,candidate),candidate==split)
        for timestamp in [9,9.79,12.71,13.49]:
            self.assertFalse(any(in_split(timestamp,s) for s in ['train','validation','test']))

    def test_independent_dataset_labels_override_capping_temporal_windows(self):
        ground=coco([(1,[[0,0,10,10]])])
        ground['info'].update(split='test',independence='A separate unseen recording',description='Independent detection-only stress test')
        ground['images'][0]['split']='test'
        del ground['annotations'][0]['track_id']
        predictions={'frames':[{'frame_index':1,'timestamp':.04,'detections':[[0,0,10,10,.9]],'tracks':[]}], 'events':[]}
        result=evaluate_pipeline(predictions,ground,split='test')
        self.assertEqual(result['detection']['gt_count'],1)
        self.assertEqual(result['detection']['map50'],1)
        self.assertEqual(result['counting']['status'],'not_evaluated')
        self.assertIsNone(result['counting']['f1'])
        self.assertIsNone(result['sampled_tracking']['mota'])
        self.assertEqual(result['window']['selection'],'frozen dataset/image split labels')
        self.assertIn('Independent',result['evaluation_scope'])

    def test_decoder_pts_difference_is_disclosed_without_dropping_exact_frame(self):
        ground=coco([(350,[[0,0,10,10]])]);ground['images'][0]['timestamp']=14.1
        predictions={'frames':[{'frame_index':350,'timestamp':14.0,'detections':[[0,0,10,10,.9]],'tracks':[]}], 'events':[]}
        result=evaluate_pipeline(predictions,ground,split='test',include_sampled_tracking=False)
        self.assertEqual(result['detection']['map50'],1)
        self.assertEqual(len(result['alignment']['timestamp_discrepancies']),1)

    def test_cli_without_event_gt_runs_detection_only(self):
        import json
        from pathlib import Path
        import subprocess
        import sys
        import tempfile
        ground=coco([(1,[[0,0,10,10]])])
        ground['info'].update(split='test',independence='Separate test recording')
        ground['images'][0]['split']='test'
        predictions={'frames':[{'frame_index':1,'timestamp':.04,'detections':[[0,0,10,10,.9]],'tracks':[]}]}
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory)
            (base/'gt.json').write_text(json.dumps(ground))
            (base/'pred.json').write_text(json.dumps(predictions))
            script=Path(__file__).resolve().parents[1]/'scripts/evaluate.py'
            run=subprocess.run([sys.executable,str(script),'--predictions',str(base/'pred.json'),
                 '--annotations',str(base/'gt.json'),'--split','test','--output',str(base/'out.json'),'--no-sampled-tracking'],
                 check=True,capture_output=True,text=True)
            result=json.loads((base/'out.json').read_text())
            self.assertEqual(result['counting']['status'],'not_evaluated')
            self.assertIsNone(result['counting']['ground_truth_count'])
            self.assertNotIn('events_gt',result['input_provenance'])
            self.assertEqual(result['detection']['map50'],1)
            self.assertEqual(json.loads(run.stdout)['counting_status'],'not_evaluated')

    def test_missing_frame_retains_false_negatives(self):
        ground=coco([(350,[[0,0,10,10]])]);ground['images'][0]['split']='test'
        result=evaluate_pipeline({'metadata':{'fps':25},'frames':[],'events':[]},ground,{'events':[]},split='test',include_sampled_tracking=False)
        self.assertEqual(result['detection']['fn'],1)
        self.assertEqual(result['detection']['map50'],0)
        self.assertEqual(result['alignment']['missing_prediction_frames'],[350])
        self.assertIsNone(result['tracking']['mota'])
        self.assertIsNone(result['tracking']['hota'])

    def test_no_tracker_boxes_substituted_for_missing_raw_detections(self):
        with self.assertRaises(ValueError):
            evaluate_pipeline({'frames':[{'frame_index':350,'timestamp':14,'tracks':[]}],'events':[]},coco([(350,[])]),{'events':[]},include_sampled_tracking=False)

    def test_no_pseudo_ground_truth_or_changed_line(self):
        ground=coco([(350,[[0,0,10,10]])]);ground['annotations'][0]['review_status']='unreviewed'
        with self.assertRaises(ValueError):
            evaluate_pipeline({'frames':[]},ground,{'events':[]},include_sampled_tracking=False)
        with self.assertRaises(ValueError):
            evaluate_pipeline({'config':{'line':{'a':[.2,0],'b':[.2,1]}},'frames':[]},coco([]),
                              {'line':{'a':[.3,0],'b':[.3,1]},'events':[]},include_sampled_tracking=False)

    @unittest.skipUnless(importlib.util.find_spec('trackeval'), 'Optional TrackEval dependency unavailable')
    def test_sparse_tracking_identity_switch_has_expected_penalty(self):
        ground=coco([(i,[[0,0,10,10]]) for i in range(4)])
        predictions={i:{'tracks':[{'id':1 if i<2 else 2,'bbox':[0,0,10,10]}]} for i in range(4)}
        result=evaluate_sampled_tracking(ground,predictions)
        self.assertEqual(result['id_switches'],1)
        self.assertAlmostEqual(result['mota'],.75)
        self.assertAlmostEqual(result['idf1'],.5)
        self.assertAlmostEqual(result['hota'],math.sqrt(.5))
        self.assertIn('not full-video',result['scope_warning'])

    @unittest.skipUnless(importlib.util.find_spec('trackeval'), 'Optional TrackEval dependency unavailable')
    def test_sparse_perfect_identity_sequence(self):
        ground=coco([(i,[[0,0,10,10]]) for i in range(4)])
        result=evaluate_sampled_tracking(ground,{i:{'tracks':[{'id':19,'bbox':[0,0,10,10]}]} for i in range(4)})
        self.assertEqual((result['mota'],result['idf1'],result['hota']),(1,1,1))
        self.assertEqual(result['id_switches'],0)


if __name__=='__main__':
    unittest.main()

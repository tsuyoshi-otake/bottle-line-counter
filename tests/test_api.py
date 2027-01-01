"""API integration tests use an isolated temporary video and an injected processor.

The injected processor is only a test fixture. The delivered dashboard never uses
fabricated detections; the production endpoint imports the real VideoProcessor.
"""
import io
import json
from pathlib import Path
import tempfile
import time
import unittest

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.main import create_app


class FixtureProcessor:
    calls = []

    def __init__(self, config, detector_mode, model_path=None):
        self.config = config
        self.mode = detector_mode

    def process_video(self, input_path, output_dir, progress_callback=None):
        FixtureProcessor.calls.append((input_path, self.mode, self.config))
        if progress_callback:
            progress_callback({"progress": .5, "frame_index": 2})
        return {"metadata": {"model_name": "API test fixture"}, "frames": [],
                "events": [{"timestamp": .2, "track_id": 1, "direction": -1}], "output_video": None}


class APITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "data/raw").mkdir(parents=True)
        self.video = self.root / "data/raw/source.mp4"
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
        self.assertTrue(writer.isOpened())
        for i in range(6):
            frame = np.zeros((48, 64, 3), np.uint8)
            cv2.rectangle(frame, (i*4, 8), (i*4+8, 40), (240,240,240), -1)
            writer.write(frame)
        writer.release()
        self.app = create_app(self.root, processor_factory=FixtureProcessor)
        self.client = TestClient(self.app)
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None,None,None)
        self.temp.cleanup()

    def source(self):
        response = self.client.get('/api/samples')
        self.assertEqual(response.status_code,200)
        videos = response.json()['videos']
        self.assertEqual(len(videos),1)
        return videos[0]

    def test_sample_metadata_and_stream_are_actual(self):
        sample = self.source()
        self.assertEqual((sample['width'],sample['height'],sample['frame_count']),(64,48,6))
        self.assertAlmostEqual(sample['duration'],.6)
        response = self.client.get(sample['url'])
        self.assertEqual(response.content,self.video.read_bytes())
        self.assertNotIn(str(self.root), json.dumps(sample))

    def test_job_calls_processor_and_exports_events(self):
        sample = self.source()
        payload = {'video_id':sample['id'],'detector_mode':'opencv','config':{'detection_threshold':.5}}
        response = self.client.post('/api/jobs',json=payload)
        self.assertEqual(response.status_code,202)
        job_id = response.json()['id']
        deadline=time.monotonic()+5
        while time.monotonic()<deadline:
            status=self.client.get(f'/api/jobs/{job_id}').json()
            if status['status'] in {'completed','failed'}:
                break
            time.sleep(.02)
        self.assertEqual(status['status'],'completed',status)
        result=self.client.get(status['result_url']).json()
        self.assertEqual(result['events'][0]['track_id'],1)
        self.assertEqual(result['metadata']['width'],64)
        self.assertEqual(result['detector_mode'],'opencv')
        self.assertEqual(FixtureProcessor.calls[-1][1],'opencv')
        self.assertEqual(FixtureProcessor.calls[-1][2]['detection_threshold'],.5)
        exported=self.client.get(f'/api/jobs/{job_id}/export/csv')
        self.assertEqual(exported.status_code,200)
        self.assertIn('timestamp',exported.text)
        self.assertIn('0.2',exported.text)
        self.assertEqual(self.client.get(f'/api/jobs/{job_id}/video').status_code,404)

    def test_config_rejects_invalid_geometry(self):
        sample=self.source()
        for config in ({'roi':[.9,0,.4,1]}, {'roi':[0,0,0,1]},
                       {'line':{'a':[.5,.5],'b':[.5,.5]}}, {'line':{'direction':0}},
                       {'tracking':{'max_lost_s':-1}}):
            with self.subTest(config=config):
                response=self.client.post('/api/jobs',json={'video_id':sample['id'],'config':config})
                self.assertEqual(response.status_code,422)

    def test_upload_validates_video_and_hides_user_path(self):
        response=self.client.post('/api/upload',files={'file':('../../somewhere/test.mp4',self.video.read_bytes(),'video/mp4')})
        self.assertEqual(response.status_code,201,response.text)
        info=response.json()
        self.assertEqual(info['name'],'test.mp4')
        self.assertEqual(info['width'],64)
        self.assertNotIn('path',info)
        self.assertEqual(len(list((self.root/'data/uploads').glob('*.mp4'))),1)
        self.assertFalse((self.root/'somewhere').exists())
        self.assertEqual(self.client.get(info['url']).content,self.video.read_bytes())

    def test_invalid_upload_is_removed(self):
        for name,data,expected in [('file.txt',b'not a video',415),('empty.mp4',b'',400),('invalid.mp4',b'bad video',422)]:
            response=self.client.post('/api/upload',files={'file':(name,data)})
            self.assertEqual(response.status_code,expected,response.text)
        self.assertEqual(list((self.root/'data/uploads').glob('*')),[])

    def test_upload_size_limit_is_enforced(self):
        tiny_app=create_app(self.root,processor_factory=FixtureProcessor,max_upload_bytes=32)
        with TestClient(tiny_app) as client:
            response=client.post('/api/upload',files={'file':('oversize.mp4',self.video.read_bytes())})
            self.assertEqual(response.status_code,413)
        self.assertEqual(list((self.root/'data/uploads').glob('*')),[])

    def test_no_arbitrary_files_and_cross_origin_writes(self):
        self.assertEqual(self.client.get('/api/media/unknown').status_code,404)
        self.assertEqual(self.client.post('/api/jobs',json={'video_id':'../../secret'}).status_code,422)
        self.assertEqual(self.client.get('/api/health',headers={'host':'example.com'}).status_code,403)
        self.assertEqual(self.client.post('/api/jobs',headers={'origin':'https://example.com'},json={'video_id':'nope'}).status_code,403)

    def test_per_video_recommended_config_is_returned(self):
        (self.root / 'configs').mkdir()
        (self.root / 'configs/source.json').write_text(json.dumps({
            'roi': [0.1, 0.2, 0.8, 0.6],
            'line': {'a': [0.34, 0.25], 'b': [0.34, 0.9], 'direction': 1},
            'source_credit': 'Integration test fixture',
            'model_thresholds': {'overflow': 0.25, 'yolox': 0.4},
        }))
        sample = self.source()
        self.assertEqual(sample['recommended_config']['line']['direction'], 1)
        self.assertEqual(sample['recommended_config']['roi'], [0.1, 0.2, 0.8, 0.6])
        self.assertEqual(sample['recommended_config']['source_credit'], 'Integration test fixture')
        self.assertEqual(sample['recommended_config']['model_thresholds'], {'overflow': 0.25, 'yolox': 0.4})

    def test_job_attribution_uses_source_and_never_previous_sample(self):
        (self.root / 'configs').mkdir()
        config_path = self.root / 'configs/source.json'
        canonical = {'source_credit': 'Known author', 'source_url': 'https://example.org/source',
                     'license_url': 'https://creativecommons.org/licenses/by/3.0/'}
        config_path.write_text(json.dumps(canonical))
        sample = self.source()
        uploaded = self.client.post('/api/upload', files={
            'file': ('source.mp4', self.video.read_bytes(), 'video/mp4')}).json()
        self.assertNotIn('recommended_config', uploaded)
        for source, expected, remove_config in (
            (sample, canonical, False), (uploaded, {}, False), (sample, {}, True),
        ):
            with self.subTest(uploaded=source.get('uploaded'), remove_config=remove_config):
                if remove_config:
                    config_path.unlink()
                user_settings = {'roi': [.1,.2,.8,.6], 'detection_threshold': .6,
                                 'source_credit': 'Previous source author',
                                 'source_url': 'https://example.org/previous',
                                 'license_url': 'https://example.org/wrong-license'}
                response = self.client.post('/api/jobs', json={
                    'video_id': source['id'], 'detector_mode': 'opencv', 'config': user_settings})
                self.assertEqual(response.status_code, 202, response.text)
                job_id = response.json()['id']
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    status = self.client.get(f'/api/jobs/{job_id}').json()
                    if status['status'] in {'completed', 'failed'}:
                        break
                    time.sleep(.02)
                self.assertEqual(status['status'], 'completed', status)
                result = self.client.get(status['result_url']).json()
                actual = FixtureProcessor.calls[-1][2]
                for key in canonical:
                    if key in expected:
                        self.assertEqual(actual[key], expected[key])
                        self.assertEqual(result['config'][key], expected[key])
                    else:
                        self.assertNotIn(key, actual)
                        self.assertNotIn(key, result['config'])
                self.assertEqual(actual['roi'], [.1,.2,.8,.6])
                self.assertEqual(actual['detection_threshold'], .6)

    def test_system_metrics_do_not_invent_gpu_utilization(self):
        result=self.client.get('/api/system').json()
        self.assertIsNone(result['gpu_percent'])
        self.assertGreater(result['memory_mb'],0)
        self.assertGreaterEqual(result['cpu_percent'],0)
        self.assertLessEqual(result['cpu_percent'],100)


if __name__=='__main__':
    unittest.main()

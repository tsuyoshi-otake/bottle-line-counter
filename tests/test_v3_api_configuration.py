"""The compact release must select the compact model without a legacy fallback."""
import json

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.main import JobRequest, create_app


def test_v3_config_precedes_existing_v2_and_limits_compact_bundle_modes(tmp_path):
    raw = tmp_path / 'data/raw'
    raw.mkdir(parents=True)
    writer = cv2.VideoWriter(str(raw / 'capping.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10, (64, 48))
    assert writer.isOpened()
    writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()
    legacy = tmp_path / 'configs/v2'
    compact = tmp_path / 'configs/v3'
    legacy.mkdir(parents=True)
    compact.mkdir(parents=True)
    (legacy / 'default.json').write_text(json.dumps({'detector_mode': 'standard_v2'}))
    (legacy / 'capping_primary.json').write_text(json.dumps({'detector_mode': 'standard_v2'}))
    config = {
        'detector_mode': 'tiny5k', 'detection_threshold': .3,
        'model_paths': {'tiny5k': 'models/v3/calibrated/example.bin'},
        'enabled_modes': ['tiny5k', 'opencv'],
    }
    for name in ('default.json', 'capping_primary.json'):
        (compact / name).write_text(json.dumps(config))
    with TestClient(create_app(tmp_path)) as client:
        defaults = client.get('/api/config').json()
        source = client.get('/api/samples').json()['videos'][0]
    assert defaults['config']['detector_mode'] == 'tiny5k'
    assert [item['id'] for item in defaults['modes']] == ['tiny5k', 'opencv']
    assert source['recommended_config']['model_paths'] == config['model_paths']
    assert source['recommended_config']['detection_threshold'] == .3


def test_api_accepts_compact_modes():
    for mode in ('tiny5k', 'tiny5k_features'):
        assert JobRequest(video_id='sample', detector_mode=mode).detector_mode == mode


def test_missing_compact_model_fails_without_loading_legacy_weights(tmp_path):
    from src.inference.pipeline import create_detector
    import pytest
    for mode in ('tiny5k', 'tiny5k_features'):
        with pytest.raises(FileNotFoundError):
            create_detector(mode, {'model_paths': {mode: str(tmp_path / 'missing.bin')}})


def test_video_using_sample_filename_does_not_inherit_sample_information(tmp_path):
    from backend.media_config import CAPPING_URL
    from scripts.run_video import resolve_config

    source = tmp_path / 'data/raw/capping.mp4'
    source.parent.mkdir(parents=True)
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'mp4v'), 10, (64, 48))
    assert writer.isOpened()
    writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()

    directory = tmp_path / 'configs/v3'
    directory.mkdir(parents=True)
    config = {
        'source_url': CAPPING_URL,
        'source_credit': 'demo source',
        'license_url': 'https://creativecommons.org/licenses/by/3.0/',
        'status': 'same-recording adaptation',
        'roi': [0, .2, .8, .6],
        'detector_mode': 'tiny5k',
        'enabled_modes': ['tiny5k', 'opencv'],
        'model_paths': {'tiny5k': 'models/v3/absent.bin'},
    }
    primary = directory / 'capping_primary.json'
    for path in (primary, directory / 'default.json'):
        path.write_text(json.dumps(config))

    with TestClient(create_app(tmp_path)) as client:
        defaults = client.get('/api/config').json()
        sample = client.get('/api/samples').json()['videos'][0]
    assert 'recommended_config' not in sample
    assert defaults['config']['roi'] == [0, 0, 1, 1]
    assert defaults['modes'][0]['available'] is False
    cli = resolve_config(source, primary)
    assert cli['roi'] == config['roi']  # Respect explicitly selected geometry.
    for settings in (defaults['config'], cli):
        assert {'source_url', 'source_credit', 'license_url', 'status'}.isdisjoint(settings)

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import colab_client
from remote import sha


def test_usage():
    with patch.object(colab_client, 'cli') as cli:
        assert colab_client.main(['usage'], None) == 0
        cli.assert_called_once_with('usage')


def test_invalid_run(tmp_path):
    with pytest.raises(ValueError, match='invalid run ID'):
        colab_client.main(['status', '../other'], SimpleNamespace(STATE=tmp_path))


def test_verify(tmp_path):
    output = tmp_path / 'output'
    files = output / 'files'
    files.mkdir(parents=True)
    artifact = files / 'result.txt'
    artifact.write_text('result')
    record = {'id': 'example', 'source_sha256': 'snapshot'}
    (output / 'run.json').write_text(json.dumps(record))
    (output / 'manifest.json').write_text(json.dumps({'result.txt': sha(artifact)}))
    colab_client.verify(tmp_path, record)
    artifact.write_text('corrupted')
    with pytest.raises(ValueError, match='output hash mismatch'):
        colab_client.verify(tmp_path, record)

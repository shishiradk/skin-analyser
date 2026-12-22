import io
import json
import urllib.error
from unittest.mock import patch
import pytest
from serve.monitor import check


class Response(io.BytesIO):
    status = 200


def test_monitor_checks_site_and_model_readiness_separately():
    with patch('urllib.request.urlopen', side_effect=[Response(b'website'),
              Response(b'{"status":"ok"}'), urllib.error.HTTPError('url', 503, 'private', {}, None)]):
        result = check('https://skin.example')
    assert result['checks']['website']['ok']
    assert result['checks']['process']['ok']
    assert not result['ok']
    assert result['checks']['inference']['http_status'] == 503
    assert 'private' not in json.dumps(result)


@pytest.mark.parametrize('origin', ['file:///etc/passwd', 'https://user:secret@example.com',
                                  'https://example.com/?token=secret', 'https://example.com/path'])
def test_monitor_rejects_credentials_and_non_origins(origin):
    with pytest.raises(ValueError):
        check(origin)

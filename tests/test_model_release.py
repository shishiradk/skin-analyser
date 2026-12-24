from serve.model_release import fingerprint


def test_model_fingerprint_changes_when_weight_bytes_change(tmp_path):
    assert fingerprint(tmp_path)=='unversioned'
    path=tmp_path/'model.pt';path.write_bytes(b'weights-v1')
    first=fingerprint(tmp_path)
    assert first.startswith('bundle-')
    assert fingerprint(tmp_path)==first
    path.write_bytes(b'weights-v2')
    assert fingerprint(tmp_path)!=first

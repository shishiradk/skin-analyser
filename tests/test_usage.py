"""Daily scan counts for the admin page (serve/usage.py)."""
import sqlite3
import time

import numpy as np

from tests.conftest import FakeAnalyzer, png_bytes

APP, WEB = 'Dart/3.9 (dart:io)', 'Mozilla/5.0 (Linux; Android 16)'


def fresh(make_client):
    make_client()
    from serve import accounts, usage
    usage._open.clear()
    return usage, accounts


def result(**changes):
    from serve import schema
    raw = FakeAnalyzer().analyze(np.zeros((64, 64, 3), dtype=np.uint8))
    out = schema.normalise(raw)
    return {**out, **changes}


def test_each_scan_is_counted_once_by_source_and_outcome(make_client):
    usage, _ = fresh(make_client)
    for scan_id, agent in (('a', APP), ('b', APP), ('c', WEB), ('d', None), ('e', WEB)):
        usage.started(scan_id, agent)
    usage.finished('a', result())
    usage.finished('b', result(face_detected=False))
    usage.finished('c', result(image_quality={'usable': False}))
    usage.failed('d')
    usage.refused('e')
    usage.failed('a')                  # the queue reports a failure after a finish that raised
    usage.finished('unknown', result())
    s = usage.summary()
    assert {k: v for k, v in s['last_7'].items() if k != 'avg_seconds'} == {
        'total': 5, 'app': 2, 'web': 2, 'other': 1,
        'ok': 1, 'no_face': 1, 'poor_photo': 1, 'error': 1, 'busy': 1}
    assert len(s['days']) == 30 and s['days'][-1]['total'] == 5 and s['days'][0]['total'] == 0


def test_days_follow_nepal_and_old_ones_leave_the_window_then_the_table(make_client, monkeypatch):
    usage, accounts = fresh(make_client)
    # 18:14 and 18:16 UTC on 29 December are either side of midnight in Nepal
    for scan_id, at in (('a', 1798568040), ('b', 1798568160)):
        monkeypatch.setattr(usage.time, 'time', lambda at=at: at)
        usage.started(scan_id, APP)
        usage.finished(scan_id, result())
    assert [(d['day'], d['total']) for d in usage.summary()['days'][-2:]] == [('2026-12-29', 1), ('2026-12-30', 1)]
    later = 1798568160 + 10 * 86400
    s = usage.summary(now=later)
    assert s['last_7']['total'] == 0 and s['last_30']['total'] == 2
    monkeypatch.setattr(usage.time, 'time', lambda: 1798568160 + 500 * 86400)
    usage.started('c', APP)
    usage.failed('c')
    with accounts.connection() as db:
        assert db.execute('SELECT count(*) FROM daily_usage').fetchone()[0] == 1


def test_average_time_leaves_out_refused_scans(make_client, monkeypatch):
    usage, _ = fresh(make_client)
    clock = [time.time()]
    monkeypatch.setattr(usage.time, 'time', lambda: clock[0])
    usage.started('a', APP)
    usage.started('b', APP)
    usage.refused('b')
    clock[0] += 8
    usage.finished('a', result())
    assert usage.summary()['last_7']['avg_seconds'] == 8.0


def test_only_counts_are_written(make_client):
    usage, accounts = fresh(make_client)
    usage.started('secret-scan-id', APP)
    usage.finished('secret-scan-id', result())
    with accounts.connection() as db:
        rows = [tuple(r) for r in db.execute('SELECT * FROM daily_usage')]
        columns = [r['name'] for r in db.execute('PRAGMA table_info(daily_usage)')]
    assert columns == ['day', 'source', 'outcome', 'scans', 'seconds']
    assert len(rows) == 1 and 'secret-scan-id' not in str(rows)


def test_a_count_that_fails_does_not_stop_the_scan(make_client, monkeypatch):
    usage, _ = fresh(make_client)

    def broken(*_):
        raise sqlite3.OperationalError('disk full')
    monkeypatch.setattr(usage, '_add', broken)
    usage.started('a', APP)
    usage.finished('a', result())


def test_scans_sent_to_the_server_are_counted(make_client, monkeypatch):
    broken, works = [], FakeAnalyzer.analyze

    def analyze(self, image):
        if broken:
            raise RuntimeError('model failed')
        return works(self, image)
    monkeypatch.setattr(FakeAnalyzer, 'analyze', analyze)     # before the queue takes hold of it
    client = make_client(env={'MAX_QUEUE': '1'}, delay=0.4)
    from serve import usage
    photo = {'file': ('face.png', png_bytes(), 'image/png')}

    def send(agent):
        return client.post('/v2/scans', files=photo, headers={'User-Agent': agent}).status_code

    def counted(total):
        for _ in range(200):
            seen = usage.summary()['last_7']
            if seen['total'] >= total:
                return seen
            time.sleep(0.05)
        raise AssertionError(f'only {seen["total"]} of {total} scans were counted')

    codes = [send(agent) for agent in (APP, WEB, WEB, WEB)]
    assert codes[0] == 202 and 429 in codes
    seen = counted(4)
    assert (seen['total'], seen['app'], seen['web']) == (4, 1, 3)
    assert (seen['ok'], seen['busy'], seen['error']) == (codes.count(202), codes.count(429), 0)

    broken.append(True)
    assert send(APP) == 202
    assert counted(5)['error'] == 1

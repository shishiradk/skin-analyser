import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:skin_analyser/api/client.dart';
import 'package:skin_analyser/api/models.dart';

import 'helpers.dart';

http.Response json(Object body, [int status = 200, Map<String, String> headers = const {}]) =>
    http.Response(jsonEncode(body), status, headers: {'content-type': 'application/json', ...headers});

void main() {
  test('submit sends the photo, key, subject id and only known tags', () async {
    late http.BaseRequest seen;
    String? body;
    final client = SkinApiClient(
      baseUrl: 'https://api.example/',
      apiKey: 'k1',
      httpClient: MockClient((req) async {
        seen = req;
        body = req.body;
        return json({'scan_id': 'abc', 'status': 'pending', 'queue': {'ahead': 1, 'eta_seconds': 10.2}}, 202);
      }),
    );
    final r = await client.submitScan(utf8.encode('jpeg'), subjectId: 'sub1', tags: ['stress', 'nonsense', 'travel']);
    expect(r.scanId, 'abc');
    expect(r.queue.ahead, 1);
    expect(seen.url.toString(), 'https://api.example/v2/scans');
    expect(seen.headers['X-API-Key'], 'k1');
    expect(body, contains('name="subject_id"'));
    expect(body, contains('stress,travel'));
    expect(body, isNot(contains('nonsense')));
    expect(body, contains('name="file"'));
  });

  test('a server without history gets the scan again without the subject id', () async {
    final bodies = <String>[];
    final client = SkinApiClient(
      baseUrl: 'https://api.example',
      httpClient: MockClient((req) async {
        bodies.add(req.body);
        if (bodies.length == 1) return json({'detail': 'Subject history is disabled. Use anonymous scans.'}, 403);
        return json({'scan_id': 'abc', 'status': 'pending', 'queue': {'ahead': 0}}, 202);
      }),
    );
    final r = await client.submitScan(utf8.encode('jpeg'), subjectId: 'sub1', tags: ['stress']);
    expect(r.scanId, 'abc');
    expect(r.historyOff, isTrue);
    expect(bodies, hasLength(2));
    expect(bodies.last, isNot(contains('subject_id')));
    expect(bodies.last, contains('name="file"'));
  });

  test('any other 403 is not retried', () async {
    var calls = 0;
    final client = SkinApiClient(
      baseUrl: 'https://api.example',
      httpClient: MockClient((req) async {
        calls++;
        return json({'detail': 'forbidden'}, 403);
      }),
    );
    await expectLater(client.submitScan(utf8.encode('jpeg'), subjectId: 'sub1'), throwsA(isA<ApiException>()));
    expect(calls, 1);
  });

  test('watchScan polls the same id until ready and waits out a 429', () async {
    var calls = 0;
    final client = SkinApiClient(
      baseUrl: 'https://api.example',
      httpClient: MockClient((req) async {
        expect(req.url.path, '/v2/scans/abc');
        calls++;
        if (calls == 1) return json({'scan_id': 'abc', 'status': 'pending', 'queue': {'ahead': 0, 'running': true}});
        if (calls == 2) return json({'detail': 'slow down'}, 429, {'retry-after': '0'});
        return json(fixture('scan_ready')..['scan_id'] = 'abc');
      }),
    );
    final polls = await client.watchScan('abc', every: Duration.zero).toList();
    expect(polls.map((p) => p.status), [ScanStatus.pending, ScanStatus.ready]);
    expect(calls, 3);
    expect(polls.last.result!.metric('acne'), isNotNull);
  });

  test('errors carry status, friendly text and the request id', () async {
    final client = SkinApiClient(
      baseUrl: 'https://api.example',
      httpClient: MockClient((req) async => json({'detail': 'bad key'}, 401, {'x-request-id': 'rid-9'})),
    );
    try {
      await client.pollScan('abc');
      fail('expected an error');
    } on ApiException catch (e) {
      expect(e.isAuth, isTrue);
      expect(e.requestId, 'rid-9');
      expect(e.message, 'bad key');
      expect(e.friendly, contains('API key'));
    }
  });

  test('network failure becomes status 0', () async {
    final client = SkinApiClient(
      baseUrl: 'https://api.example',
      httpClient: MockClient((req) async => throw http.ClientException('no route')),
    );
    expect(() => client.health(), throwsA(isA<ApiException>().having((e) => e.statusCode, 'status', 0)));
  });

  test('ingredient check posts JSON with scan id and routine', () async {
    late Map body;
    final client = SkinApiClient(
      baseUrl: 'https://api.example',
      httpClient: MockClient((req) async {
        expect(req.url.path, '/v2/ingredients/check');
        body = jsonDecode(req.body) as Map;
        return json(fixture('ingredients_check'));
      }),
    );
    final r = await client.checkIngredients('Aqua, Niacinamide', routine: 'adapalene', scanId: 's1');
    expect(body, {'ingredients': 'Aqua, Niacinamide', 'routine': 'adapalene', 'scan_id': 's1', 'skin_answers': <String, String>{}},
        reason: 'empty answers tell the server not to use the ones sent with the scan');
    expect(r.flags, isNotEmpty);
  });

  test('precheck sends the real long side and delete hits the subject', () async {
    final paths = <String>[];
    final client = SkinApiClient(
      baseUrl: 'https://api.example',
      httpClient: MockClient((req) async {
        paths.add('${req.method} ${req.url.path}');
        if (req.url.path == '/v2/precheck') {
          expect(req.body, contains('source_long_side'));
          return json({'ready': true, 'hint': null, 'hints': [], 'ids': []});
        }
        return json({'subject_id': 'sub 1', 'deleted': 3, 'status': 'erased'});
      }),
    );
    expect((await client.precheck(utf8.encode('f'), sourceLongSide: 1920)).ready, isTrue);
    expect((await client.deleteSubject('sub 1'))['status'], 'erased');
    expect(paths, ['POST /v2/precheck', 'DELETE /v2/subjects/sub%201']);
  });
}

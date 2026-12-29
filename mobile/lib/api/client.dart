import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:http/http.dart' as http;

import 'models.dart';

/// Raised for any non-2xx answer. [requestId] is the server's X-Request-ID: show it on
/// error screens so a report can be matched to a server log line (API.md).
class ApiException implements Exception {
  ApiException(this.statusCode, this.message, {this.requestId, this.retryAfter});
  final int statusCode;
  final String message;
  final String? requestId;
  final Duration? retryAfter;

  bool get isAuth => statusCode == 401;
  bool get isBusy => statusCode == 429;
  /// The server keeps no subject history and refuses scans that carry a subject_id.
  bool get isHistoryOff => statusCode == 403 && message.startsWith('Subject history is disabled');
  bool get isExpired => statusCode == 404;
  bool get isUnavailable => statusCode == 503;

  /// One plain sentence for the person using the app.
  String get friendly => switch (statusCode) {
        0 => 'Could not reach the server. Check the address in Settings and your connection.',
        400 => 'That file is not a photo the server can read.',
        401 => 'The API key is missing or wrong. Fix it in Settings.',
        404 => 'This scan has expired. Results are kept for 30 minutes.',
        413 => 'That photo is too large. Try again with a smaller one.',
        429 => 'The server is busy. Trying again shortly.',
        503 => 'The service is unavailable right now. Try again later.',
        _ => 'Something went wrong ($statusCode).',
      };

  @override
  String toString() => 'ApiException($statusCode, $message, request $requestId)';
}

/// Client for the v2 API in serve/api.py. Base URL and key are settings, never hard-coded.
class SkinApiClient {
  SkinApiClient({required String baseUrl, this.apiKey, http.Client? httpClient, this.timeout = const Duration(seconds: 30)})
      : baseUrl = baseUrl.endsWith('/') ? baseUrl.substring(0, baseUrl.length - 1) : baseUrl,
        _http = httpClient ?? http.Client();

  final String baseUrl;
  final String? apiKey;
  final Duration timeout;
  final http.Client _http;

  /// The fixed diary vocabulary of POST /v2/scans `tags` (serve/progress.py DIARY_TAGS).
  static const diaryTags = [
    'poor_sleep',
    'stress',
    'new_product',
    'period',
    'travel',
    'diet_change',
    'sun_exposure',
    'exercise',
  ];

  Uri _u(String path) => Uri.parse('$baseUrl$path');

  Map<String, String> get _headers => {
        if (apiKey != null && apiKey!.isNotEmpty) 'X-API-Key': apiKey!,
        'Accept': 'application/json',
      };

  Future<Json> _send(Future<http.Response> Function() call) async {
    final http.Response res;
    try {
      res = await call().timeout(timeout);
    } on TimeoutException {
      throw ApiException(0, 'timed out');
    } on http.ClientException catch (e) {
      throw ApiException(0, e.message);
    }
    final rid = res.headers['x-request-id'];
    if (res.statusCode < 200 || res.statusCode >= 300) {
      final ra = int.tryParse(res.headers['retry-after'] ?? '');
      String msg = res.reasonPhrase ?? 'HTTP ${res.statusCode}';
      try {
        final body = jsonDecode(utf8.decode(res.bodyBytes));
        if (body is Map && body['detail'] != null) msg = body['detail'].toString();
      } catch (_) {}
      throw ApiException(res.statusCode, msg,
          requestId: rid, retryAfter: ra == null ? null : Duration(seconds: ra));
    }
    final decoded = jsonDecode(utf8.decode(res.bodyBytes));
    return decoded is Map ? decoded.cast<String, dynamic>() : {'items': decoded};
  }

  Future<http.Response> _multipart(String path, Map<String, String> fields, Uint8List file, String filename) async {
    final req = http.MultipartRequest('POST', _u(path))
      ..headers.addAll(_headers)
      ..fields.addAll(fields)
      ..files.add(http.MultipartFile.fromBytes('file', file, filename: filename));
    return http.Response.fromStream(await _http.send(req));
  }

  /// GET /health. Open without a key; use it to test the base URL in Settings.
  Future<Json> health() => _send(() => _http.get(_u('/health'), headers: _headers));

  /// GET /v2/queue: show "server is busy" before the person taps.
  Future<Json> queue() => _send(() => _http.get(_u('/v2/queue'), headers: _headers));

  /// POST /v2/scans -> scan id and queue position. If the server keeps no history, the scan is
  /// sent again without the subject id and [historyOff] is true: no server copy was made.
  Future<({String scanId, QueueInfo queue, bool historyOff})> submitScan(
    Uint8List jpeg, {
    String? subjectId,
    List<String> tags = const [],
    Map<String, String> skinAnswers = const {},
  }) async {
    final anonymous = <String, String>{if (skinAnswers.isNotEmpty) 'skin_answers': jsonEncode(skinAnswers)};
    final fields = <String, String>{
      if (subjectId != null && subjectId.isNotEmpty) 'subject_id': subjectId,
      if (tags.isNotEmpty) 'tags': tags.where(diaryTags.contains).join(','),
      ...anonymous,
    };
    Json j;
    var historyOff = false;
    try {
      j = await _send(() => _multipart('/v2/scans', fields, jpeg, 'scan.jpg'));
    } on ApiException catch (e) {
      if (!e.isHistoryOff || !fields.containsKey('subject_id')) rethrow;
      historyOff = true;
      j = await _send(() => _multipart('/v2/scans', anonymous, jpeg, 'scan.jpg'));
    }
    final id = j['scan_id'];
    if (id is! String || id.isEmpty) throw ApiException(502, 'the server answered without a scan id');
    return (scanId: id, queue: QueueInfo.fromJson(j['queue']), historyOff: historyOff);
  }

  /// GET /v2/scans/{id}. 404 means unknown or expired (30 minutes).
  Future<ScanPoll> pollScan(String scanId) async =>
      ScanPoll.fromJson(await _send(() => _http.get(_u('/v2/scans/$scanId'), headers: _headers)));

  /// Polls one scan until it is ready or failed. Never resubmits (API.md: a resubmit goes
  /// to the back of the line). A 429 while polling waits Retry-After and carries on.
  Stream<ScanPoll> watchScan(String scanId, {Duration every = const Duration(milliseconds: 1500), Duration giveUpAfter = const Duration(minutes: 5)}) async* {
    final start = DateTime.now();
    while (true) {
      ScanPoll p;
      try {
        p = await pollScan(scanId);
      } on ApiException catch (e) {
        if (e.isBusy) {
          await Future<void>.delayed(e.retryAfter ?? const Duration(seconds: 3));
          continue;
        }
        rethrow;
      }
      yield p;
      if (p.status != ScanStatus.pending) return;
      if (DateTime.now().difference(start) > giveUpAfter) {
        throw ApiException(0, 'gave up waiting for the scan');
      }
      await Future<void>.delayed(every);
    }
  }

  /// POST /v2/precheck with a downscaled preview frame. Stores nothing, no queue.
  Future<Precheck> precheck(Uint8List jpeg, {int? sourceLongSide}) async => Precheck.fromJson(await _send(
      () => _multipart('/v2/precheck', {if (sourceLongSide != null) 'source_long_side': '$sourceLongSide'}, jpeg, 'frame.jpg')));

  Future<Json> _postJson(String path, Json body) =>
      _send(() => _http.post(_u(path), headers: {..._headers, 'Content-Type': 'application/json'}, body: jsonEncode(body)));

  /// POST /v2/ingredients/check. With a scan id still held (30 min) cautions are tailored, and
  /// with skin answers they also fit the person's own skin type. Empty answers are sent too: left
  /// out, the server would use the ones that came with the scan, which may since be removed.
  Future<IngredientCheck> checkIngredients(String ingredients,
          {String? routine, String? scanId, Map<String, String> skinAnswers = const {}}) async =>
      IngredientCheck.fromJson(await _postJson('/v2/ingredients/check', {
        'ingredients': ingredients,
        if (routine != null && routine.isNotEmpty) 'routine': routine,
        'scan_id': ?scanId,
        'skin_answers': skinAnswers,
      }));

  /// GET /v2/skin-questions, or null on a server that does not have them yet.
  Future<SkinQuestions?> skinQuestions() async {
    try {
      return SkinQuestions.fromJson(await _send(() => _http.get(_u('/v2/skin-questions'), headers: _headers)));
    } on ApiException catch (e) {
      if (e.statusCode == 404) return null;
      rethrow;
    }
  }

  /// POST /v2/routine: the `recommendations` for these answers, without a new scan. [result] is
  /// the saved result without its overlays; the server reads it once the scan has expired there.
  Future<Json> routine(Map<String, String> skinAnswers, {String? scanId, required Json result}) async {
    final j = await _postJson('/v2/routine', {'skin_answers': skinAnswers, 'scan_id': ?scanId, 'result': result});
    final rec = j['recommendations'];
    if (rec is! Map) throw ApiException(502, 'the server answered without a routine');
    return rec.cast<String, dynamic>();
  }

  /// GET /v2/subjects/{id}/progress (server copy; the app also keeps its own history).
  Future<Json> progress(String subjectId) =>
      _send(() => _http.get(_u('/v2/subjects/${Uri.encodeComponent(subjectId)}/progress'), headers: _headers));

  /// GET /v2/subjects/{id}/export: "what do you have on me".
  Future<Json> export(String subjectId) =>
      _send(() => _http.get(_u('/v2/subjects/${Uri.encodeComponent(subjectId)}/export'), headers: _headers));

  /// DELETE /v2/subjects/{id}: erases every stored row for this subject. Irreversible.
  Future<Json> deleteSubject(String subjectId) =>
      _send(() => _http.delete(_u('/v2/subjects/${Uri.encodeComponent(subjectId)}'), headers: _headers));

  /// GET /v2/metrics: what each metric is and what the API does not measure.
  Future<Json> metrics() => _send(() => _http.get(_u('/v2/metrics'), headers: _headers));

  void close() => _http.close();
}

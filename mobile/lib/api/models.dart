// Typed views over the v2 API responses documented in docs/API.md.
//
// Parsing is lenient on purpose: the API promises that fields may be added but never
// removed or renamed, and that new metric types may appear. Unknown fields are kept in
// `raw`, unknown metric types parse as MetricType.unknown and the UI skips them.

typedef Json = Map<String, dynamic>;

Json _map(Object? v) => v is Map ? v.cast<String, dynamic>() : <String, dynamic>{};
List<dynamic> _list(Object? v) => v is List ? v : const [];
double? _num(Object? v) => v is num ? v.toDouble() : null;
String? _str(Object? v) => v is String ? v : null;
bool _bool(Object? v, [bool fallback = false]) => v is bool ? v : fallback;

/// 202 answer to POST /v2/scans, and the `queue` block of a pending poll.
class QueueInfo {
  const QueueInfo({this.ahead = 0, this.etaSeconds, this.running = false});
  final int ahead;
  final double? etaSeconds;
  final bool running;

  factory QueueInfo.fromJson(Object? json) {
    final j = _map(json);
    return QueueInfo(
      ahead: (j['ahead'] as num?)?.toInt() ?? 0,
      etaSeconds: _num(j['eta_seconds']),
      running: _bool(j['running']),
    );
  }
}

enum ScanStatus { pending, ready, failed }

/// One answer to GET /v2/scans/{scan_id}.
class ScanPoll {
  ScanPoll({required this.scanId, required this.status, this.queue, this.result, this.error});
  final String scanId;
  final ScanStatus status;
  final QueueInfo? queue;
  final ScanResult? result;
  final String? error;

  factory ScanPoll.fromJson(Json j) {
    final s = j['status'];
    final status = s == 'ready'
        ? ScanStatus.ready
        : s == 'failed'
            ? ScanStatus.failed
            : ScanStatus.pending;
    return ScanPoll(
      scanId: _str(j['scan_id']) ?? '',
      status: status,
      queue: j['queue'] == null ? null : QueueInfo.fromJson(j['queue']),
      result: status == ScanStatus.ready && j['result'] is Map
          ? ScanResult.fromJson(_map(j['result']), scanId: _str(j['scan_id']))
          : null,
      error: _str(j['error']),
    );
  }
}

class QualityCheck {
  const QualityCheck({required this.id, required this.label, required this.pass, this.hint, this.value});
  final String id;
  final String label;
  final bool pass;
  final String? hint;
  final String? value;

  factory QualityCheck.fromJson(Object? json) {
    final j = _map(json);
    return QualityCheck(
      id: _str(j['id']) ?? '',
      label: _str(j['label']) ?? _str(j['id']) ?? '',
      pass: _bool(j['pass'], true),
      hint: _str(j['hint']),
      value: j['value']?.toString(),
    );
  }
}

class ImageQuality {
  const ImageQuality({this.score, this.usable = true, this.checks = const []});
  final double? score;
  final bool usable;
  final List<QualityCheck> checks;

  /// Retake hints of the checks that failed, in the server's order.
  List<String> get failedHints => [
        for (final c in checks)
          if (!c.pass && (c.hint ?? '').isNotEmpty) c.hint!,
      ];

  factory ImageQuality.fromJson(Object? json) {
    final j = _map(json);
    return ImageQuality(
      score: _num(j['score']),
      usable: _bool(j['usable'], true),
      checks: _list(j['checks']).map(QualityCheck.fromJson).toList(),
    );
  }
}

enum MetricType { severity, classification, scalar, region, beta, unknown }

MetricType _metricType(Object? t) => switch (t) {
      'severity' => MetricType.severity,
      'classification' => MetricType.classification,
      'scalar' => MetricType.scalar,
      'region' => MetricType.region,
      'beta' => MetricType.beta,
      _ => MetricType.unknown,
    };

/// One entry of `result.metrics`. Switch on [type], never on [id] (API.md, "Stability").
class Metric {
  Metric(this.raw)
      : id = _str(raw['id']) ?? '',
        name = _str(raw['name']) ?? _str(raw['id']) ?? '',
        type = _metricType(raw['type']);

  final Json raw;
  final String id;
  final String name;
  final MetricType type;

  /// Which way of scoring made this. API.md: compare scores only when it is the same.
  String? get reader => _str(raw['reader']);

  String? get labelProvenance => _str(raw['label_provenance']);
  String? get basis => _str(raw['basis']);
  double? get confidence => _num(raw['confidence']);
  bool get lowConfidence => _bool(raw['low_confidence']);

  /// severity: 0-100 for a bar. The word to show is [category], never `grade_label`.
  double? get score => _num(raw['score']);
  String? get category => _str(raw['category']) ?? _str(raw['display']);

  /// classification
  String? get label => _str(raw['label']);
  Map<String, double> get probabilities =>
      {for (final e in _map(raw['probabilities']).entries) e.key: _num(e.value) ?? 0};

  /// scalar / beta
  double? get value => _num(raw['value']);
  String? get unit => _str(raw['unit']);
  double? get uncertainty => _num(raw['uncertainty']);
  String? get display => _str(raw['display']);
  bool get validated => _bool(raw['validated'], true);

  /// beta: a model graded it, so [value] is a score from 0 to 100. The other early checks only measure colour.
  bool get graded => type == MetricType.beta && reader != null && value != null;
  String? get measures => _str(raw['measures']);
  String? get limits => _str(raw['limits']);
  String? get reliability => _str(raw['reliability']);

  /// region
  double? get tZonePercent => _num(raw['t_zone_percent_of_face']);

  /// wrinkle only
  double? get coveragePercent => _num(raw['coverage_percent']);
}

class OverlayLayer {
  OverlayLayer({
    required this.id,
    required this.label,
    required this.source,
    required this.bbox,
    required this.png,
    this.percent,
    this.defaultOn = true,
  });
  final String id;
  final String label;
  final String source;

  /// [x1, y1, x2, y2] in [Overlays.imageWidth] x [Overlays.imageHeight] pixels.
  final List<double> bbox;

  /// data:image/png;base64,... White pixels whose alpha channel is the mask.
  final String png;
  final double? percent;
  final bool defaultOn;

  factory OverlayLayer.fromJson(Object? json) {
    final j = _map(json);
    return OverlayLayer(
      id: _str(j['id']) ?? '',
      label: _str(j['label']) ?? _str(j['id']) ?? '',
      source: _str(j['source']) ?? '',
      bbox: _list(j['bbox']).map((e) => _num(e) ?? 0).toList(),
      png: _str(j['png']) ?? '',
      percent: _num(j['percent']),
      defaultOn: _bool(j['default_on'], true),
    );
  }
}

class Overlays {
  Overlays({required this.imageWidth, required this.imageHeight, required this.layers});
  final double imageWidth;
  final double imageHeight;
  final List<OverlayLayer> layers;

  static Overlays? fromJson(Object? json) {
    final j = _map(json);
    final size = _list(j['image_size']);
    if (size.length != 2) return null;
    final layers = _list(j['layers'])
        .map(OverlayLayer.fromJson)
        .where((l) => l.bbox.length == 4 && l.png.startsWith('data:image/png;base64,'))
        .toList();
    return Overlays(
      imageWidth: _num(size[0]) ?? 0,
      imageHeight: _num(size[1]) ?? 0,
      layers: layers,
    );
  }
}

class RoutineStep {
  const RoutineStep({required this.id, required this.name, this.when});
  final String id;
  final String name;
  final String? when;

  factory RoutineStep.fromJson(Object? json) {
    final j = _map(json);
    return RoutineStep(id: _str(j['id']) ?? '', name: _str(j['name']) ?? '', when: _str(j['when']));
  }

  Json toJson() => {'id': id, 'name': name, if (when != null) 'when': when};
}

class IngredientPick {
  const IngredientPick({
    required this.id,
    required this.name,
    this.role,
    this.evidence,
    this.because,
    this.fromMetric,
  });
  final String id;
  final String name;
  final String? role;
  final String? evidence;
  final String? because;
  final String? fromMetric;

  factory IngredientPick.fromJson(Object? json) {
    final j = _map(json);
    return IngredientPick(
      id: _str(j['id']) ?? '',
      name: _str(j['name']) ?? _str(j['id']) ?? '',
      role: _str(j['role']),
      evidence: _str(j['evidence']),
      because: _str(j['because']),
      fromMetric: _str(j['from_metric']),
    );
  }

  Json toJson() => {
        'id': id,
        'name': name,
        'role': role,
        'evidence': evidence,
        'because': because,
        'from_metric': fromMetric,
      };
}

/// One of the optional questions of GET /v2/skin-questions.
class SkinQuestion {
  const SkinQuestion(this.id, this.text);
  final String id;
  final String text;
}

class SkinQuestions {
  const SkinQuestions({this.questions = const [], this.answers = const [], this.note});
  final List<SkinQuestion> questions;

  /// The answers the server accepts: yes, no, not_sure.
  final List<String> answers;
  final String? note;

  factory SkinQuestions.fromJson(Json j) => SkinQuestions(
        questions: [
          for (final q in _list(j['questions']))
            if (q is Map && q['id'] is String && q['text'] is String) SkinQuestion(q['id'] as String, q['text'] as String),
        ],
        answers: _list(j['answers']).whereType<String>().toList(),
        note: _str(j['note']),
      );
}

/// Skin type worked out from the person's own answers, never from the photo.
class SkinTypeFromAnswers {
  const SkinTypeFromAnswers({this.label, this.because, this.answers = const {}});

  /// oily / combination / dry / normal, or null when the answers do not point to one type.
  final String? label;
  final String? because;

  /// The answers this routine was built with.
  final Map<String, String> answers;

  static SkinTypeFromAnswers? fromJson(Object? json) => json is! Map
      ? null
      : SkinTypeFromAnswers(
          label: _str(json['label']),
          because: _str(json['because']),
          answers: {
            for (final e in _map(json['answers']).entries)
              if (e.value is String) e.key: e.value as String,
          },
        );
}

class Recommendations {
  const Recommendations({
    this.status = 'unavailable',
    this.am = const [],
    this.pm = const [],
    this.ingredients = const [],
    this.notUsed = const [],
    this.refer,
    this.disclaimer,
    this.skinType,
  });
  final String status; // ok / retake / unavailable
  final List<RoutineStep> am;
  final List<RoutineStep> pm;
  final List<IngredientPick> ingredients;
  final List<String> notUsed;
  final String? refer;
  final String? disclaimer;
  final SkinTypeFromAnswers? skinType;

  bool get ok => status == 'ok';

  IngredientPick? pickFor(String ingredientId) {
    for (final i in ingredients) {
      if (i.id == ingredientId) return i;
    }
    return null;
  }

  List<IngredientPick> forMetric(String metricId) =>
      ingredients.where((i) => i.fromMetric == metricId).toList();

  factory Recommendations.fromJson(Object? json) {
    final j = _map(json);
    final routine = _map(j['routine']);
    final refer = j['refer'];
    return Recommendations(
      status: _str(j['status']) ?? 'unavailable',
      am: _list(routine['am']).map(RoutineStep.fromJson).toList(),
      pm: _list(routine['pm']).map(RoutineStep.fromJson).toList(),
      ingredients: _list(j['ingredients']).map(IngredientPick.fromJson).toList(),
      notUsed: [
        for (final n in _list(j['not_used']))
          if (n is Map) '${n['metric'] ?? ''}: ${n['reason'] ?? ''}',
      ],
      refer: refer is String
          ? refer
          : refer is Map
              ? (_str(refer['message']) ?? _str(refer['reason']) ?? 'Please see a dermatologist.')
              : null,
      disclaimer: _str(j['disclaimer']),
      skinType: SkinTypeFromAnswers.fromJson(j['skin_type']),
    );
  }
}

/// `result` of a ready scan (schema_version 2.0).
class ScanResult {
  ScanResult({
    required this.raw,
    this.scanId,
    required this.faceDetected,
    required this.quality,
    required this.metrics,
    required this.models,
    required this.abstained,
    required this.recommendations,
    this.overlays,
    this.disclaimer,
  });

  final Json raw;
  final String? scanId;
  final bool faceDetected;
  final ImageQuality quality;

  /// Clear enough to compare with other scans.
  bool get usable => faceDetected && quality.usable;
  final List<Metric> metrics;
  final Map<String, Json> models;
  final Map<String, String> abstained;
  final Recommendations recommendations;
  final Overlays? overlays;
  final String? disclaimer;

  Metric? metric(String id) {
    for (final m in metrics) {
      if (m.id == id) return m;
    }
    return null;
  }

  /// Metrics the app knows how to draw, minus the beta ones.
  List<Metric> get mainMetrics =>
      metrics.where((m) => m.type != MetricType.beta && m.type != MetricType.unknown).toList();
  List<Metric> get betaMetrics => metrics.where((m) => m.type == MetricType.beta).toList();

  /// Model card for a metric; rule-based metrics carry their provenance here.
  Json? card(String id) => models[id];

  String? provenanceFor(Metric m) {
    final own = m.labelProvenance;
    if (own != null && own != 'unknown') return own;
    return _str(card(m.id)?['label_provenance']);
  }

  factory ScanResult.fromJson(Json j, {String? scanId}) => ScanResult(
        raw: j,
        scanId: scanId,
        faceDetected: _bool(j['face_detected'], true),
        quality: ImageQuality.fromJson(j['image_quality']),
        metrics: _list(j['metrics']).whereType<Map>().map((m) => Metric(m.cast<String, dynamic>())).toList(),
        models: {for (final e in _map(j['models']).entries) e.key: _map(e.value)},
        abstained: {for (final e in _map(j['abstained']).entries) e.key: e.value?.toString() ?? ''},
        recommendations: Recommendations.fromJson(j['recommendations']),
        overlays: Overlays.fromJson(j['overlays']),
        disclaimer: _str(j['disclaimer']),
      );
}

/// POST /v2/precheck.
class Precheck {
  const Precheck({required this.ready, this.hint, this.hints = const [], this.ids = const []});
  final bool ready;
  final String? hint;
  final List<String> hints;
  final List<String> ids;

  factory Precheck.fromJson(Json j) => Precheck(
        ready: _bool(j['ready']),
        hint: _str(j['hint']),
        hints: _list(j['hints']).whereType<String>().toList(),
        ids: _list(j['ids']).whereType<String>().toList(),
      );
}

class IngredientFlag {
  const IngredientFlag(this.level, this.message);
  final String level; // caution / info / good
  final String message;
}

/// POST /v2/ingredients/check.
class IngredientCheck {
  const IngredientCheck({
    this.found = const {},
    this.flags = const [],
    this.good = const [],
    this.scanUsed = false,
    this.answersUsed = false,
    this.basis,
  });
  final Map<String, List<String>> found;
  final List<IngredientFlag> flags;
  final List<String> good;
  final bool scanUsed;
  final bool answersUsed;
  final String? basis;

  factory IngredientCheck.fromJson(Json j) => IngredientCheck(
        found: {
          for (final e in _map(j['found']).entries)
            e.key: _list(e.value).map((x) => x.toString()).toList(),
        },
        flags: [
          for (final f in _list(j['flags']))
            if (f is Map) IngredientFlag(_str(f['level']) ?? 'info', _str(f['message']) ?? ''),
        ],
        good: [
          for (final g in _list(j['good']))
            if (g is Map && g['message'] is String) g['message'] as String,
        ],
        scanUsed: _bool(j['scan_used']),
        answersUsed: _bool(j['answers_used']),
        basis: _str(j['basis']),
      );
}

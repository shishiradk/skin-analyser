// Turns API metrics into what a screen shows: a name, a value, a band word and a
// confidence line. Kept free of widgets so it can be unit-tested against real responses.
import '../api/models.dart';
import '../theme/skin_theme.dart';

String capitalise(String s) => s.isEmpty ? s : s[0].toUpperCase() + s.substring(1);

/// Rule-based metrics come back with name == id; give them a readable name. The server adds "(beta)" to
/// the early checks, which the band next to the name already says.
String displayName(Metric m) =>
    m.type != MetricType.beta && m.name.isNotEmpty && m.name != m.id && m.id != 't_zone' ? m.name : metricName(m.id);

String metricName(String id) {
  const names = {
    't_zone': 'T-zone', // the server calls it "T-zone / facial regions"
    'skin_tone': 'Skin tone',
    'under_eye_darkness': 'Dark circles',
    'dark_spots': 'Dark spots',
    'redness': 'Redness',
    'pores': 'Pores',
  };
  return names[id] ?? capitalise(id.replaceAll('_', ' '));
}

class ResultRow {
  const ResultRow({
    required this.metric,
    required this.name,
    required this.value,
    required this.band,
    this.confidence,
  });
  final Metric metric;
  final String name;
  final String value;
  final SkinBand band;

  /// "82% sure", or null when the metric has no confidence.
  final String? confidence;

  /// "Breakouts · 82% sure", the small line above the value in the design.
  String get caption => confidence == null ? name : '$name · $confidence';
}

String? confidenceText(Metric m) {
  final c = m.confidence;
  if (c == null) return null;
  return '${(c * 100).round()}% sure';
}

String _fmt(double v) => v == v.roundToDouble() ? v.toStringAsFixed(0) : v.toStringAsFixed(1);

/// The acne model misses most mild acne, so its lowest band is never called just "clear"
/// (docs/01-acne-severity.md). `category` keeps the code "clear", also in scans saved earlier.
String severityWord(Metric m) =>
    m.id == 'acne' && m.category == 'clear' ? 'Clear to mild' : capitalise(m.category ?? 'unknown');

/// Returns null for metric types the app does not know (API.md: ignore unknown types).
ResultRow? presentMetric(Metric m) {
  final name = displayName(m);
  switch (m.type) {
    case MetricType.severity:
      final word = severityWord(m);
      final score = m.score ?? 0;
      return ResultRow(
        metric: m,
        name: name,
        // API.md: when low_confidence is true, soften the display.
        value: m.lowConfidence ? 'Possibly ${word.toLowerCase()}' : word,
        band: score < 25 ? SkinBand.fine : SkinBand.someCare,
        confidence: confidenceText(m),
      );
    case MetricType.classification:
      final word = capitalise(m.label ?? 'unknown');
      return ResultRow(
        metric: m,
        name: name,
        value: m.lowConfidence ? 'Possibly ${word.toLowerCase()}' : word,
        // A skin type is not good or bad, so it is information, not a verdict.
        band: SkinBand.info,
        confidence: confidenceText(m),
      );
    case MetricType.scalar:
      final v = m.value;
      String value;
      if (m.unit == 'years' && v != null) {
        final u = m.uncertainty;
        // API.md: show "46 ± 6", never a bare number.
        value = u == null ? 'Around ${_fmt(v)} years' : '${_fmt(v)} ± ${_fmt(u)} years';
      } else if (m.category != null) {
        value = capitalise(m.category!);
      } else {
        value = v == null ? '—' : '${_fmt(v)} ${m.unit ?? ''}'.trim();
      }
      return ResultRow(metric: m, name: name, value: value, band: SkinBand.info, confidence: confidenceText(m));
    case MetricType.region:
      final p = m.tZonePercent;
      return ResultRow(
        metric: m,
        name: name,
        // Geometry, not oiliness (API.md `t_zone`): never banded as a problem.
        value: p == null ? 'Mapped' : '${p.round()}% of your face',
        band: SkinBand.info,
      );
    case MetricType.beta:
      final v = m.value;
      return ResultRow(
        metric: m,
        name: name,
        value: m.display != null ? capitalise(m.display!) : (v == null ? '—' : '${_fmt(v)} ${m.unit ?? ''}'.trim()),
        band: SkinBand.beta,
      );
    case MetricType.unknown:
      return null;
  }
}

/// Not shown even when a server still sends them. Skin type was right on 36.5% of 584 photos the
/// model had never seen, no better than guessing (docs/03-skin-type.md).
const withheldMetrics = {'skin_type'};

/// Early checks that a model graded are rows like the others, marked "Beta" and never judged.
List<ResultRow> mainRows(ScanResult r, {List<String> focus = const []}) => _inOrder([
      for (final m in [...r.mainMetrics, ...r.betaMetrics.where((m) => m.graded)])
        if (!withheldMetrics.contains(m.id)) ?presentMetric(m),
    ], focus);

/// The "about you" answers come first, then what is judged, then graded early checks, then facts such as
/// age. This only reorders: every scan still runs all checks.
List<ResultRow> _inOrder(List<ResultRow> rows, List<String> focus) {
  int rank(ResultRow row) {
    final i = focus.indexOf(row.metric.id);
    if (i >= 0) return i;
    return focus.length + switch (row.metric.type) { MetricType.severity => 0, MetricType.beta => 1, _ => 2 };
  }

  final indexed = rows.asMap().entries.toList()
    ..sort((a, b) {
      final c = rank(a.value).compareTo(rank(b.value));
      return c != 0 ? c : a.key.compareTo(b.key);
    });
  return [for (final e in indexed) e.value];
}

/// The early checks that only measure colour. They stay together on their own screen.
List<ResultRow> betaRows(ScanResult r, {List<String> focus = const []}) =>
    _inOrder([for (final m in r.betaMetrics) if (!m.graded) ?presentMetric(m)], focus);

/// "2 of 3 look fine. 1 needs some care." Only judged rows count; info rows are not verdicts.
/// There is no composite skin score anywhere in the app, on purpose.
String headline(ScanResult r) {
  if (!r.faceDetected) return 'No face found in this photo.';
  final rows = mainRows(r);
  final fine = rows.where((x) => x.band == SkinBand.fine).length;
  final care = rows.where((x) => x.band == SkinBand.someCare).length;
  final judged = fine + care;
  if (judged == 0) return 'Here is what this photo shows.';
  if (care == 0) return 'Nothing needs extra care right now.';
  final needs = care == 1 ? 'needs' : 'need';
  return '$fine of $judged look fine. $care $needs some care.';
}

/// Labels under the bar on the detail screen, one for each 25 points.
List<String> scaleLabels(Metric m) => switch (m.id) {
      'wrinkle' => const ['Smooth', 'Fine lines', 'Moderate', 'Pronounced'],
      'acne' => const ['Clear to mild', 'Mild', 'Moderate', 'Marked'],
      'redness' => const ['Little or none', 'A little', 'Noticeable', 'Strong'],
      'pores' => const ['Hard to see', 'Slightly', 'Visible', 'Clearly visible'],
      'under_eye_darkness' => const ['Not darker', 'A little', 'Clearly', 'Much darker'],
      _ => const ['Low', '', '', 'High'],
    };

String evidenceLabel(String? e) => switch (e) {
      'strong' => 'Strong evidence',
      'moderate' => 'Moderate evidence',
      'limited' => 'Limited evidence',
      'supportive' => 'Supportive',
      null => '',
      _ => capitalise(e),
    };

String tagLabel(String tag) => switch (tag) {
      'poor_sleep' => 'Poor sleep',
      'stress' => 'Stress',
      'new_product' => 'New product',
      'period' => 'Period week',
      'travel' => 'Travel',
      'diet_change' => 'Diet change',
      'sun_exposure' => 'Sun exposure',
      'exercise' => 'Exercise',
      _ => capitalise(tag.replaceAll('_', ' ')),
    };

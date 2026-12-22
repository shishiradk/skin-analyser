// Scan history kept on the phone. API.md: server history on the free Space is ephemeral,
// so "if history is a feature, keep a copy on the phone". Scores only, never photos.
import '../api/models.dart';

class LocalScan {
  LocalScan({
    required this.scanId,
    required this.at,
    required this.usable,
    required this.values,
    this.skinType,
    this.tags = const [],
  });

  final String scanId;
  final DateTime at;
  final bool usable;

  /// acne / wrinkle (severity score 0-100), age (years), t_zone (% of face).
  final Map<String, double> values;
  final String? skinType;
  final List<String> tags;

  factory LocalScan.fromResult(ScanResult r, {required DateTime at, List<String> tags = const []}) {
    final values = <String, double>{};
    for (final m in r.metrics) {
      final v = switch (m.type) {
        MetricType.severity => m.score,
        MetricType.region => m.tZonePercent,
        MetricType.scalar when m.unit == 'years' => m.value,
        _ => null,
      };
      if (v != null) values[m.id] = v;
    }
    return LocalScan(
      scanId: r.scanId ?? 'local-${at.millisecondsSinceEpoch}',
      at: at,
      usable: r.faceDetected && r.quality.usable,
      values: values,
      skinType: r.metric('skin_type')?.label,
      tags: tags,
    );
  }

  Map<String, dynamic> toJson() => {
        'scan_id': scanId,
        'at': at.toIso8601String(),
        'usable': usable,
        'values': values,
        'skin_type': skinType,
        'tags': tags,
      };

  factory LocalScan.fromJson(Map<String, dynamic> j) => LocalScan(
        scanId: j['scan_id'] as String? ?? '',
        at: DateTime.tryParse(j['at'] as String? ?? '') ?? DateTime.fromMillisecondsSinceEpoch(0),
        usable: j['usable'] as bool? ?? true,
        values: {
          for (final e in ((j['values'] as Map?) ?? const {}).entries)
            if (e.value is num) e.key as String: (e.value as num).toDouble(),
        },
        skinType: j['skin_type'] as String?,
        tags: ((j['tags'] as List?) ?? const []).whereType<String>().toList(),
      );
}

/// Same placeholders as serve/progress.py NOISE_BANDS until eval/repeatability.py is run.
const defaultNoiseBands = {'acne': 8.0, 'wrinkle': 10.0, 't_zone': 5.0, 'age': 3.0};

/// Age is higher / lower, never better / worse (serve/progress.py).
const lowerIsBetter = <String, bool?>{'acne': true, 'wrinkle': true, 't_zone': null, 'age': null};

enum Verdict { better, worse, higher, lower, withinNoise }

class Change {
  const Change(this.delta, this.verdict);
  final double delta;
  final Verdict verdict;
}

Change judge(double delta, double? band, String metric) {
  final d = (delta * 10).roundToDouble() / 10;
  final judged = lowerIsBetter[metric];
  if (band == null || d.abs() < band) return Change(d, Verdict.withinNoise);
  if (judged == null) return Change(d, d < 0 ? Verdict.lower : Verdict.higher);
  return Change(d, (d < 0) == judged ? Verdict.better : Verdict.worse);
}

class SeriesPoint {
  const SeriesPoint(this.at, this.value, this.usable);
  final DateTime at;
  final double value;
  final bool usable;
}

class MetricTrend {
  MetricTrend({required this.metric, required this.points, required this.noiseBand, this.sinceFirst, this.sincePrevious});
  final String metric;

  /// All scans that have this value, oldest first. Unusable ones are drawn hollow and left
  /// out of every comparison.
  final List<SeriesPoint> points;
  final double? noiseBand;
  final Change? sinceFirst;
  final Change? sincePrevious;

  List<SeriesPoint> get usable => points.where((p) => p.usable).toList();
}

/// Port of serve/progress.summarise for one metric, run on the phone's own history.
MetricTrend trend(List<LocalScan> history, String metric, {Map<String, double> bands = defaultNoiseBands}) {
  final scans = [...history]..sort((a, b) => a.at.compareTo(b.at));
  final points = [
    for (final s in scans)
      if (s.values[metric] != null) SeriesPoint(s.at, s.values[metric]!, s.usable),
  ];
  final good = points.where((p) => p.usable).toList();
  final band = bands[metric];
  Change? first, prev;
  if (good.length >= 2) {
    first = judge(good.last.value - good.first.value, band, metric);
    prev = judge(good.last.value - good[good.length - 2].value, band, metric);
  }
  return MetricTrend(metric: metric, points: points, noiseBand: band, sinceFirst: first, sincePrevious: prev);
}

/// How many weeks each diary tag was used: counts, never causes.
Map<String, int> tagCounts(List<LocalScan> history) {
  final out = <String, int>{};
  for (final s in history) {
    for (final t in s.tags) {
      out[t] = (out[t] ?? 0) + 1;
    }
  }
  return out;
}

DateTime weekStart(DateTime d) {
  final day = DateTime(d.year, d.month, d.day);
  return day.subtract(Duration(days: day.weekday - DateTime.monday));
}

class Streak {
  const Streak({required this.weeks, required this.repairsLeftThisMonth, this.lastScan, this.nextDue});
  final int weeks;
  final int repairsLeftThisMonth;
  final DateTime? lastScan;
  final DateTime? nextDue;

  bool dueOn(DateTime today) => nextDue == null || !DateTime(today.year, today.month, today.day).isBefore(nextDue!);
}

/// Weekly scan streak. The current week counts once scanned; until then the streak runs to
/// last week. One missed week per calendar month is repaired automatically.
Streak weeklyStreak(List<LocalScan> history, DateTime now, {int repairsPerMonth = 1}) {
  if (history.isEmpty) return Streak(weeks: 0, repairsLeftThisMonth: repairsPerMonth);
  final weeks = {for (final s in history) weekStart(s.at)};
  final last = history.map((s) => s.at).reduce((a, b) => a.isAfter(b) ? a : b);
  var cursor = weekStart(now);
  if (!weeks.contains(cursor)) cursor = cursor.subtract(const Duration(days: 7));
  final used = <String, int>{};
  final earliest = weeks.reduce((a, b) => a.isBefore(b) ? a : b);
  var count = 0;
  while (!cursor.isBefore(earliest)) {
    if (weeks.contains(cursor)) {
      count++;
    } else {
      final key = '${cursor.year}-${cursor.month}';
      if ((used[key] ?? 0) < repairsPerMonth && count > 0) {
        used[key] = (used[key] ?? 0) + 1;
        count++;
      } else {
        break;
      }
    }
    cursor = cursor.subtract(const Duration(days: 7));
  }
  final thisMonth = '${now.year}-${now.month}';
  final lastDay = DateTime(last.year, last.month, last.day);
  return Streak(
    weeks: count,
    repairsLeftThisMonth: repairsPerMonth - (used[thisMonth] ?? 0),
    lastScan: last,
    nextDue: lastDay.add(const Duration(days: 7)),
  );
}

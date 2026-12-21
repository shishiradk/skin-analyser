import 'package:flutter_test/flutter_test.dart';
import 'package:skin_analyser/state/history.dart';

import 'helpers.dart';

/// The same nine weekly scans that produced test/fixtures/progress.json through
/// serve/progress.summarise, so the phone's port can be checked against the server.
List<LocalScan> serverSeries() {
  const acne = [62.0, 60.0, 57.0, 70.0, 50.0, 45.0, 42.0, 40.0, 40.0];
  final t0 = DateTime.fromMillisecondsSinceEpoch(1792900000000);
  return [
    for (var i = 0; i < acne.length; i++)
      LocalScan(
        scanId: 's$i',
        at: t0.add(Duration(days: 7 * i)),
        usable: i != 3,
        values: {'acne': acne[i], 'wrinkle': 30.0 + i % 2, 'age': 27},
        tags: [if (i == 1 || i == 2 || i == 6) 'poor_sleep', if (i >= 2) 'new_product'],
      ),
  ];
}

void main() {
  test('trend matches serve/progress.summarise on the same scans', () {
    final server = fixture('progress')['metrics'] as Map;
    for (final id in ['acne', 'wrinkle', 'age']) {
      final s = (server[id] as Map).cast<String, dynamic>();
      final t = trend(serverSeries(), id);
      expect(t.usable.length, s['points'], reason: id);
      expect(t.noiseBand, s['noise_band'], reason: id);
      expect(t.usable.first.value, s['first'], reason: id);
      expect(t.usable.last.value, s['latest'], reason: id);
      String v(Verdict x) => switch (x) {
            Verdict.withinNoise => 'within_noise',
            _ => x.name,
          };
      expect(v(t.sinceFirst!.verdict), (s['change_since_first'] as Map)['verdict'], reason: id);
      expect(t.sinceFirst!.delta, (s['change_since_first'] as Map)['delta'], reason: id);
      expect(v(t.sincePrevious!.verdict), (s['change_since_previous'] as Map)['verdict'], reason: id);
    }
  });

  test('unusable scans stay on the chart but out of comparisons', () {
    final t = trend(serverSeries(), 'acne');
    expect(t.points.length, 9);
    expect(t.points[3].usable, isFalse);
    expect(t.usable.length, 8);
  });

  test('age is higher or lower, never better', () {
    expect(judge(-5, 3, 'age').verdict, Verdict.lower);
    expect(judge(-5, 8, 'acne').verdict, Verdict.withinNoise);
    expect(judge(-9, 8, 'acne').verdict, Verdict.better);
    expect(judge(9, 8, 'acne').verdict, Verdict.worse);
  });

  test('tag counts', () {
    expect(tagCounts(serverSeries()), {'poor_sleep': 3, 'new_product': 7});
  });

  group('weekly streak', () {
    LocalScan at(DateTime d) => LocalScan(scanId: '$d', at: d, usable: true, values: const {});
    final sunday = DateTime(2026, 12, 20, 9); // a Sunday

    test('empty history', () {
      final s = weeklyStreak([], sunday);
      expect(s.weeks, 0);
      expect(s.dueOn(sunday), isTrue);
    });

    test('consecutive weeks count, this week included', () {
      final h = [for (var w = 0; w < 5; w++) at(sunday.subtract(Duration(days: 7 * w)))];
      final s = weeklyStreak(h, sunday);
      expect(s.weeks, 5);
      expect(s.nextDue, DateTime(2026, 12, 27));
      expect(s.dueOn(sunday), isFalse);
    });

    test('not yet scanned this week keeps last week\'s streak', () {
      final h = [for (var w = 1; w <= 3; w++) at(sunday.subtract(Duration(days: 7 * w)))];
      expect(weeklyStreak(h, sunday).weeks, 3);
    });

    test('one missed week a month is repaired, a second breaks it', () {
      final weeksAgo = [0, 1, 3, 4, 6];
      final h = [for (final w in weeksAgo) at(sunday.subtract(Duration(days: 7 * w)))];
      final s = weeklyStreak(h, sunday);
      // Weeks of 14 Dec and 7 Dec scanned; 30 Nov missed and repaired (November's one
      // repair); 23 Nov and 16 Nov scanned; 9 Nov missed with November's repair used up.
      expect(s.weeks, 5);
      expect(s.repairsLeftThisMonth, 1, reason: 'the repair came from November');
    });
  });
}

import 'package:flutter_test/flutter_test.dart';
import 'package:skin_analyser/api/models.dart';
import 'package:skin_analyser/state/present.dart';
import 'package:skin_analyser/theme/skin_theme.dart';

import 'helpers.dart';

void main() {
  test('rows use category words, bands and confidence from a real result', () {
    final r = readyResult();
    final rows = {for (final row in mainRows(r)) row.metric.id: row};
    expect(rows['acne']!.value, 'Clear to mild', reason: 'the model misses mild acne');
    expect(rows['acne']!.band, SkinBand.fine);
    expect(rows['acne']!.caption, 'Breakouts · 82% sure');
    expect(rows.containsKey('skin_type'), isFalse, reason: 'not reliable enough to show, even if a server sends it');
    expect(rows['age']!.value, matches(RegExp(r'^27 ± \d+ years$')));
    expect(rows['t_zone']!.value, '18% of your face');
    expect(rows['t_zone']!.band, SkinBand.info, reason: 'T-zone is geometry, not oiliness');
    expect(rows['skin_tone']!.name, 'Skin tone');
    expect(rows['skin_tone']!.value, 'Intermediate');
    expect(rows.containsKey('under_eye_darkness'), isFalse, reason: 'beta sits apart');
    expect(betaRows(r).single.band, SkinBand.beta);
  });

  test('headline counts judged rows only and has no composite score', () {
    expect(headline(readyResult()), 'Nothing needs extra care right now.');
    final mixed = ScanResult.fromJson({
      'metrics': [
        {'id': 'acne', 'type': 'severity', 'score': 40, 'category': 'mild'},
        {'id': 'wrinkle', 'type': 'severity', 'score': 10, 'category': 'smooth'},
        {'id': 'skin_type', 'type': 'classification', 'label': 'dry'},
      ],
    });
    expect(headline(mixed), '1 of 2 look fine. 1 needs some care.');
    expect(headline(ScanResult.fromJson({'face_detected': false})), 'No face found in this photo.');
  });

  test('low confidence softens the word', () {
    final row = presentMetric(Metric({'id': 'acne', 'type': 'severity', 'score': 30, 'category': 'mild', 'low_confidence': true}))!;
    expect(row.value, 'Possibly mild');
  });

  test('focus answers reorder rows but keep all of them', () {
    final r = readyResult();
    final ids = mainRows(r, focus: ['wrinkle', 't_zone']).map((x) => x.metric.id).toList();
    expect(ids.take(2), ['wrinkle', 't_zone']);
    expect(ids.length, mainRows(r).length);
  });

  test('unknown types render nothing', () {
    expect(presentMetric(Metric({'id': 'x', 'type': 'hologram'})), isNull);
  });
}

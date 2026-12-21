import 'package:flutter_test/flutter_test.dart';
import 'package:skin_analyser/api/models.dart';

import 'helpers.dart';

void main() {
  test('ready scan parses every part of the v2 envelope', () {
    final poll = ScanPoll.fromJson(fixture('scan_ready'));
    expect(poll.status, ScanStatus.ready);
    final r = poll.result!;
    expect(r.scanId, '7b57dd6efe014484a1831faceac2e942');
    expect(r.faceDetected, isTrue);
    expect(r.quality.usable, isTrue);
    expect(r.quality.checks.map((c) => c.id),
        ['face_detected', 'face_size', 'sharpness', 'exposure', 'frontality', 'framing']);
    expect(r.metrics.map((m) => m.type).toSet(),
        {MetricType.severity, MetricType.classification, MetricType.scalar, MetricType.region, MetricType.beta});
    final acne = r.metric('acne')!;
    expect(acne.category, 'clear', reason: 'show category, never grade_label');
    expect(acne.raw['grade_label'], 'mild');
    expect(r.metric('age')!.uncertainty, isNotNull);
    expect(r.betaMetrics.single.id, 'under_eye_darkness');
    expect(r.abstained, {'pores': 'face too small'});
    expect(r.recommendations.ok, isTrue);
    expect(r.recommendations.am.map((s) => s.id), contains('spf'));
    expect(r.overlays!.layers.single.bbox, [212, 160, 868, 1210]);
    expect(r.disclaimer, startsWith('Research demo'));
  });

  test('rule-based metrics take provenance from the model card', () {
    final r = readyResult();
    final tone = r.metric('skin_tone')!;
    expect(tone.labelProvenance, 'unknown');
    expect(r.provenanceFor(tone), startsWith('NONE'));
    expect(r.provenanceFor(r.metric('acne')!), contains('ACNE04'));
  });

  test('unknown metric types and missing fields do not break parsing', () {
    final r = ScanResult.fromJson({
      'metrics': [
        {'id': 'future', 'type': 'hologram'},
        {'id': 'acne', 'type': 'severity'},
      ],
    });
    expect(r.metrics.first.type, MetricType.unknown);
    expect(r.mainMetrics.map((m) => m.id), ['acne']);
    expect(r.recommendations.status, 'unavailable');
    expect(r.overlays, isNull);
  });

  test('pending and failed polls', () {
    final p = ScanPoll.fromJson({
      'scan_id': 'x',
      'status': 'pending',
      'queue': {'ahead': 2, 'running': false, 'eta_seconds': 15.3},
    });
    expect(p.queue!.ahead, 2);
    expect(p.queue!.etaSeconds, 15.3);
    final f = ScanPoll.fromJson({'scan_id': 'x', 'status': 'failed', 'error': 'boom'});
    expect(f.status, ScanStatus.failed);
    expect(f.result, isNull);
  });

  test('ingredient check and precheck', () {
    final c = IngredientCheck.fromJson(fixture('ingredients_check'));
    expect(c.flags.single.level, 'caution');
    expect(c.good, isNotEmpty);
    expect(c.found.keys, containsAll(['bha', 'niacinamide']));
    expect(c.scanUsed, isTrue);
    final p = Precheck.fromJson({
      'ready': false,
      'hint': 'Move a little closer',
      'hints': ['Move a little closer', 'Keep your head level'],
      'ids': ['closer', 'level'],
    });
    expect(p.ids, ['closer', 'level']);
  });
}

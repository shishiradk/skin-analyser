import 'package:material_ui/material_ui.dart';

import '../api/models.dart';
import '../state/app_state.dart';
import '../state/history.dart';
import '../state/present.dart';
import '../theme/skin_theme.dart';
import '../widgets/common.dart';
import '../widgets/tone_line.dart';

/// Face-map layer sources per metric (API.md `overlays`): only the two segmentation models
/// have a location. Breakouts are a whole-face grade.
Set<String> layersFor(ScanResult r, Metric m) {
  final o = r.overlays;
  if (o == null) return {};
  final source = switch (m.id) {
    'wrinkle' => 'wrinkle',
    't_zone' => 'oily_seg',
    _ => null,
  };
  return {for (final l in o.layers) if (l.source == source && (m.id != 't_zone' || l.id == 't_zone')) l.id};
}

/// Design: AppDetail. One metric: map, value with confidence, scale and what helps. How a check
/// works, its limits and when to see a doctor are in the policy the person accepted.
class DetailScreen extends StatelessWidget {
  const DetailScreen({super.key, required this.result, required this.metric});
  final ScanResult result;
  final Metric metric;

  @override
  Widget build(BuildContext context) {
    final s = AppScope.of(context);
    final row = presentMetric(metric)!;
    final layers = layersFor(result, metric);
    final layer = result.overlays?.layers.where((l) => layers.contains(l.id)).firstOrNull;
    final helps = result.recommendations.forMetric(metric.id);
    final note = _note(metric, result.usable ? s.history : const []);
    final notUsed = result.recommendations.notUsed.any((n) => n.startsWith('${metric.id}:'));

    return Scaffold(
      body: SafeArea(
        child: ListView(padding: const EdgeInsets.fromLTRB(20, 12, 20, 24), children: [
          BackHeader(title: row.name),
          const SizedBox(height: 12),
          if (s.lastPhoto != null || layer != null) Stack(children: [
            FaceMapView(photo: s.lastPhoto, overlays: result.overlays, visibleLayers: layers),
            if (layer != null)
              Positioned(
                right: 12,
                bottom: 12,
                child: TagPill('${layer.label}${layer.percent == null ? '' : ' · ${layer.percent!.toStringAsFixed(1)}%'}',
                    bg: SkinColors.surface, fg: SkinColors.ink),
              ),
          ]),
          const SizedBox(height: 12),
          Wrap(crossAxisAlignment: WrapCrossAlignment.center, spacing: 10, runSpacing: 6, children: [
            Text(row.value, style: SkinText.value),
            if (row.confidence != null) TagPill(row.confidence!),
            BandChip(row.band),
          ]),
          const SizedBox(height: 10),
          ..._scale(metric),
          if (note != null) ...[
            const SizedBox(height: 12),
            Text(note, style: SkinText.body.copyWith(color: const Color(0xFF2E3B36))),
          ],
          if (helps.isNotEmpty || notUsed) ...[
            const SizedBox(height: 12),
            SkinCard(
              radius: SkinRadius.m,
              padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 14),
              child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                const Text('What helps', style: SkinText.label),
                for (final h in helps)
                  Padding(
                    padding: const EdgeInsets.only(top: 10),
                    child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
                      Expanded(child: Text(h.name, style: SkinText.bodyL.copyWith(fontSize: 15))),
                      const SizedBox(width: 8),
                      Text(evidenceLabel(h.evidence), style: SkinText.label.copyWith(fontSize: 14, color: SkinColors.primaryInk)),
                    ]),
                  ),
                if (notUsed)
                  const Padding(
                    padding: EdgeInsets.only(top: 10),
                    child: Text('Not used for your routine: the reading was not sure enough.', style: SkinText.caption),
                  ),
                if (metric.id == 'acne' && helps.isNotEmpty)
                  const Padding(padding: EdgeInsets.only(top: 8), child: Text('Give it 4 to 6 weeks before judging.', style: SkinText.caption)),
              ]),
            ),
          ],
        ]),
      ),
    );
  }

  List<Widget> _scale(Metric m) {
    switch (m.type) {
      case MetricType.severity:
        return _bar(m, m.score ?? 0, (m.score ?? 0) < 25 ? SkinColors.primary : SkinColors.alert);
      case MetricType.beta when m.graded:
        return _bar(m, m.value!, SkinColors.betaLine); // one colour: an early check is not judged
      case MetricType.classification:
        final p = m.probabilities.entries.toList()..sort((a, b) => b.value.compareTo(a.value));
        return [
          for (final e in p)
            Padding(
              padding: const EdgeInsets.only(bottom: 6),
              child: Row(children: [
                SizedBox(width: 72, child: Text(capitalise(e.key), style: SkinText.caption)),
                Expanded(
                  child: ClipRRect(
                    borderRadius: BorderRadius.circular(SkinRadius.chip),
                    child: LinearProgressIndicator(
                        value: e.value, minHeight: 8, backgroundColor: const Color(0xFFDDE2DE), color: SkinColors.primary),
                  ),
                ),
                SizedBox(width: 44, child: Text('${(e.value * 100).round()}%', textAlign: TextAlign.right, style: SkinText.caption)),
              ]),
            ),
        ];
      case MetricType.scalar when m.unit == 'years' && m.value != null && m.uncertainty != null:
        return [
          const Text('A guess from how you look in this photo, not your real age. It can be further off than this.', style: SkinText.caption),
        ];
      case MetricType.scalar when m.id == 'skin_tone' && m.value != null:
        return [ToneLine(ita: m.value!, unsure: m.raw['reliability'] == 'low')];
      default:
        return const [];
    }
  }

  List<Widget> _bar(Metric m, double score, Color color) => [
        ClipRRect(
          borderRadius: BorderRadius.circular(SkinRadius.chip),
          child: LinearProgressIndicator(
            value: (score / 100).clamp(0, 1),
            minHeight: 8,
            backgroundColor: const Color(0xFFDDE2DE),
            color: color,
            semanticsLabel: '${displayName(m)} score out of 100',
          ),
        ),
        const SizedBox(height: 6),
        Row(mainAxisAlignment: MainAxisAlignment.spaceBetween, children: [
          for (final l in scaleLabels(m)) Flexible(child: Text(l, style: SkinText.caption.copyWith(fontSize: 12))),
        ]),
      ];

  /// Only what the person can act on: an unsure reading, and the change since the last scan scored the same way.
  String? _note(Metric m, List<LocalScan> history) {
    final parts = [
      if (m.lowConfidence) 'Not sure about this one. A new photo in even light may help.',
      ?switch (trend(history, m.id).sincePrevious?.verdict) {
        Verdict.withinNoise => 'About the same as before.',
        Verdict.better => 'Better than before.',
        Verdict.worse || Verdict.higher => 'Higher than before.',
        Verdict.lower => 'Lower than before.',
        null => null,
      },
    ];
    return parts.isEmpty ? null : parts.join(' ');
  }
}

/// Full face map with layer toggles (labels, never colour alone).
class FaceMapScreen extends StatefulWidget {
  const FaceMapScreen({super.key, required this.result});
  final ScanResult result;

  @override
  State<FaceMapScreen> createState() => _FaceMapScreenState();
}

class _FaceMapScreenState extends State<FaceMapScreen> {
  late final Set<String> _on = {for (final l in widget.result.overlays?.layers ?? <OverlayLayer>[]) if (l.defaultOn) l.id};

  @override
  Widget build(BuildContext context) {
    final s = AppScope.of(context);
    final layers = widget.result.overlays?.layers ?? const <OverlayLayer>[];
    return Scaffold(
      body: SafeArea(
        child: ListView(padding: const EdgeInsets.fromLTRB(20, 12, 20, 24), children: [
          const BackHeader(title: 'Face map'),
          const SizedBox(height: 12),
          FaceMapView(photo: s.lastPhoto, overlays: widget.result.overlays, visibleLayers: _on, height: 420),
          const SizedBox(height: 12),
          if (s.lastPhoto == null || layers.isEmpty)
            const Text('The map shows on your photo only right after a scan.', style: SkinText.caption),
          for (final l in layers)
            SwitchListTile(
              contentPadding: EdgeInsets.zero,
              value: _on.contains(l.id),
              onChanged: (v) => setState(() => v ? _on.add(l.id) : _on.remove(l.id)),
              secondary: Container(width: 16, height: 16, decoration: BoxDecoration(color: layerColor(l.id), shape: BoxShape.circle)),
              title: Text(l.label, style: SkinText.label),
              subtitle: l.percent == null ? null : Text('${l.percent!.toStringAsFixed(1)}%', style: SkinText.caption),
            ),
        ]),
      ),
    );
  }
}

/// The early checks that only measure colour, set apart: no grade, never in the routine.
class BetaScreen extends StatelessWidget {
  const BetaScreen({super.key, required this.result});
  final ScanResult result;

  @override
  Widget build(BuildContext context) {
    final rows = betaRows(result, focus: AppScope.of(context).focus);
    return Scaffold(
      body: SafeArea(
        child: ListView(padding: const EdgeInsets.fromLTRB(20, 12, 20, 24), children: [
          const BackHeader(title: 'Beta checks'),
          const SizedBox(height: 12),
          for (final r in rows) ...[
            SkinCard(
              radius: SkinRadius.m,
              child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                Row(children: [
                  Expanded(child: Text(r.name, style: SkinText.label)),
                  const BandChip(SkinBand.beta),
                ]),
                const SizedBox(height: 6),
                Text(r.value, style: SkinText.bodyL),
              ]),
            ),
            const SizedBox(height: 10),
          ],
          for (final e in result.abstained.entries) ...[
            SkinCard(
              radius: SkinRadius.m,
              child: Row(children: [
                Expanded(
                  child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                    Text(metricName(e.key), style: SkinText.label),
                    const SizedBox(height: 4),
                    Text('Not measured on this photo: ${e.value}', style: SkinText.caption),
                  ]),
                ),
                const BandChip(SkinBand.beta),
              ]),
            ),
            const SizedBox(height: 10),
          ],
        ]),
      ),
    );
  }
}

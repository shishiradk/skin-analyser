import 'package:material_ui/material_ui.dart';

import '../api/models.dart';
import '../state/app_state.dart';
import '../state/history.dart';
import '../state/present.dart';
import '../theme/skin_theme.dart';
import '../widgets/common.dart';

/// Face-map layer sources per metric (API.md `overlays`): only the two segmentation models
/// have a location. Breakouts and skin type are whole-face grades.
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

/// Design: AppDetail. One metric: map, value with confidence, scale, what helps, where the
/// labels came from, and when to see a dermatologist.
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
    final card = result.card(metric.id) ?? const {};
    final provenance = result.provenanceFor(metric);
    final notUsed = result.recommendations.notUsed.where((n) => n.startsWith('${metric.id}:')).toList();

    return Scaffold(
      body: SafeArea(
        child: ListView(padding: const EdgeInsets.fromLTRB(20, 12, 20, 24), children: [
          BackHeader(title: row.name),
          const SizedBox(height: 12),
          Stack(children: [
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
          const SizedBox(height: 12),
          Text(_explain(metric, s.history), style: SkinText.body.copyWith(color: const Color(0xFF2E3B36))),
          if (helps.isNotEmpty || notUsed.isNotEmpty) ...[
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
                for (final n in notUsed)
                  Padding(
                    padding: const EdgeInsets.only(top: 10),
                    child: Text('Not used for your routine: ${n.substring(n.indexOf(':') + 1).trim()}', style: SkinText.caption),
                  ),
                if (metric.id == 'acne' && helps.isNotEmpty)
                  const Padding(padding: EdgeInsets.only(top: 8), child: Text('Give it 4 to 6 weeks before judging.', style: SkinText.caption)),
              ]),
            ),
          ],
          const SizedBox(height: 12),
          SkinCard(
            radius: SkinRadius.m,
            padding: EdgeInsets.zero,
            child: Theme(
              data: Theme.of(context).copyWith(dividerColor: Colors.transparent),
              child: ExpansionTile(
                title: const Text('About this result', style: SkinText.label),
                childrenPadding: const EdgeInsets.fromLTRB(16, 0, 16, 14),
                expandedCrossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  if (provenance != null) _about('Labels', provenance),
                  if (card['validation'] is String) _about('Checked', card['validation'] as String),
                  if (metric.basis != null) _about('How it is measured', metric.basis!),
                  if (metric.measures != null) _about('What it measures', metric.measures!),
                  if (card['limits'] is String) _about('Limits', card['limits'] as String),
                  if (metric.raw['uncertainty_basis'] is String) _about('± comes from', metric.raw['uncertainty_basis'] as String),
                ],
              ),
            ),
          ),
          const SizedBox(height: 12),
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
            decoration: BoxDecoration(color: SkinColors.alertBg, borderRadius: BorderRadius.circular(SkinRadius.s)),
            child: Text(
              metric.id == 'acne'
                  ? 'Painful lumps, scarring or a sudden change: please see a dermatologist.'
                  : 'Anything painful, spreading or changing fast: please see a dermatologist.',
              style: SkinText.caption.copyWith(color: SkinColors.alertInk),
            ),
          ),
          const SizedBox(height: 12),
          DisclaimerNote(result.disclaimer),
        ]),
      ),
    );
  }

  static Widget _about(String title, String text) => Padding(
        padding: const EdgeInsets.only(top: 8),
        child: Text.rich(TextSpan(children: [
          TextSpan(text: '$title: ', style: SkinText.caption.copyWith(fontWeight: FontWeight.w600, color: SkinColors.inkSoft)),
          TextSpan(text: text, style: SkinText.caption.copyWith(color: SkinColors.inkSoft)),
        ])),
      );

  List<Widget> _scale(Metric m) {
    switch (m.type) {
      case MetricType.severity:
        final labels = scaleLabels(m);
        return [
          ClipRRect(
            borderRadius: BorderRadius.circular(SkinRadius.chip),
            child: LinearProgressIndicator(
              value: ((m.score ?? 0) / 100).clamp(0, 1),
              minHeight: 8,
              backgroundColor: const Color(0xFFDDE2DE),
              color: (m.score ?? 0) < 25 ? SkinColors.primary : SkinColors.alert,
              semanticsLabel: '${displayName(m)} score out of 100',
            ),
          ),
          const SizedBox(height: 6),
          Row(mainAxisAlignment: MainAxisAlignment.spaceBetween, children: [
            for (final l in labels) Text(l, style: SkinText.caption.copyWith(fontSize: 12)),
          ]),
        ];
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
          Text('Likely between ${(m.value! - m.uncertainty!).round()} and ${(m.value! + m.uncertainty!).round()}.', style: SkinText.caption),
        ];
      case MetricType.scalar when m.raw['range_degrees'] is List:
        final r = (m.raw['range_degrees'] as List).whereType<num>().toList();
        return [
          if (r.length == 2) Text('ITA ${r[0].round()}° to ${r[1].round()}° across cheeks and chin.', style: SkinText.caption),
          if (!m.validated) const Text('A colour descriptor, not a score. Not yet checked against people\'s own ratings.', style: SkinText.caption),
        ];
      default:
        return const [];
    }
  }

  String _explain(Metric m, List<LocalScan> history) {
    final t = trend(history, m.id);
    final change = t.sincePrevious;
    final base = switch (m.type) {
      MetricType.region => 'The T-zone is where skin tends to be oilier. This maps the area; it does not measure oil or shine.',
      MetricType.classification => 'Your skin type decides which cleanser and moisturiser the routine suggests.',
      MetricType.scalar when m.unit == 'years' => 'How old the skin looks in this photo, with the model\'s honest error range.',
      MetricType.scalar => 'A description of colour in this photo. Light and camera move it a lot.',
      _ => m.lowConfidence
          ? 'The model was not sure on this photo. A retake in even light may settle it.'
          : 'Read from this photo only, on the scale shown above.',
    };
    if (change == null) return base;
    final since = switch (change.verdict) {
      Verdict.withinNoise => 'Same as your last scan, inside photo-to-photo noise.',
      Verdict.better => 'Better than your last scan, by more than photo noise.',
      Verdict.worse => 'Higher than your last scan, by more than photo noise.',
      Verdict.higher => 'Higher than your last scan.',
      Verdict.lower => 'Lower than your last scan.',
    };
    return '$base $since';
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
          if (s.lastPhoto == null)
            const Text('The photo is not kept after a scan, so the map shows on the photo only right after scanning.', style: SkinText.caption),
          for (final l in layers)
            SwitchListTile(
              contentPadding: EdgeInsets.zero,
              value: _on.contains(l.id),
              onChanged: (v) => setState(() => v ? _on.add(l.id) : _on.remove(l.id)),
              secondary: Container(width: 16, height: 16, decoration: BoxDecoration(color: layerColor(l.id), shape: BoxShape.circle)),
              title: Text(l.label, style: SkinText.label),
              subtitle: l.percent == null ? null : Text('${l.percent!.toStringAsFixed(1)}%', style: SkinText.caption),
            ),
          const SizedBox(height: 8),
          const Text('Breakouts and skin type are whole-face grades, so they have no layer. The T-zone layer is anatomy, not oil.',
              style: SkinText.caption),
        ]),
      ),
    );
  }
}

/// Beta checks, set apart: rule-based, unvalidated, never a grade, never in the routine.
class BetaScreen extends StatelessWidget {
  const BetaScreen({super.key, required this.result});
  final ScanResult result;

  @override
  Widget build(BuildContext context) {
    final rows = betaRows(result);
    return Scaffold(
      body: SafeArea(
        child: ListView(padding: const EdgeInsets.fromLTRB(20, 12, 20, 24), children: [
          const BackHeader(title: 'Beta checks'),
          const SizedBox(height: 12),
          Container(
            padding: const EdgeInsets.all(14),
            decoration: BoxDecoration(color: SkinColors.betaBg, borderRadius: BorderRadius.circular(SkinRadius.s)),
            child: Text(
              'These are measurements of this photo, not grades. They have not been checked against people\'s own ratings yet, and they never change your routine.',
              style: SkinText.caption.copyWith(color: SkinColors.betaInk),
            ),
          ),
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
                if (r.metric.value != null && r.metric.unit != null)
                  Text('${r.metric.value!.toStringAsFixed(1)} ${r.metric.unit}', style: SkinText.caption),
                if (r.metric.measures != null) ...[const SizedBox(height: 6), Text(r.metric.measures!, style: SkinText.caption)],
                if (r.metric.limits != null) ...[const SizedBox(height: 4), Text('Limits: ${r.metric.limits!}', style: SkinText.caption)],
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
                    Text(capitalise(e.key.replaceAll('_', ' ')), style: SkinText.label),
                    const SizedBox(height: 4),
                    Text('Not measured on this photo: ${e.value}', style: SkinText.caption),
                  ]),
                ),
                const BandChip(SkinBand.beta),
              ]),
            ),
            const SizedBox(height: 10),
          ],
          DisclaimerNote(result.disclaimer),
        ]),
      ),
    );
  }
}

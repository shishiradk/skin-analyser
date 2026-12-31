import 'package:flutter/services.dart';
import 'package:intl/intl.dart' show DateFormat;
import 'package:material_ui/material_ui.dart';

import '../api/models.dart';
import '../state/app_state.dart';
import '../state/present.dart';
import '../theme/skin_theme.dart';
import '../widgets/common.dart';
import 'detail_screen.dart';
import 'home_shell.dart';

/// Scan tab: the latest result, or a prompt to take the first scan.
class ResultsTab extends StatelessWidget {
  const ResultsTab({super.key, required this.onOpenTab});
  final void Function(int tab) onOpenTab;

  @override
  Widget build(BuildContext context) {
    final s = AppScope.of(context);
    final r = s.lastResult;
    if (r == null) {
      return SafeArea(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Column(mainAxisAlignment: MainAxisAlignment.center, crossAxisAlignment: CrossAxisAlignment.stretch, children: [
            const Center(child: FaceIllustration(size: 120, scanLine: true)),
            const SizedBox(height: 24),
            const Text('No scan yet', textAlign: TextAlign.center, style: SkinText.titleL),
            const SizedBox(height: 8),
            const Text('Face a window, hold the phone at eye level and follow the hints.', textAlign: TextAlign.center, style: SkinText.body),
            const SizedBox(height: 24),
            FilledButton(onPressed: () => openCamera(context), child: const Text('Start scan')),
          ]),
        ),
      );
    }
    return ResultsScreen(result: r, at: s.lastResultAt, onOpenTab: onOpenTab);
  }
}

/// Design: AppResults. One row per metric with its band word, early checks marked "Beta" and those
/// that only measure colour set apart, no composite score, disclaimer always visible.
class ResultsScreen extends StatelessWidget {
  const ResultsScreen({super.key, required this.result, this.at, required this.onOpenTab});
  final ScanResult result;
  final DateTime? at;
  final void Function(int tab) onOpenTab;

  String _report(List<ResultRow> rows) {
    final b = StringBuffer('Skin Analyser scan${at == null ? '' : ', ${DateFormat('d MMM y').format(at!)}'}\n');
    for (final r in rows) {
      b.writeln('${r.name}: ${r.value} (${r.band.label}${r.confidence == null ? '' : ', ${r.confidence}'})');
    }
    b.writeln(result.disclaimer ?? '');
    return b.toString();
  }

  @override
  Widget build(BuildContext context) {
    final s = AppScope.of(context);
    final rows = mainRows(result, focus: s.focus);
    final beta = betaRows(result, focus: s.focus);
    final q = result.quality;
    final date = at == null ? 'Scan' : 'Scan · ${DateFormat('d MMM').format(at!)}';
    final refer = result.recommendations.refer;

    return SafeArea(
      child: ListView(padding: const EdgeInsets.fromLTRB(20, 12, 20, 24), children: [
        Row(children: [
          Expanded(child: Text('$date · photo quality ${q.usable ? 'good' : 'low'}', style: SkinText.caption.copyWith(fontSize: 14))),
          CircleIconButton(
            icon: Icons.ios_share,
            label: 'Copy report',
            onPressed: () async {
              await Clipboard.setData(ClipboardData(text: _report(rows)));
              if (context.mounted) {
                ScaffoldMessenger.of(context).showSnackBar(const SnackBar(content: Text('Report copied. Paste it anywhere to share.')));
              }
            },
          ),
        ]),
        const SizedBox(height: 12),
        Row(crossAxisAlignment: CrossAxisAlignment.center, children: [
          Expanded(child: Text(headline(result), style: SkinText.titleL.copyWith(fontSize: 27))),
          const SizedBox(width: 14),
          Semantics(
            button: true,
            label: 'Open face map',
            child: GestureDetector(
              onTap: () => Navigator.of(context).push(MaterialPageRoute<void>(builder: (_) => FaceMapScreen(result: result))),
              child: SizedBox(
                width: 76,
                height: 88,
                child: FaceMapView(photo: s.lastPhoto, overlays: result.overlays, height: 88),
              ),
            ),
          ),
        ]),
        if (!q.usable) ...[
          const SizedBox(height: 16),
          _QualityBanner(quality: q),
        ],
        if (refer != null) ...[
          const SizedBox(height: 12),
          _AlertNote(refer),
        ],
        const SizedBox(height: 20),
        Container(
          decoration: BoxDecoration(
            color: SkinColors.surface,
            border: Border.all(color: SkinColors.line),
            borderRadius: BorderRadius.circular(SkinRadius.l),
          ),
          clipBehavior: Clip.antiAlias,
          child: Column(children: [
            for (final r in rows) ...[
              _ResultRowTile(row: r, onTap: () => openDetail(context, result, r.metric)),
              const Divider(height: 1, color: SkinColors.surfaceMuted),
            ],
            if (beta.isNotEmpty || result.abstained.isNotEmpty)
              Material(
                color: SkinColors.betaBg,
                child: InkWell(
                  onTap: () => Navigator.of(context).push(MaterialPageRoute<void>(builder: (_) => BetaScreen(result: result))),
                  child: ConstrainedBox(
                    constraints: const BoxConstraints(minHeight: 56),
                    child: Padding(
                      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
                      child: Row(children: [
                        Expanded(
                          child: Text('Beta checks: ${[...beta.map((b) => b.name.toLowerCase()), ...result.abstained.keys.map((k) => metricName(k).toLowerCase())].join(', ')}',
                              style: SkinText.label.copyWith(color: SkinColors.betaInk)),
                        ),
                        const Icon(Icons.chevron_right, color: SkinColors.betaInk),
                      ]),
                    ),
                  ),
                ),
              ),
          ]),
        ),
        const SizedBox(height: 16),
        FilledButton(
          onPressed: result.recommendations.ok ? () => onOpenTab(HomeShell.routine) : () => openCamera(context),
          child: Text(result.recommendations.ok ? 'See my routine' : 'Retake photo'),
        ),
        const SizedBox(height: 16),
        const DisclaimerNote(),
      ]),
    );
  }
}

void openDetail(BuildContext context, ScanResult result, Metric metric) {
  Navigator.of(context).push(MaterialPageRoute<void>(
    builder: (_) => metric.type == MetricType.beta && !metric.graded
        ? BetaScreen(result: result)
        : DetailScreen(result: result, metric: metric),
  ));
}

class _ResultRowTile extends StatelessWidget {
  const _ResultRowTile({required this.row, required this.onTap});
  final ResultRow row;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) => InkWell(
        onTap: onTap,
        child: ConstrainedBox(
          constraints: const BoxConstraints(minHeight: 56),
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
            child: Row(children: [
              Expanded(
                child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                  Text(row.caption, style: SkinText.caption),
                  const SizedBox(height: 2),
                  Text(row.value, style: SkinText.label.copyWith(fontSize: 17)),
                ]),
              ),
              BandChip(row.band),
              const SizedBox(width: 6),
              const Icon(Icons.chevron_right, color: SkinColors.inkMuted, size: 20),
            ]),
          ),
        ),
      );
}

class _QualityBanner extends StatelessWidget {
  const _QualityBanner({required this.quality});
  final ImageQuality quality;

  @override
  Widget build(BuildContext context) => Container(
        padding: const EdgeInsets.all(14),
        decoration: BoxDecoration(color: SkinColors.careBg, borderRadius: BorderRadius.circular(SkinRadius.s)),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Text('This photo is not reliable enough', style: SkinText.label.copyWith(color: SkinColors.careInk)),
          const SizedBox(height: 4),
          Text('Scores may be off, so no routine was built.',
              style: SkinText.caption.copyWith(color: SkinColors.careInk)),
          for (final h in quality.failedHints)
            Padding(
              padding: const EdgeInsets.only(top: 6),
              child: Text('• $h', style: SkinText.body.copyWith(color: SkinColors.careInk)),
            ),
          const SizedBox(height: 8),
          OutlinedButton(onPressed: () => openCamera(context), child: const Text('Retake')),
        ]),
      );
}

class _AlertNote extends StatelessWidget {
  const _AlertNote(this.text);
  final String text;

  @override
  Widget build(BuildContext context) => Container(
        padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
        decoration: BoxDecoration(color: SkinColors.alertBg, borderRadius: BorderRadius.circular(SkinRadius.s)),
        child: Text(text, style: SkinText.caption.copyWith(color: SkinColors.alertInk)),
      );
}

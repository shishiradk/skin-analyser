import 'package:intl/intl.dart' show DateFormat;
import 'package:material_ui/material_ui.dart';

import '../state/app_state.dart';
import '../state/history.dart';
import '../state/present.dart';
import '../theme/skin_theme.dart';
import '../widgets/common.dart';
import 'home_shell.dart';
import 'photo_progress.dart';
import 'settings_screen.dart';

/// Design: AppProgress. Trend per metric from the phone's own history, with the photo
/// noise band, unusable photos drawn hollow and left out, diary tags as counts.
class ProgressScreen extends StatefulWidget {
  const ProgressScreen({super.key});

  @override
  State<ProgressScreen> createState() => _ProgressScreenState();
}

const progressMetrics = [('acne', 'Acne'), ('t_zone', 'Oily areas'), ('wrinkle', 'Wrinkles'), ('age', 'Age')];

/// Only some servers grade dark circles, so this choice shows once a scan has a score for them.
const darkCircles = ('under_eye_darkness', 'Dark circles');

/// Headline for a trend, in words: verdict first, never a raw delta alone.
String trendHeadline(MetricTrend t) {
  final good = t.usable;
  if (good.isEmpty) return 'No usable scans yet';
  if (good.length == 1 && t.notCompared > 0) return 'A new trend starts here. Scan again next week to see a change.';
  if (good.length == 1) return 'One scan so far. Scan again next week to see a change.';
  final c = t.sinceFirst;
  if (c == null) return 'This score cannot show a change yet.';      // a reader this app has no change limit for
  final since = DateFormat('d MMM').format(good.first.at);
  return switch (c.verdict) {
    Verdict.withinNoise => 'About the same since $since',
    Verdict.better => 'Better since $since',
    Verdict.worse => 'Higher since $since',
    Verdict.higher => 'Higher since $since',
    Verdict.lower => 'Lower since $since',
  };
}

String? trendNote(MetricTrend t) => switch (t.sinceFirst?.verdict) {
      null => null,
      Verdict.withinNoise => 'Too small a change to count. It may just be the photo.',
      _ => 'Scan again next week to be sure.',
    };

class _ProgressScreenState extends State<ProgressScreen> {
  String _metric = 'acne';

  @override
  Widget build(BuildContext context) {
    final s = AppScope.of(context);
    final choices = [...progressMetrics, if (s.history.any((h) => h.values.containsKey(darkCircles.$1))) darkCircles];
    final (metric, name) = choices.firstWhere((c) => c.$1 == _metric, orElse: () => choices.first);
    final t = trend(s.history, metric);
    final tags = tagCounts(s.history);
    final excluded = t.points.where((p) => !p.usable).length;

    return SafeArea(
      child: ListView(padding: const EdgeInsets.fromLTRB(20, 12, 20, 24), children: [
        const Text('Progress', style: SkinText.titleL),
        const SizedBox(height: 14),
        SingleChildScrollView(
          scrollDirection: Axis.horizontal,
          child: Row(children: [
            for (final (id, label) in choices) ...[
              ChoicePill(label: label, selected: metric == id, onTap: () => setState(() => _metric = id)),
              const SizedBox(width: 8),
            ],
          ]),
        ),
        const SizedBox(height: 16),
        if (!s.keepHistory)
          SkinCard(
            child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
              const Text('History is off', style: SkinText.titleM),
              const SizedBox(height: 6),
              const Text('Turn on "Keep my scores on this phone" to see changes over time.', style: SkinText.body),
              const SizedBox(height: 12),
              OutlinedButton(
                onPressed: () => Navigator.of(context).push(MaterialPageRoute<void>(builder: (_) => const SettingsScreen())),
                child: const Text('Open settings'),
              ),
            ]),
          )
        else
          SkinCard(
            child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
              Text(trendHeadline(t), style: SkinText.titleM),
              if (trendNote(t) case final note?) ...[
                const SizedBox(height: 6),
                Text(note, style: SkinText.body.copyWith(fontSize: 14)),
              ],
              if (t.notCompared > 0) ...[
                const SizedBox(height: 6),
                Text('Scoring has changed, so ${t.notCompared} earlier ${t.notCompared == 1 ? 'scan is' : 'scans are'} not compared.',
                    style: SkinText.body.copyWith(fontSize: 14)),
              ],
              const SizedBox(height: 12),
              if (t.points.isEmpty)
                Padding(
                  padding: const EdgeInsets.symmetric(vertical: 24),
                  child: Center(
                    child: FilledButton(
                      style: FilledButton.styleFrom(minimumSize: const Size(160, 48)),
                      onPressed: () => openCamera(context),
                      child: const Text('Start scan'),
                    ),
                  ),
                )
              else
                Semantics(
                  label: '$name over ${t.points.length} scans. ${trendHeadline(t)}',
                  child: SizedBox(height: 170, child: CustomPaint(size: Size.infinite, painter: TrendPainter(t))),
                ),
              const SizedBox(height: 6),
              Wrap(spacing: 14, runSpacing: 6, children: [
                if (t.noiseBand case final band?)
                  _legend(Container(width: 14, height: 10, decoration: BoxDecoration(color: SkinColors.primarySoft, borderRadius: BorderRadius.circular(2))),
                      'Too small to count (±${band.toStringAsFixed(0)})'),
                if (excluded > 0)
                  _legend(
                    Container(
                      width: 10,
                      height: 10,
                      decoration: BoxDecoration(shape: BoxShape.circle, border: Border.all(color: const Color(0xFF8A9590), width: 2)),
                    ),
                    'Unclear photo, not counted ($excluded)',
                  ),
              ]),
            ]),
          ),
        if (s.photos.supported && s.keepPhotos) ...[
          const SizedBox(height: 12),
          const PhotoProgressCard(),
        ],
        const SizedBox(height: 18),
        const Text('Diary tags you added', style: SkinText.label),
        const SizedBox(height: 10),
        if (tags.isEmpty)
          const Text('Add tags like poor sleep or a new product when you scan.', style: SkinText.caption)
        else
          Wrap(spacing: 8, runSpacing: 8, children: [
            for (final e in tags.entries)
              Container(
                padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
                decoration: BoxDecoration(
                  color: SkinColors.surface,
                  border: Border.all(color: SkinColors.line),
                  borderRadius: BorderRadius.circular(SkinRadius.chip),
                ),
                child: Text('${tagLabel(e.key)} · ${e.value} ${e.value == 1 ? 'week' : 'weeks'}', style: SkinText.caption.copyWith(color: SkinColors.ink)),
              ),
          ]),
      ]),
    );
  }

  Widget _legend(Widget swatch, String text) => Row(mainAxisSize: MainAxisSize.min, children: [
        swatch,
        const SizedBox(width: 6),
        Text(text, style: SkinText.caption.copyWith(fontSize: 12, color: SkinColors.inkSoft)),
      ]);
}

/// Line of usable scans with a noise band around it; unusable scans as hollow dots.
class TrendPainter extends CustomPainter {
  TrendPainter(this.t);
  final MetricTrend t;

  @override
  void paint(Canvas canvas, Size size) {
    if (t.points.isEmpty) return;
    const left = 8.0, right = 8.0, top = 10.0, bottom = 24.0;
    final w = size.width - left - right, h = size.height - top - bottom;
    final values = t.points.map((p) => p.value).toList();
    final band = t.noiseBand ?? 0;
    var lo = values.reduce((a, b) => a < b ? a : b) - band;
    var hi = values.reduce((a, b) => a > b ? a : b) + band;
    if (hi - lo < 1) {
      hi += 1;
      lo -= 1;
    }
    final n = t.points.length;
    double x(int i) => left + (n == 1 ? w / 2 : w * i / (n - 1));
    double y(double v) => top + h * (1 - (v - lo) / (hi - lo));

    final grid = Paint()..color = SkinColors.surfaceMuted;
    for (var i = 0; i <= 2; i++) {
      canvas.drawLine(Offset(left, top + h * i / 2), Offset(left + w, top + h * i / 2), grid);
    }

    final usable = [for (var i = 0; i < n; i++) if (t.points[i].usable) i];
    if (usable.length >= 2 && band > 0) {
      final area = Path()..moveTo(x(usable.first), y(t.points[usable.first].value + band / 2));
      for (final i in usable.skip(1)) {
        area.lineTo(x(i), y(t.points[i].value + band / 2));
      }
      for (final i in usable.reversed) {
        area.lineTo(x(i), y(t.points[i].value - band / 2));
      }
      area.close();
      canvas.drawPath(area, Paint()..color = SkinColors.primarySoft);
    }
    if (usable.length >= 2) {
      final line = Path()..moveTo(x(usable.first), y(t.points[usable.first].value));
      for (final i in usable.skip(1)) {
        line.lineTo(x(i), y(t.points[i].value));
      }
      canvas.drawPath(line, Paint()
        ..color = SkinColors.primary
        ..style = PaintingStyle.stroke
        ..strokeWidth = 3
        ..strokeJoin = StrokeJoin.round);
    }
    for (var i = 0; i < n; i++) {
      final p = t.points[i];
      final c = Offset(x(i), y(p.value));
      if (p.usable) {
        canvas.drawCircle(c, 5, Paint()..color = SkinColors.primary);
      } else {
        canvas.drawCircle(c, 5, Paint()..color = SkinColors.surface);
        canvas.drawCircle(c, 5, Paint()
          ..color = const Color(0xFF8A9590)
          ..style = PaintingStyle.stroke
          ..strokeWidth = 2);
      }
    }
    final fmt = DateFormat('d MMM');
    for (final i in {0, n ~/ 2, n - 1}) {
      final tp = TextPainter(
        text: TextSpan(text: fmt.format(t.points[i].at), style: SkinText.caption.copyWith(fontSize: 11)),
        textDirection: TextDirection.ltr,
      )..layout();
      final dx = (x(i) - tp.width / 2).clamp(0.0, size.width - tp.width);
      tp.paint(canvas, Offset(dx, size.height - tp.height));
    }
  }

  @override
  bool shouldRepaint(covariant TrendPainter old) => old.t != t;
}

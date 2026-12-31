import 'package:intl/intl.dart' show DateFormat;
import 'package:material_ui/material_ui.dart';

import '../state/app_state.dart';
import '../state/history.dart';
import '../state/present.dart';
import '../theme/skin_theme.dart';
import '../widgets/common.dart';
import 'home_shell.dart';
import 'results_screen.dart';
import 'routine_screen.dart';
import 'settings_screen.dart';

/// Design: AppHome. Weekly scan card, today's routine progress, two latest metrics, tip.
class HomeScreen extends StatelessWidget {
  const HomeScreen({super.key, required this.onOpenTab, this.now});
  final void Function(int tab) onOpenTab;
  final DateTime Function()? now;

  static String greeting(DateTime t) => t.hour < 12 ? 'Good morning' : (t.hour < 18 ? 'Good afternoon' : 'Good evening');

  @override
  Widget build(BuildContext context) {
    final s = AppScope.of(context);
    final today = now?.call() ?? DateTime.now();
    final streak = s.streak(today);
    final due = streak.dueOn(today);
    final r = s.lastResult;
    final slot = slotFor(today);
    final steps = slot == 'am' ? (r?.recommendations.am ?? const []) : (r?.recommendations.pm ?? const []);
    final done = steps.where((st) => s.isTicked(today, slot, st.id)).toList();
    final next = steps.where((st) => !s.isTicked(today, slot, st.id)).map((st) => st.name.toLowerCase()).take(2).toList();

    return SafeArea(
      child: ListView(padding: const EdgeInsets.fromLTRB(20, 12, 20, 24), children: [
        Row(children: [
          Expanded(
            child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
              Text(DateFormat('EEEE, d MMMM').format(today), style: SkinText.caption.copyWith(fontSize: 14)),
              const SizedBox(height: 4),
              Text(greeting(today), style: SkinText.titleL),
            ]),
          ),
          CircleIconButton(
            icon: Icons.settings_outlined,
            label: 'Settings',
            onPressed: () => Navigator.of(context).push(MaterialPageRoute<void>(builder: (_) => const SettingsScreen())),
          ),
        ]),
        const SizedBox(height: 18),
        SkinCard(
          color: SkinColors.night,
          padding: const EdgeInsets.all(20),
          onTap: () => openCamera(context),
          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            Row(children: [
              Expanded(
                child: Text(
                  streak.lastScan == null ? 'First scan' : (due ? 'Weekly scan due today' : 'Next scan ${DateFormat('EEEE').format(streak.nextDue!)}'),
                  style: SkinText.chip.copyWith(fontSize: 13, color: SkinColors.mint),
                ),
              ),
              Text('Streak ${streak.weeks}', style: SkinText.caption.copyWith(color: SkinColors.nightTextSoft)),
            ]),
            const SizedBox(height: 8),
            Text(
              streak.lastScan == null ? 'Face a window and follow the hints' : 'Scan in the same spot as last week',
              style: SkinText.titleM.copyWith(color: SkinColors.nightText),
            ),
            const SizedBox(height: 14),
            Container(
              padding: const EdgeInsets.symmetric(horizontal: 18, vertical: 12),
              decoration: BoxDecoration(color: SkinColors.mint, borderRadius: BorderRadius.circular(SkinRadius.chip)),
              child: Text('Start scan', style: SkinText.label.copyWith(color: SkinColors.night)),
            ),
          ]),
        ),
        const SizedBox(height: 12),
        if (steps.isNotEmpty)
          SkinCard(
            onTap: () => onOpenTab(HomeShell.routine),
            child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
              Row(children: [
                Expanded(child: Text(slot == 'am' ? 'Morning routine' : 'Night routine', style: SkinText.label.copyWith(fontSize: 16))),
                Text('${done.length} of ${steps.length}', style: SkinText.label.copyWith(fontSize: 14, color: SkinColors.primary)),
              ]),
              const SizedBox(height: 12),
              ClipRRect(
                borderRadius: BorderRadius.circular(SkinRadius.chip),
                child: LinearProgressIndicator(
                  value: done.length / steps.length,
                  minHeight: 8,
                  backgroundColor: SkinColors.surfaceMuted,
                  color: SkinColors.primary,
                ),
              ),
              const SizedBox(height: 10),
              Text(next.isEmpty ? 'All done for now.' : 'Next: ${next.join(', then ')}', style: SkinText.caption.copyWith(color: SkinColors.inkSoft)),
            ]),
          ),
        if (r != null) ...[
          const SizedBox(height: 12),
          Row(children: [
            for (final id in const ['acne', 't_zone']) ...[
              if (id != 'acne') const SizedBox(width: 12),
              Expanded(child: _MetricTile(metricId: id, onOpenTab: onOpenTab)),
            ],
          ]),
        ],
        const SizedBox(height: 12),
        Container(
          padding: const EdgeInsets.all(16),
          decoration: BoxDecoration(color: SkinColors.primarySoft, borderRadius: BorderRadius.circular(SkinRadius.m)),
          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            const Text('Tip for this week', style: SkinText.label),
            const SizedBox(height: 6),
            Text(weeklyTip(s), style: SkinText.body.copyWith(fontSize: 14, color: const Color(0xFF2E3B36))),
          ]),
        ),
      ]),
    );
  }
}

/// A tip drawn from the routine, so it never invents advice the server did not give.
String weeklyTip(AppState s) {
  final rec = s.lastResult?.recommendations;
  if (rec == null || !rec.ok) return 'Scan in the same spot and light each time.';
  for (final st in rec.pm) {
    // only the steps that dry the skin; `when` on a moisturiser says where it goes
    if (st.when != null && const {'adapalene', 'retinol', 'salicylic_acid'}.contains(st.id)) return '${st.name}: ${st.when}. Mild dryness in the first week is common; keep the moisturiser.';
  }
  return 'Put sunscreen on last, every morning.';
}

class _MetricTile extends StatelessWidget {
  const _MetricTile({required this.metricId, required this.onOpenTab});
  final String metricId;
  final void Function(int tab) onOpenTab;

  @override
  Widget build(BuildContext context) {
    final s = AppScope.of(context);
    final m = s.lastResult?.metric(metricId);
    if (m == null) return const SizedBox.shrink();
    final row = presentMetric(m)!;
    final t = trend(s.history, metricId);
    final c = t.sincePrevious;
    final weeks = t.usable.length >= 2 ? (t.usable.last.at.difference(t.usable.first.at).inDays / 7).round() : 0;
    final first = t.sinceFirst;
    final compared = s.lastResult!.usable;
    final better = compared && first?.verdict == Verdict.better;
    final changeText = !compared
        ? 'Unclear photo'
        : c == null
            ? (t.notCompared > 0 ? 'Scored in a new way' : 'First scan')
            : better
                ? 'Better over $weeks ${weeks == 1 ? 'week' : 'weeks'}'
                : (c.verdict == Verdict.withinNoise ? 'Same as before' : (c.delta < 0 ? 'Lower than before' : 'Higher than before'));
    return SkinCard(
      radius: SkinRadius.m,
      padding: const EdgeInsets.all(16),
      onTap: () => metricId == 'acne' ? openDetail(context, s.lastResult!, m) : onOpenTab(HomeShell.progress),
      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        Text(metricId == 't_zone' ? 'Oily areas' : row.name, style: SkinText.caption),
        const SizedBox(height: 4),
        Text(metricId == 't_zone' && m.tZonePercent != null ? '${m.tZonePercent!.round()}%' : row.value,
            style: SkinText.label.copyWith(fontSize: 20)),
        const SizedBox(height: 4),
        Text(changeText,
            style: SkinText.chip.copyWith(
                fontSize: 12,
                color: better ? SkinColors.primaryInk : SkinColors.inkSoft,
                fontWeight: better ? FontWeight.w600 : FontWeight.w400)),
      ]),
    );
  }
}

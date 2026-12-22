import 'package:intl/intl.dart' show DateFormat;
import 'package:material_ui/material_ui.dart';

import '../api/models.dart';
import '../state/app_state.dart';
import '../state/present.dart';
import '../theme/skin_theme.dart';
import '../widgets/common.dart';
import 'home_shell.dart';
import 'ingredients_screen.dart';

/// Design: AppRoutine. Today's AM/PM steps from the latest scan's recommendations, ticks
/// saved per day, weekly scan streak. Ingredients, never brands.
class RoutineScreen extends StatefulWidget {
  const RoutineScreen({super.key, this.now});

  /// For tests; defaults to the clock.
  final DateTime Function()? now;

  @override
  State<RoutineScreen> createState() => _RoutineScreenState();
}

/// Morning until 3 pm, then night.
String slotFor(DateTime t) => t.hour < 15 ? 'am' : 'pm';

class _RoutineScreenState extends State<RoutineScreen> {
  String? _slot;

  @override
  Widget build(BuildContext context) {
    final s = AppScope.of(context);
    final now = widget.now?.call() ?? DateTime.now();
    final slot = _slot ?? slotFor(now);
    final r = s.lastResult;
    final rec = r?.recommendations;
    final steps = slot == 'am' ? (rec?.am ?? const <RoutineStep>[]) : (rec?.pm ?? const <RoutineStep>[]);
    final done = steps.where((st) => s.isTicked(now, slot, st.id)).length;
    final streak = s.streak(now);
    final at = s.lastResultAt;

    return SafeArea(
      child: ListView(padding: const EdgeInsets.fromLTRB(20, 12, 20, 24), children: [
        const Text("Today's routine", style: SkinText.titleL),
        const SizedBox(height: 6),
        Text(
          at == null ? 'Take a scan to build your routine' : 'Built from your ${DateFormat('d MMM').format(at)} scan · ingredients, no brands',
          style: SkinText.caption.copyWith(fontSize: 14),
        ),
        const SizedBox(height: 16),
        Container(
          padding: const EdgeInsets.symmetric(horizontal: 18, vertical: 16),
          decoration: BoxDecoration(color: SkinColors.night, borderRadius: BorderRadius.circular(SkinRadius.l)),
          child: Row(children: [
            Text('${streak.weeks}', style: SkinText.value.copyWith(fontSize: 36, color: SkinColors.mint)),
            const SizedBox(width: 14),
            Expanded(
              child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                Text('Week streak', style: SkinText.label.copyWith(color: SkinColors.nightText)),
                const SizedBox(height: 2),
                Text(
                  streak.nextDue == null
                      ? 'Scan once a week to start a streak'
                      : 'Next scan ${DateFormat('EEEE').format(streak.nextDue!)} · ${streak.repairsLeftThisMonth} repair left this month',
                  style: SkinText.caption.copyWith(color: SkinColors.nightTextSoft),
                ),
              ]),
            ),
          ]),
        ),
        const SizedBox(height: 16),
        Container(
          padding: const EdgeInsets.all(4),
          decoration: BoxDecoration(color: const Color(0xFFE4E8E4), borderRadius: BorderRadius.circular(SkinRadius.chip)),
          child: Row(children: [
            for (final (id, label) in const [('am', 'Morning'), ('pm', 'Night')])
              Expanded(
                child: Semantics(
                  selected: slot == id,
                  button: true,
                  child: Material(
                    color: slot == id ? SkinColors.surface : Colors.transparent,
                    shape: const StadiumBorder(),
                    child: InkWell(
                      customBorder: const StadiumBorder(),
                      onTap: () => setState(() => _slot = id),
                      child: SizedBox(height: 44, child: Center(child: Text(label, style: SkinText.label))),
                    ),
                  ),
                ),
              ),
          ]),
        ),
        const SizedBox(height: 14),
        if (rec == null || !rec.ok)
          _EmptyRoutine(retake: rec?.status == 'retake')
        else ...[
          Text('$done of ${steps.length} done', style: SkinText.label.copyWith(fontSize: 14, color: SkinColors.primary)),
          const SizedBox(height: 10),
          for (final st in steps) ...[
            _StepTile(
              step: st,
              why: _why(st, rec),
              ticked: s.isTicked(now, slot, st.id),
              onTap: () => s.toggleTick(now, slot, st.id),
            ),
            const SizedBox(height: 10),
          ],
          if (rec.disclaimer != null) Text(rec.disclaimer!, style: SkinText.caption.copyWith(fontSize: 12)),
        ],
        const SizedBox(height: 6),
        TextButton(
          style: TextButton.styleFrom(minimumSize: const Size.fromHeight(44)),
          onPressed: () => Navigator.of(context).push(MaterialPageRoute<void>(builder: (_) => const IngredientsScreen())),
          child: const Text('Check a product you already use'),
        ),
      ]),
    );
  }

  /// "For oily skin type · moderate evidence", from the matching ingredient pick.
  static String _why(RoutineStep st, Recommendations rec) {
    final pick = rec.pickFor(st.id);
    final parts = <String>[
      if (st.when != null) capitalise(st.when!),
      if (pick?.because != null && !pick!.because!.startsWith('everyone')) 'For ${pick.because}',
      if (pick?.evidence != null && pick!.evidence != 'supportive') evidenceLabel(pick.evidence).toLowerCase(),
    ];
    return parts.join(' · ');
  }
}

class _StepTile extends StatelessWidget {
  const _StepTile({required this.step, required this.why, required this.ticked, required this.onTap});
  final RoutineStep step;
  final String why;
  final bool ticked;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) => Semantics(
        checked: ticked,
        button: true,
        child: Material(
          color: SkinColors.surface,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(SkinRadius.m),
            side: BorderSide(color: ticked ? SkinColors.primary : SkinColors.line),
          ),
          child: InkWell(
            borderRadius: BorderRadius.circular(SkinRadius.m),
            onTap: onTap,
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 14),
              child: Row(children: [
                AnimatedContainer(
                  duration: const Duration(milliseconds: 150),
                  width: 28,
                  height: 28,
                  decoration: BoxDecoration(
                    shape: BoxShape.circle,
                    color: ticked ? SkinColors.primary : SkinColors.surface,
                    border: Border.all(color: SkinColors.primary, width: 2),
                  ),
                  child: ticked ? const Icon(Icons.check, size: 16, color: Colors.white) : null,
                ),
                const SizedBox(width: 14),
                Expanded(
                  child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                    Text(step.name, style: SkinText.label.copyWith(fontSize: 16)),
                    if (why.isNotEmpty) ...[const SizedBox(height: 3), Text(why, style: SkinText.caption.copyWith(color: SkinColors.inkSoft))],
                  ]),
                ),
              ]),
            ),
          ),
        ),
      );
}

class _EmptyRoutine extends StatelessWidget {
  const _EmptyRoutine({required this.retake});
  final bool retake;

  @override
  Widget build(BuildContext context) => SkinCard(
        child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
          Text(retake ? 'The last photo was not clear enough to suggest anything.' : 'No routine yet.', style: SkinText.label),
          const SizedBox(height: 6),
          const Text('A routine is built from a scan with a good photo.', style: SkinText.body),
          const SizedBox(height: 12),
          FilledButton(onPressed: () => openCamera(context), child: Text(retake ? 'Retake photo' : 'Start scan')),
        ]),
      );
}

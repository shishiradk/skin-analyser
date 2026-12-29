import 'package:material_ui/material_ui.dart';

import '../api/client.dart';
import '../api/models.dart';
import '../state/app_state.dart';
import '../state/present.dart';
import '../theme/skin_theme.dart';
import '../widgets/common.dart';

/// On the routine page: the skin type the person's own answers point to, or the way to answer.
/// Hidden when the server has no questions and none were used.
class SkinTypeCard extends StatelessWidget {
  const SkinTypeCard({super.key});

  @override
  Widget build(BuildContext context) {
    final s = AppScope.of(context);
    final canAnswer = s.skinQuestions != null;
    final used = s.lastResult?.recommendations.skinType;
    final String title, text;
    if (!s.routineUsesAnswers) {
      if (!canAnswer) return const SizedBox.shrink();
      title = s.skinAnswers.isEmpty ? 'Your answers were removed' : 'Your answers are saved';
      text = s.lastResult == null ? 'Your first scan will use them.' : 'This routine is not updated yet. Tap to try again.';
    } else if (used != null) {
      title = used.label == null ? 'Skin type not clear' : '${capitalise(used.label!)} skin';
      text = capitalise(used.because ?? 'from your answers');
    } else {
      if (!canAnswer) return const SizedBox.shrink();
      title = 'What is your skin type?';
      text = 'A few short questions, to choose your moisturiser.';
    }
    return Padding(
      padding: const EdgeInsets.only(top: 6),
      child: SkinCard(
        radius: SkinRadius.m,
        padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 14),
        onTap: canAnswer
            ? () => Navigator.of(context).push(MaterialPageRoute<void>(builder: (_) => const SkinQuestionsScreen()))
            : null,
        child: Row(children: [
          Expanded(
            child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
              Text(title, style: SkinText.label.copyWith(fontSize: 16)),
              const SizedBox(height: 3),
              Text(text, style: SkinText.caption.copyWith(color: SkinColors.inkSoft)),
            ]),
          ),
          if (canAnswer) const Icon(Icons.chevron_right, color: SkinColors.inkMuted),
        ]),
      ),
    );
  }
}

/// The optional skin questions. The wording comes from the server; any of them can be left out.
class SkinQuestionsScreen extends StatefulWidget {
  const SkinQuestionsScreen({super.key});

  @override
  State<SkinQuestionsScreen> createState() => _SkinQuestionsScreenState();
}

class _SkinQuestionsScreenState extends State<SkinQuestionsScreen> {
  late final Map<String, String> _answers;
  bool _busy = false;
  String? _error;

  @override
  void initState() {
    super.initState();
    _answers = {...AppScope.read(context).skinAnswers};
  }

  static String _label(String answer) => capitalise(answer.replaceAll('_', ' '));

  Future<void> _save() async {
    final s = AppScope.read(context);
    final known = {for (final q in s.skinQuestions?.questions ?? const <SkinQuestion>[]) q.id};
    setState(() {
      _busy = true;
      _error = null;
    });
    try {
      await s.saveSkinAnswers({for (final e in _answers.entries) if (known.contains(e.key)) e.key: e.value});
      if (mounted) Navigator.of(context).pop();
    } on ApiException catch (e) {
      if (!mounted) return;
      setState(() => _error = 'Your answers are saved, but your routine could not be updated. '
          '${const {0, 401, 429, 503}.contains(e.statusCode) ? e.friendly : 'Your next scan will use them.'}');
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final q = AppScope.of(context).skinQuestions;
    return Scaffold(
      body: SafeArea(
        child: ListView(padding: const EdgeInsets.fromLTRB(20, 12, 20, 24), children: [
          const BackHeader(title: 'Your skin type'),
          const SizedBox(height: 12),
          const Text('Skip any you like. Your answers stay on this phone. They are only sent to build your routine and check products.', style: SkinText.body),
          for (final question in q?.questions ?? const <SkinQuestion>[]) ...[
            const SizedBox(height: 24),
            Text(question.text, style: SkinText.label.copyWith(fontSize: 16)),
            const SizedBox(height: 10),
            Wrap(spacing: 10, runSpacing: 10, children: [
              for (final a in q!.answers)
                ChoicePill(
                  label: _label(a),
                  selected: _answers[question.id] == a,
                  // a second tap takes the answer back
                  onTap: () => setState(() => _answers[question.id] == a ? _answers.remove(question.id) : _answers[question.id] = a),
                ),
            ]),
          ],
          const SizedBox(height: 28),
          if (_error != null) ...[
            Semantics(liveRegion: true, child: Text(_error!, style: SkinText.body.copyWith(color: SkinColors.alertInk))),
            const SizedBox(height: 12),
          ],
          FilledButton(onPressed: _busy ? null : _save, child: Text(_busy ? 'Saving…' : 'Save')),
          if (q?.note != null) ...[
            const SizedBox(height: 16),
            Text(q!.note!, style: SkinText.caption),
          ],
        ]),
      ),
    );
  }
}

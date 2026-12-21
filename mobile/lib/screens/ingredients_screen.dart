import 'package:material_ui/material_ui.dart';

import '../api/client.dart';
import '../api/models.dart';
import '../state/app_state.dart';
import '../theme/skin_theme.dart';
import '../widgets/common.dart';

/// Design: AppIngredients. Paste an INCI list; POST /v2/ingredients/check tailors cautions
/// to the last scan (while the server still holds it) and the current routine.
class IngredientsScreen extends StatefulWidget {
  const IngredientsScreen({super.key});

  @override
  State<IngredientsScreen> createState() => _IngredientsScreenState();
}

class _IngredientsScreenState extends State<IngredientsScreen> {
  final _text = TextEditingController();
  IngredientCheck? _result;
  String? _error;
  bool _busy = false;

  @override
  void dispose() {
    _text.dispose();
    super.dispose();
  }

  Future<void> _check() async {
    final s = AppScope.read(context);
    final inci = _text.text.trim();
    if (inci.isEmpty) return;
    FocusScope.of(context).unfocus();
    setState(() {
      _busy = true;
      _error = null;
    });
    final rec = s.lastResult?.recommendations;
    final routine = rec == null ? null : [...rec.am, ...rec.pm].map((e) => e.name).toSet().join(', ');
    // Results live 30 minutes on the server; after that a scan id would only be ignored.
    final fresh = s.lastResultAt != null && DateTime.now().difference(s.lastResultAt!) < const Duration(minutes: 29);
    try {
      final r = await s.client.checkIngredients(inci, routine: routine, scanId: fresh ? s.lastResult?.scanId : null);
      if (mounted) setState(() => _result = r);
    } on ApiException catch (e) {
      if (mounted) setState(() => _error = e.friendly);
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final r = _result;
    return Scaffold(
      body: SafeArea(
        child: ListView(padding: const EdgeInsets.fromLTRB(20, 12, 20, 24), children: [
          const BackHeader(title: 'Check a product'),
          const SizedBox(height: 16),
          const Text('Ingredient list from the label', style: SkinText.label),
          const SizedBox(height: 8),
          TextField(
            controller: _text,
            minLines: 3,
            maxLines: 6,
            style: SkinText.body.copyWith(color: SkinColors.ink, fontSize: 14),
            decoration: const InputDecoration(hintText: 'Aqua, Glycerin, Niacinamide, …'),
          ),
          const SizedBox(height: 10),
          Row(children: [
            Expanded(
              child: FilledButton(
                style: FilledButton.styleFrom(minimumSize: const Size.fromHeight(48)),
                onPressed: _busy ? null : _check,
                child: _busy ? const SizedBox(width: 20, height: 20, child: CircularProgressIndicator(strokeWidth: 2, color: Colors.white)) : const Text('Check'),
              ),
            ),
            const SizedBox(width: 10),
            Expanded(
              child: OutlinedButton(
                style: OutlinedButton.styleFrom(minimumSize: const Size.fromHeight(48)),
                onPressed: () => ScaffoldMessenger.of(context).showSnackBar(
                    const SnackBar(content: Text('Reading a label photo is not built yet. Type or paste the list for now.'))),
                child: const Text('Photo of label'),
              ),
            ),
          ]),
          if (_error != null) ...[
            const SizedBox(height: 12),
            Text(_error!, style: SkinText.body.copyWith(color: SkinColors.alertInk)),
          ],
          if (r != null) ...[
            const SizedBox(height: 16),
            Text(ingredientHeadline(r), style: SkinText.titleM.copyWith(fontSize: 20)),
            const SizedBox(height: 10),
            Container(
              decoration: BoxDecoration(
                color: SkinColors.surface,
                border: Border.all(color: SkinColors.line),
                borderRadius: BorderRadius.circular(SkinRadius.l),
              ),
              child: Column(children: [
                for (final g in r.good) _Item(tag: 'Suits', bg: SkinColors.primarySoft, fg: SkinColors.primaryInk, text: g),
                for (final f in r.flags)
                  f.level == 'caution'
                      ? _Item(tag: 'Clash', bg: SkinColors.careBg, fg: SkinColors.careInk, text: f.message)
                      : _Item(tag: 'Note', bg: SkinColors.surfaceMuted, fg: const Color(0xFF2E3B36), text: f.message),
                if (r.found.isNotEmpty)
                  _Item(
                    tag: 'Found',
                    bg: SkinColors.surfaceMuted,
                    fg: const Color(0xFF2E3B36),
                    text: r.found.entries.map((e) => '${e.value.join(', ')} (${e.key})').join('; '),
                  ),
              ]),
            ),
            const SizedBox(height: 10),
            Text(
              '${r.scanUsed ? 'Checked against your last scan and current routine. ' : 'Not matched to a scan. '}Not a safety test or allergy check.',
              style: SkinText.caption.copyWith(fontSize: 12),
            ),
          ],
        ]),
      ),
    );
  }
}

String ingredientHeadline(IngredientCheck r) {
  final clashes = r.flags.where((f) => f.level == 'caution').length;
  if (r.found.isEmpty && r.good.isEmpty && r.flags.isEmpty) return 'Nothing we know how to check';
  if (clashes == 0) return r.good.isEmpty ? 'No clashes found' : 'Fits your skin';
  final word = clashes == 1 ? 'one clash' : '$clashes clashes';
  return r.good.isEmpty ? 'Watch out: $word' : 'Fits your skin, with $word';
}

class _Item extends StatelessWidget {
  const _Item({required this.tag, required this.bg, required this.fg, required this.text});
  final String tag;
  final Color bg;
  final Color fg;
  final String text;

  @override
  Widget build(BuildContext context) => Container(
        padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 13),
        decoration: const BoxDecoration(border: Border(bottom: BorderSide(color: SkinColors.surfaceMuted))),
        child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Padding(padding: const EdgeInsets.only(top: 2), child: TagPill(tag, bg: bg, fg: fg)),
          const SizedBox(width: 12),
          Expanded(child: Text(text, style: SkinText.body.copyWith(color: SkinColors.ink))),
        ]),
      );
}

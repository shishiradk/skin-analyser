import 'package:material_ui/material_ui.dart';

import '../state/app_state.dart';
import '../theme/skin_theme.dart';
import '../widgets/common.dart';
import 'home_shell.dart';

/// Design: AppProfile ("About you"), three short questions, one per page.
/// Answers only reorder results; every scan still runs all checks.
class ProfileScreen extends StatefulWidget {
  const ProfileScreen({super.key});

  @override
  State<ProfileScreen> createState() => _ProfileScreenState();
}

class _Concern {
  const _Concern(this.label, this.metricId, {this.beta = false});
  final String label;
  final String metricId;
  final bool beta;
}

class _ProfileScreenState extends State<ProfileScreen> {
  static const concerns = [
    _Concern('Acne', 'acne'),
    _Concern('Oily areas', 't_zone'),
    _Concern('Fine lines', 'wrinkle'),
    _Concern('Dark circles', 'under_eye_darkness', beta: true),
    _Concern('Dark spots', 'dark_spots', beta: true),
    _Concern('Redness', 'redness', beta: true),
    _Concern('Pores', 'pores', beta: true),
  ];
  static const sunAnswers = ['Burns easily, rarely tans', 'Burns a little, then tans', 'Rarely burns, tans easily', 'Not sure'];

  int _page = 0;
  final Set<String> _focus = {};
  String? _sun;
  bool _keepHistory = true;
  bool _backup = true;
  bool _keepPhotos = true;

  @override
  void initState() {
    super.initState();
    final s = AppScope.read(context);
    _focus.addAll(s.focus);
    _sun = s.sunReaction;
    _keepHistory = s.keepHistory;
    _backup = s.backupOnServer;
    _keepPhotos = s.keepPhotos;
  }

  Future<void> _finish({bool skip = false}) async {
    final s = AppScope.read(context);
    if (skip && _page < 2) {
      setState(() => _page++);
      return;
    }
    await s.saveProfile(
      focus: [for (final c in concerns) if (_focus.contains(c.metricId)) c.metricId],
      sunReaction: _sun,
      keepHistory: _keepHistory,
      backupOnServer: _backup,
      keepPhotos: _keepPhotos,
    );
    if (!mounted) return;
    // _Root now shows the shell; drop this route and open the camera on top.
    Navigator.of(context).popUntil((r) => r.isFirst);
    WidgetsBinding.instance.addPostFrameCallback((_) {
      final ctx = HomeShell.shellKey.currentContext;
      if (ctx != null) openCamera(ctx);
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: SafeArea(
        child: Padding(
          padding: const EdgeInsets.fromLTRB(24, 16, 24, 20),
          child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
            Row(children: [
              CircleIconButton(
                icon: Icons.arrow_back_ios_new,
                label: 'Back',
                onPressed: () => _page == 0 ? Navigator.of(context).pop() : setState(() => _page--),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: ClipRRect(
                  borderRadius: BorderRadius.circular(3),
                  child: LinearProgressIndicator(
                    value: (_page + 1) / 3,
                    minHeight: 6,
                    backgroundColor: SkinColors.line,
                    color: SkinColors.primary,
                  ),
                ),
              ),
              const SizedBox(width: 12),
              Text('${_page + 1} of 3', style: SkinText.caption),
            ]),
            Expanded(child: SingleChildScrollView(child: [_concernsPage(), _sunPage(), _historyPage()][_page])),
            FilledButton(
              onPressed: () => _page < 2 ? setState(() => _page++) : _finish(),
              child: Text(_page < 2 ? 'Continue' : 'Start my first scan'),
            ),
            TextButton(
              style: TextButton.styleFrom(minimumSize: const Size.fromHeight(44)),
              onPressed: () => _finish(skip: true),
              child: const Text('Skip'),
            ),
          ]),
        ),
      ),
    );
  }

  Widget _concernsPage() => Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        const SizedBox(height: 24),
        const Text('What would you like help with?', style: SkinText.titleL),
        const SizedBox(height: 8),
        const Text('Pick any. We show them first where we can.', style: SkinText.body),
        const SizedBox(height: 20),
        Wrap(spacing: 10, runSpacing: 10, children: [
          for (final c in concerns)
            ChoicePill(
              label: c.beta ? '${c.label} · beta' : c.label,
              selected: _focus.contains(c.metricId),
              onTap: () => setState(() => _focus.contains(c.metricId) ? _focus.remove(c.metricId) : _focus.add(c.metricId)),
            ),
        ]),
      ]);

  Widget _sunPage() => Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        const SizedBox(height: 24),
        const Text('How does sun affect your skin?', style: SkinText.titleL),
        const SizedBox(height: 8),
        const Text('For sunscreen advice.', style: SkinText.body),
        const SizedBox(height: 16),
        for (final a in sunAnswers) ...[
          _OptionTile(label: a, selected: _sun == a, onTap: () => setState(() => _sun = a)),
          const SizedBox(height: 10),
        ],
      ]);

  Widget _historyPage() => Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        const SizedBox(height: 24),
        const Text('Keep track of changes?', style: SkinText.titleL),
        const SizedBox(height: 8),
        const Text('You can change this any time in Settings.', style: SkinText.body),
        const SizedBox(height: 16),
        _OptionTile(
          label: 'Keep my scores on this phone',
          selected: _keepHistory,
          onTap: () => setState(() => _keepHistory = !_keepHistory),
        ),
        const SizedBox(height: 10),
        _OptionTile(
          label: 'Also save my scores on the server',
          selected: _backup,
          onTap: () => setState(() => _backup = !_backup),
        ),
        if (AppScope.read(context).photos.supported) ...[
          const SizedBox(height: 10),
          _OptionTile(
            label: 'Keep one photo a day on this phone',
            selected: _keepPhotos,
            onTap: () => setState(() => _keepPhotos = !_keepPhotos),
          ),
        ],
      ]);
}

class _OptionTile extends StatelessWidget {
  const _OptionTile({required this.label, required this.selected, required this.onTap});
  final String label;
  final bool selected;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) => Semantics(
        selected: selected,
        button: true,
        child: Material(
          color: selected ? SkinColors.primarySoft : SkinColors.surface,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(SkinRadius.s),
            side: BorderSide(color: selected ? SkinColors.primary : SkinColors.line, width: selected ? 2 : 1),
          ),
          child: InkWell(
            borderRadius: BorderRadius.circular(SkinRadius.s),
            onTap: onTap,
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 13),
              child: Row(children: [
                Expanded(
                    child: Text(label,
                        style: SkinText.bodyL.copyWith(fontSize: 15, fontWeight: selected ? FontWeight.w600 : FontWeight.w400))),
                if (selected) const Icon(Icons.check, color: SkinColors.primary, size: 20),
              ]),
            ),
          ),
        ),
      );
}

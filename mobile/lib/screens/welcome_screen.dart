import 'package:material_ui/material_ui.dart';

import '../state/app_state.dart';
import '../theme/skin_theme.dart';
import 'home_shell.dart';
import 'profile_screen.dart';

/// Design: AppWelcome. Night background, mint accents.
class WelcomeScreen extends StatelessWidget {
  const WelcomeScreen({super.key});

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: SkinColors.night,
      body: SafeArea(
        child: Padding(
          padding: const EdgeInsets.fromLTRB(24, 24, 24, 24),
          child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
            Row(children: [
              const _Logo(),
              const SizedBox(width: 8),
              Text('Skin Analyser', style: SkinText.titleM.copyWith(fontSize: 18, color: SkinColors.nightText)),
            ]),
            const Expanded(child: Center(child: _ScanFrameFace())),
            Text('Know your skin.\nSee exactly why.',
                style: SkinText.titleL.copyWith(fontSize: 34, height: 1.08, color: SkinColors.nightText)),
            const SizedBox(height: 14),
            Text(
              'One selfie, six checks, and a routine made of ingredients, not brands. Your photo is deleted after each scan.',
              style: SkinText.body.copyWith(fontSize: 16, color: SkinColors.nightTextSoft),
            ),
            const SizedBox(height: 24),
            const _Dots(),
            const SizedBox(height: 24),
            FilledButton(
              style: FilledButton.styleFrom(backgroundColor: SkinColors.mint, foregroundColor: SkinColors.night),
              onPressed: () => Navigator.of(context).push(MaterialPageRoute<void>(builder: (_) => const ProfileScreen())),
              child: const Text('Get started'),
            ),
            const SizedBox(height: 6),
            TextButton(
              style: TextButton.styleFrom(foregroundColor: SkinColors.nightText, minimumSize: const Size.fromHeight(48)),
              onPressed: () async {
                final state = AppScope.read(context);
                await state.skipOnboarding();
                if (context.mounted) {
                  // the shell replaces this screen; open the camera on top of it
                  WidgetsBinding.instance.addPostFrameCallback((_) {
                    final ctx = HomeShell.shellKey.currentContext;
                    if (ctx != null) openCamera(ctx);
                  });
                }
              },
              child: Text('Scan now, set up later', style: SkinText.label.copyWith(fontSize: 16, color: SkinColors.nightText)),
            ),
          ]),
        ),
      ),
    );
  }
}

class _Logo extends StatelessWidget {
  const _Logo();
  @override
  Widget build(BuildContext context) => Container(
        width: 24,
        height: 24,
        decoration: BoxDecoration(shape: BoxShape.circle, border: Border.all(color: SkinColors.mint, width: 2.2)),
        alignment: Alignment.center,
        child: Container(width: 9, height: 9, decoration: const BoxDecoration(shape: BoxShape.circle, color: SkinColors.mint)),
      );
}

class _Dots extends StatelessWidget {
  const _Dots();
  @override
  Widget build(BuildContext context) => Row(children: [
        Container(width: 22, height: 6, decoration: BoxDecoration(color: SkinColors.mint, borderRadius: BorderRadius.circular(3))),
        for (var i = 0; i < 2; i++) ...[
          const SizedBox(width: 6),
          Container(width: 6, height: 6, decoration: BoxDecoration(color: const Color(0xFF47615A), borderRadius: BorderRadius.circular(3))),
        ],
      ]);
}

/// Face inside scan-corner brackets with a mint scan line.
class _ScanFrameFace extends StatelessWidget {
  const _ScanFrameFace();
  @override
  Widget build(BuildContext context) => Semantics(
        label: 'Illustrated face with a scan frame around it',
        image: true,
        child: SizedBox(width: 250, height: 275, child: CustomPaint(painter: _FramePainter())),
      );
}

class _FramePainter extends CustomPainter {
  @override
  void paint(Canvas canvas, Size size) {
    canvas.scale(size.width / 300, size.height / 330);
    final corner = Paint()
      ..color = SkinColors.mint
      ..style = PaintingStyle.stroke
      ..strokeWidth = 4
      ..strokeCap = StrokeCap.round;
    for (final p in [
      [const Offset(30, 60), const Offset(30, 30), const Offset(60, 30)],
      [const Offset(240, 30), const Offset(270, 30), const Offset(270, 60)],
      [const Offset(270, 270), const Offset(270, 300), const Offset(240, 300)],
      [const Offset(60, 300), const Offset(30, 300), const Offset(30, 270)],
    ]) {
      canvas.drawPath(Path()..moveTo(p[0].dx, p[0].dy)..lineTo(p[1].dx, p[1].dy)..lineTo(p[2].dx, p[2].dy), corner);
    }
    canvas.drawOval(Rect.fromCenter(center: const Offset(150, 165), width: 184, height: 244), Paint()..color = const Color(0xFFC9A88C));
    final s = Paint()
      ..style = PaintingStyle.stroke
      ..strokeCap = StrokeCap.round
      ..strokeWidth = 3
      ..color = const Color(0xFF3B2A20);
    canvas.drawPath(Path()..moveTo(106, 140)..quadraticBezierTo(122, 131, 136, 140), s);
    canvas.drawPath(Path()..moveTo(164, 140)..quadraticBezierTo(178, 131, 194, 140), s);
    canvas.drawPath(Path()..moveTo(150, 150)..lineTo(146, 192)..quadraticBezierTo(150, 198, 157, 194), s..color = const Color(0xFF8B6248));
    canvas.drawPath(Path()..moveTo(126, 230)..quadraticBezierTo(150, 244, 174, 230), s..color = const Color(0xFF8E4A40)..strokeWidth = 3.5);
    canvas.drawLine(const Offset(40, 176), const Offset(260, 176), Paint()..color = SkinColors.mint.withValues(alpha: 0.8)..strokeWidth = 2);
  }

  @override
  bool shouldRepaint(covariant CustomPainter oldDelegate) => false;
}

import 'dart:convert';
import 'dart:typed_data';

import 'package:material_ui/material_ui.dart';

import '../api/models.dart';
import '../theme/skin_theme.dart';

/// Round 44 px icon button used for back, close, share and settings in the designs.
class CircleIconButton extends StatelessWidget {
  const CircleIconButton({super.key, required this.icon, required this.label, this.onPressed, this.dark = false});
  final IconData icon;
  final String label;
  final VoidCallback? onPressed;
  final bool dark;

  @override
  Widget build(BuildContext context) => Semantics(
        button: true,
        label: label,
        child: Material(
          color: dark ? SkinColors.night : SkinColors.surface,
          shape: CircleBorder(side: dark ? BorderSide.none : const BorderSide(color: SkinColors.line)),
          child: InkWell(
            customBorder: const CircleBorder(),
            onTap: onPressed,
            child: SizedBox(
              width: 44,
              height: 44,
              child: Icon(icon, size: 20, color: dark ? SkinColors.nightText : SkinColors.ink),
            ),
          ),
        ),
      );
}

class BackHeader extends StatelessWidget {
  const BackHeader({super.key, required this.title, this.onBack});
  final String title;
  final VoidCallback? onBack;

  @override
  Widget build(BuildContext context) => Row(children: [
        CircleIconButton(
          icon: Icons.arrow_back_ios_new,
          label: 'Back',
          onPressed: onBack ?? () => Navigator.of(context).maybePop(),
        ),
        const SizedBox(width: 12),
        Expanded(child: Text(title, style: SkinText.titleM.copyWith(fontSize: 24))),
      ]);
}

/// Selectable pill (onboarding concerns, progress metric picker).
class ChoicePill extends StatelessWidget {
  const ChoicePill({super.key, required this.label, required this.selected, required this.onTap});
  final String label;
  final bool selected;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) => Semantics(
        selected: selected,
        button: true,
        child: Material(
          color: selected ? SkinColors.primary : SkinColors.surface,
          shape: StadiumBorder(side: selected ? BorderSide.none : const BorderSide(color: SkinColors.line)),
          child: InkWell(
            customBorder: const StadiumBorder(),
            onTap: onTap,
            child: ConstrainedBox(
              constraints: const BoxConstraints(minHeight: 44),
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
                child: Text(label,
                    style: SkinText.label.copyWith(
                        fontSize: 14,
                        fontWeight: selected ? FontWeight.w600 : FontWeight.w400,
                        color: selected ? Colors.white : SkinColors.ink)),
              ),
            ),
          ),
        ),
      );
}

/// White rounded card with the design's hairline border.
class SkinCard extends StatelessWidget {
  const SkinCard({super.key, required this.child, this.padding = const EdgeInsets.all(18), this.color, this.radius = SkinRadius.l, this.onTap});
  final Widget child;
  final EdgeInsets padding;
  final Color? color;
  final double radius;
  final VoidCallback? onTap;

  @override
  Widget build(BuildContext context) {
    final shape = RoundedRectangleBorder(
      borderRadius: BorderRadius.circular(radius),
      side: color == null ? const BorderSide(color: SkinColors.line) : BorderSide.none,
    );
    return Material(
      color: color ?? SkinColors.surface,
      shape: shape,
      clipBehavior: Clip.antiAlias,
      child: InkWell(onTap: onTap, child: Padding(padding: padding, child: child)),
    );
  }
}

/// Small coloured pill with a word, for confidence and tags.
class TagPill extends StatelessWidget {
  const TagPill(this.text, {super.key, this.bg = SkinColors.primarySoft, this.fg = SkinColors.primaryInk});
  final String text;
  final Color bg;
  final Color fg;

  @override
  Widget build(BuildContext context) => Container(
        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
        decoration: BoxDecoration(color: bg, borderRadius: BorderRadius.circular(SkinRadius.chip)),
        child: Text(text, style: SkinText.chip.copyWith(color: fg, fontSize: 13)),
      );
}

/// The illustrated face used where no photo is available (design's SVG, redrawn).
class FaceIllustration extends StatelessWidget {
  const FaceIllustration({super.key, this.size = 110, this.scanLine = false, this.skin = const Color(0xFFD8B496)});
  final double size;
  final bool scanLine;
  final Color skin;

  @override
  Widget build(BuildContext context) => SizedBox(
        width: size,
        height: size * 330 / 300,
        child: CustomPaint(painter: _FacePainter(skin, scanLine)),
      );
}

class _FacePainter extends CustomPainter {
  _FacePainter(this.skin, this.scanLine);
  final Color skin;
  final bool scanLine;

  @override
  void paint(Canvas canvas, Size size) {
    canvas.scale(size.width / 300, size.height / 330);
    canvas.drawOval(Rect.fromCenter(center: const Offset(150, 170), width: 208, height: 276), Paint()..color = skin);
    final stroke = Paint()
      ..style = PaintingStyle.stroke
      ..strokeCap = StrokeCap.round
      ..strokeWidth = 6
      ..color = const Color(0xFF3B2A20);
    canvas.drawPath(Path()..moveTo(100, 140)..quadraticBezierTo(118, 130, 134, 140), stroke);
    canvas.drawPath(Path()..moveTo(166, 140)..quadraticBezierTo(182, 130, 200, 140), stroke);
    canvas.drawPath(
        Path()..moveTo(122, 238)..quadraticBezierTo(150, 254, 178, 238), stroke..color = const Color(0xFF9C4F45)..strokeWidth = 7);
    if (scanLine) {
      canvas.drawLine(const Offset(20, 176), const Offset(280, 176), Paint()..color = SkinColors.mint..strokeWidth = 3);
    }
  }

  @override
  bool shouldRepaint(covariant _FacePainter old) => old.skin != skin || old.scanLine != scanLine;
}

/// Tint colours for face-map layers. Always labelled in a legend, never colour alone.
Color layerColor(String id) => switch (id) {
      'wrinkle' => SkinColors.alert,
      't_zone' => SkinColors.primary,
      'face_rest' => const Color(0xFF5B7A99),
      _ => SkinColors.betaLine,
    };

Uint8List? decodeDataUrl(String dataUrl) {
  final i = dataUrl.indexOf(',');
  if (i < 0) return null;
  try {
    return base64Decode(dataUrl.substring(i + 1));
  } catch (_) {
    return null;
  }
}

/// The face map: the person's photo with mask layers drawn into their bbox (API.md
/// "How to draw it"). Without the photo (e.g. after a restart) it falls back to the drawing.
class FaceMapView extends StatelessWidget {
  const FaceMapView({super.key, required this.photo, required this.overlays, this.visibleLayers, this.height = 160});
  final Uint8List? photo;
  final Overlays? overlays;

  /// Layer ids to draw. Null draws the layers marked default_on.
  final Set<String>? visibleLayers;
  final double height;

  @override
  Widget build(BuildContext context) {
    final o = overlays;
    if (photo == null || o == null || o.imageWidth <= 0 || o.imageHeight <= 0) {
      final drawing = FaceIllustration(size: height * 0.8);
      return Container(
        height: height,
        decoration: BoxDecoration(color: SkinColors.surfaceMuted, borderRadius: BorderRadius.circular(SkinRadius.l)),
        alignment: Alignment.center,
        clipBehavior: Clip.antiAlias,
        // a server without overlays still gets the person's own photo, just with no layers
        child: photo == null
            ? drawing
            : SizedBox.expand(
                child: Image.memory(photo!,
                    fit: BoxFit.cover, gaplessPlayback: true, errorBuilder: (_, _, _) => Center(child: drawing)),
              ),
      );
    }
    final layers = o.layers.where((l) => visibleLayers == null ? l.defaultOn : visibleLayers!.contains(l.id));
    return Container(
      height: height,
      decoration: BoxDecoration(color: SkinColors.surfaceMuted, borderRadius: BorderRadius.circular(SkinRadius.l)),
      alignment: Alignment.center,
      clipBehavior: Clip.antiAlias,
      child: AspectRatio(
        aspectRatio: o.imageWidth / o.imageHeight,
        child: LayoutBuilder(builder: (context, box) {
          final sx = box.maxWidth / o.imageWidth, sy = box.maxHeight / o.imageHeight;
          return Stack(fit: StackFit.expand, children: [
            Image.memory(photo!, fit: BoxFit.fill, gaplessPlayback: true, errorBuilder: (_, _, _) => const Center(child: FaceIllustration())),
            for (final l in layers)
              if (decodeDataUrl(l.png) case final bytes?)
                Positioned(
                  left: l.bbox[0] * sx,
                  top: l.bbox[1] * sy,
                  width: (l.bbox[2] - l.bbox[0]) * sx,
                  height: (l.bbox[3] - l.bbox[1]) * sy,
                  child: Opacity(
                    opacity: 0.55,
                    // white pixels + alpha mask, tinted with srcIn as API.md describes
                    child: Image.memory(bytes,
                        fit: BoxFit.fill,
                        color: layerColor(l.id),
                        colorBlendMode: BlendMode.srcIn,
                        errorBuilder: (_, _, _) => const SizedBox.shrink()),
                  ),
                ),
          ]);
        }),
      ),
    );
  }
}

/// Disclaimer the API asks every results screen to show.
class DisclaimerNote extends StatelessWidget {
  const DisclaimerNote(this.text, {super.key});
  final String? text;

  @override
  Widget build(BuildContext context) => Text(
        text ?? 'Research demo. Not a medical device and not medical advice.',
        style: SkinText.caption.copyWith(fontSize: 12),
      );
}

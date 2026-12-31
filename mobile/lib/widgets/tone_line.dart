import 'package:material_ui/material_ui.dart';

import '../theme/skin_theme.dart';

/// Skin tone on a line from very light to dark, with a mark where this photo sits. A mark, not a
/// filled bar: more or less of it is not better or worse.
class ToneLine extends StatelessWidget {
  const ToneLine({super.key, required this.ita, this.unsure = false});

  /// Individual Typology Angle in degrees, higher is lighter.
  final double ita;
  final bool unsure;

  /// Name, lowest angle and swatch. The edges are ITA_BANDS in serve/concerns.py.
  static const bands = [
    ('Very light', 55.0, Color(0xFFF6E0D0)),
    ('Light', 41.0, Color(0xFFEBC8AC)),
    ('Intermediate', 28.0, Color(0xFFD9AA84)),
    ('Tan', 10.0, Color(0xFFBC865C)),
    ('Brown', -30.0, Color(0xFF85573A)),
    ('Dark', -60.0, Color(0xFF4A3024)),
  ];
  static const _lightest = 75.0;

  static int bandOf(double ita) {
    final i = bands.indexWhere((b) => ita > b.$2);
    return i < 0 ? bands.length - 1 : i;
  }

  /// 0 at the light end, 1 at the dark end. Every band is equally wide.
  static double position(double ita) {
    final i = bandOf(ita);
    final top = i == 0 ? _lightest : bands[i - 1].$2, low = bands[i].$2;
    return (i + ((top - ita) / (top - low)).clamp(0.0, 1.0)) / bands.length;
  }

  static String meaning(double ita) {
    final i = bandOf(ita);
    if (i == 0) return 'The lightest of six groups.';
    if (i == bands.length - 1) return 'The darkest of six groups.';
    return '${bands[i].$1} means between ${bands[i - 1].$1.toLowerCase()} and ${bands[i + 1].$1.toLowerCase()}.';
  }

  @override
  Widget build(BuildContext context) {
    const mark = 22.0;
    return Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
      Semantics(
        label: 'Skin tone line from very light to dark. Yours: ${bands[bandOf(ita)].$1}',
        child: LayoutBuilder(
          builder: (_, box) => SizedBox(
            height: mark,
            child: Stack(alignment: Alignment.center, children: [
              ClipRRect(
                borderRadius: BorderRadius.circular(SkinRadius.chip),
                child: Row(children: [for (final b in bands) Expanded(child: Container(height: 12, color: b.$3))]),
              ),
              Positioned(
                left: (box.maxWidth - mark) * position(ita),
                child: Container(
                  key: const Key('tone-mark'),
                  width: mark,
                  height: mark,
                  decoration: BoxDecoration(
                    color: bands[bandOf(ita)].$3,
                    shape: BoxShape.circle,
                    border: Border.all(color: SkinColors.ink, width: 3),
                  ),
                ),
              ),
            ]),
          ),
        ),
      ),
      const SizedBox(height: 6),
      Row(mainAxisAlignment: MainAxisAlignment.spaceBetween, children: [
        Text(bands.first.$1, style: SkinText.caption),
        Text(bands.last.$1, style: SkinText.caption),
      ]),
      const SizedBox(height: 6),
      Text(
        '${meaning(ita)} ${unsure ? 'The light was not good enough to be sure.' : 'The light in the photo can move it.'}',
        style: SkinText.caption,
      ),
    ]);
  }
}

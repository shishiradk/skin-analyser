// Skin Analyser design tokens for Flutter (Material 3).
// Source of truth: tokens.json in the same folder.
// Fonts: bundle Inter and Space Grotesk under assets/fonts and declare them
// in pubspec.yaml with family names 'Inter' and 'SpaceGrotesk'
// (both are SIL Open Font License), so the app works offline.
import 'package:material_ui/material_ui.dart';

class SkinColors {
  static const bg = Color(0xFFF5F6F3);
  static const surface = Color(0xFFFFFFFF);
  static const surfaceMuted = Color(0xFFECEFEA);
  static const line = Color(0xFFD9DED9);
  static const ink = Color(0xFF13201B);
  static const inkSoft = Color(0xFF4A5752);
  static const inkMuted = Color(0xFF66716C);
  static const primary = Color(0xFF13685A);
  static const primarySoft = Color(0xFFDCEEE9);
  static const primaryInk = Color(0xFF0D4A40);
  static const night = Color(0xFF0F1F1A);
  static const nightRaised = Color(0xFF172B25);
  static const nightText = Color(0xFFF2F5F1);
  static const nightTextSoft = Color(0xFFC9D4CF);
  static const mint = Color(0xFF7FD8C4);
  static const careBg = Color(0xFFFBEFD6);
  static const careInk = Color(0xFF7A4E00);
  static const alertBg = Color(0xFFFBE3D8);
  static const alertInk = Color(0xFF8A3416);
  static const alert = Color(0xFFB4471F);
  static const betaBg = Color(0xFFECE9F7);
  static const betaInk = Color(0xFF4A3D96);
  static const betaLine = Color(0xFF8B7FD0);
}

class SkinSpace {
  static const xxs = 4.0, xs = 8.0, s = 12.0, m = 16.0, l = 20.0, xl = 24.0, xxl = 32.0;
}

class SkinRadius {
  static const s = 14.0, m = 18.0, l = 22.0, xl = 28.0, chip = 999.0;
}

/// Result bands. Always show the label text, never colour alone.
enum SkinBand { fine, someCare, info, beta }

extension SkinBandStyle on SkinBand {
  String get label => const {
        SkinBand.fine: 'Fine',
        SkinBand.someCare: 'Some care',
        SkinBand.info: 'Info',
        SkinBand.beta: 'Beta',
      }[this]!;
  Color get bg => const {
        SkinBand.fine: SkinColors.primarySoft,
        SkinBand.someCare: SkinColors.careBg,
        SkinBand.info: SkinColors.surfaceMuted,
        SkinBand.beta: SkinColors.betaBg,
      }[this]!;
  Color get fg => const {
        SkinBand.fine: SkinColors.primaryInk,
        SkinBand.someCare: SkinColors.careInk,
        SkinBand.info: Color(0xFF2E3B36),
        SkinBand.beta: SkinColors.betaInk,
      }[this]!;
}

class SkinText {
  static const _display = 'SpaceGrotesk';
  static const _body = 'Inter';
  static const titleL = TextStyle(fontFamily: _display, fontSize: 28, fontWeight: FontWeight.w700, height: 1.15, color: SkinColors.ink);
  static const titleM = TextStyle(fontFamily: _display, fontSize: 22, fontWeight: FontWeight.w700, height: 1.2, color: SkinColors.ink);
  static const value = TextStyle(fontFamily: _display, fontSize: 34, fontWeight: FontWeight.w700, height: 1.1, color: SkinColors.ink);
  static const bodyL = TextStyle(fontFamily: _body, fontSize: 17, height: 1.5, color: SkinColors.ink);
  static const body = TextStyle(fontFamily: _body, fontSize: 15, height: 1.5, color: SkinColors.inkSoft);
  static const label = TextStyle(fontFamily: _body, fontSize: 15, fontWeight: FontWeight.w600, height: 1.3, color: SkinColors.ink);
  static const caption = TextStyle(fontFamily: _body, fontSize: 13, height: 1.45, color: SkinColors.inkMuted);
  static const chip = TextStyle(fontFamily: _body, fontSize: 12, fontWeight: FontWeight.w600, height: 1.2);
}

ThemeData skinTheme() {
  final scheme = ColorScheme.fromSeed(
    seedColor: SkinColors.primary,
    brightness: Brightness.light,
  ).copyWith(
    primary: SkinColors.primary,
    onPrimary: Colors.white,
    primaryContainer: SkinColors.primarySoft,
    onPrimaryContainer: SkinColors.primaryInk,
    surface: SkinColors.surface,
    onSurface: SkinColors.ink,
    outline: SkinColors.line,
    error: SkinColors.alert,
  );
  final pill = RoundedRectangleBorder(borderRadius: BorderRadius.circular(SkinRadius.chip));
  return ThemeData(
    useMaterial3: true,
    colorScheme: scheme,
    scaffoldBackgroundColor: SkinColors.bg,
    fontFamily: 'Inter',
    textTheme: const TextTheme(
      headlineMedium: SkinText.titleL,
      titleLarge: SkinText.titleM,
      bodyLarge: SkinText.bodyL,
      bodyMedium: SkinText.body,
      labelLarge: SkinText.label,
      bodySmall: SkinText.caption,
    ),
    filledButtonTheme: FilledButtonThemeData(
      style: FilledButton.styleFrom(
        minimumSize: const Size.fromHeight(52),
        shape: pill,
        textStyle: SkinText.label.copyWith(fontSize: 17),
      ),
    ),
    outlinedButtonTheme: OutlinedButtonThemeData(
      style: OutlinedButton.styleFrom(
        minimumSize: const Size(44, 48),
        shape: pill,
        side: const BorderSide(color: SkinColors.primary),
        foregroundColor: SkinColors.primary,
      ),
    ),
    cardTheme: CardThemeData(
      color: SkinColors.surface,
      elevation: 0,
      margin: EdgeInsets.zero,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(SkinRadius.l),
        side: const BorderSide(color: SkinColors.line),
      ),
    ),
    navigationBarTheme: const NavigationBarThemeData(
      backgroundColor: SkinColors.surface,
      indicatorColor: SkinColors.primarySoft,
      height: 72,
    ),
    inputDecorationTheme: InputDecorationTheme(
      filled: true,
      fillColor: SkinColors.surface,
      border: OutlineInputBorder(
        borderRadius: BorderRadius.circular(SkinRadius.s),
        borderSide: const BorderSide(color: Color(0xFFBFC7C3)),
      ),
    ),
  );
}

/// Band chip used on every result row and card.
class BandChip extends StatelessWidget {
  const BandChip(this.band, {super.key});
  final SkinBand band;
  @override
  Widget build(BuildContext context) => Container(
        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
        decoration: BoxDecoration(color: band.bg, borderRadius: BorderRadius.circular(SkinRadius.chip)),
        child: Text(band.label, style: SkinText.chip.copyWith(color: band.fg)),
      );
}

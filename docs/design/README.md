# Design templates

Website and app designs for Skin Analyser: web landing, scan and results pages, and ten app
screens (welcome, about you, camera guide, analysing, results, concern detail, routine,
progress, ingredient check, home). The screens live on a private design canvas,
"Skin Analyser design templates", owned by the project owner.

| File | What it is |
|---|---|
| `tokens.json` | Colours, result bands, type scale, spacing, radius, sizes. Source of truth. |
| `skin_theme.dart` | The same tokens as a Flutter Material 3 theme (`skinTheme()`), plus `SkinColors`, `SkinText`, `SkinBand` and a `BandChip` widget. Needs Flutter 3.27+ (`CardThemeData`). Not compiled yet. |

## Use in the Flutter app

1. Copy `skin_theme.dart` to `lib/theme/`.
2. Bundle Inter and Space Grotesk (SIL Open Font License) in `assets/fonts/` and declare them in
   `pubspec.yaml` with family names `Inter` and `SpaceGrotesk`.
3. `MaterialApp(theme: skinTheme(), ...)`.

## Rules the designs follow

- Every result shows its band as a word (Fine, Some care, Info, Beta), never colour alone.
- Every value shows its confidence and where its labels came from (`label_provenance` in the v2 schema).
- No composite "skin score". Beta checks sit apart and never feed the routine.
- Photo quality gate before scoring; progress compares changes with the photo-to-photo noise band.
- Touch targets 44 px or more, text contrast 4.5:1 or more. Mint `#7FD8C4` only on dark surfaces.

Competitor apps were studied for layout and flow patterns only; no logos, colours or copy were taken.

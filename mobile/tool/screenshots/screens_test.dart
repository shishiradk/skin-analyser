// ignore_for_file: invalid_use_of_visible_for_testing_member
// Renders every screen at phone size with the real fonts, for review. Not part of the
// normal test run. Run from mobile/:
//   flutter test tool/screenshots/screens_test.dart --update-goldens
// PNGs land in tool/screenshots/out/ (git-ignored).
import 'dart:convert';
import 'dart:io';
import 'dart:ui' show ImageByteFormat, PictureRecorder;

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:material_ui/material_ui.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:skin_analyser/api/client.dart';
import 'package:skin_analyser/api/models.dart';
import 'package:skin_analyser/screens/analysing_screen.dart';
import 'package:skin_analyser/screens/camera_screen.dart';
import 'package:skin_analyser/screens/detail_screen.dart';
import 'package:skin_analyser/screens/home_shell.dart';
import 'package:skin_analyser/screens/ingredients_screen.dart';
import 'package:skin_analyser/screens/photo_progress.dart';
import 'package:skin_analyser/screens/policy_screen.dart';
import 'package:skin_analyser/screens/profile_screen.dart';
import 'package:skin_analyser/screens/settings_screen.dart';
import 'package:skin_analyser/screens/skin_questions_screen.dart';
import 'package:skin_analyser/screens/welcome_screen.dart';
import 'package:skin_analyser/state/app_state.dart';
import 'package:skin_analyser/state/progress_photos.dart';
import 'package:skin_analyser/theme/skin_theme.dart';

Map<String, dynamic> fx(String n) => (jsonDecode(File('test/fixtures/$n.json').readAsStringSync()) as Map).cast();

Future<void> loadFont(String family, List<String> files) async {
  final l = FontLoader(family);
  for (final f in files) {
    l.addFont(Future.value(ByteData.sublistView(File(f).readAsBytesSync())));
  }
  await l.load();
}

void main() {
  late AppState state;

  setUpAll(() async {
    await loadFont('Inter', ['Regular', 'Medium', 'SemiBold', 'Bold'].map((w) => 'assets/fonts/Inter-$w.ttf').toList());
    await loadFont('SpaceGrotesk', ['Medium', 'SemiBold', 'Bold'].map((w) => 'assets/fonts/SpaceGrotesk-$w.ttf').toList());
    final sdk = Platform.environment['FLUTTER_ROOT'] ?? '/home/claude/sdk/flutter';
    await loadFont('MaterialIcons', ['$sdk/bin/cache/artifacts/material_fonts/MaterialIcons-Regular.otf']);
  });

  Future<void> setup(WidgetTester t, {ProgressPhotos? photos}) async {
    t.view.physicalSize = const Size(390 * 2, 844 * 2);
    t.view.devicePixelRatio = 2;
    SharedPreferences.setMockInitialValues({'onboarded': true, 'acceptedPolicy': AppState.policyVersion});
    final p = await SharedPreferences.getInstance();
    state = AppState(p,
        photos: photos,
        clientFactory: (u, k) => SkinApiClient(
            baseUrl: u,
            httpClient: MockClient((req) async => http.Response(
                jsonEncode(switch (req.url.path) {
                  '/v2/skin-questions' => fx('skin_questions'),
                  '/v2/routine' => fx('routine_combination'),
                  '/v2/ingredients/check' => fx('ingredients_check'),
                  _ => {'scan_id': 'abc', 'status': 'pending', 'queue': {'ahead': 0, 'running': true, 'eta_seconds': 5.1}},
                }),
                200))));
    // Nine weekly scans with sample scores, then the fixture result as the latest.
    final base = fx('scan_ready')['result'] as Map<String, dynamic>;
    const acne = [62.0, 60.0, 57.0, 70.0, 50.0, 45.0, 42.0, 40.0, 30.0];
    for (var i = 0; i < acne.length; i++) {
      final j = jsonDecode(jsonEncode(base)) as Map<String, dynamic>;
      ((j['metrics'] as List).first as Map)['score'] = acne[i];
      if (i == 3) ((j['image_quality'] as Map)['usable'] = false);
      state.setPendingTags([if (i > 1 && i < 5) 'poor_sleep', if (i > 4) 'new_product']);
      await state.recordResult(ScanResult.fromJson(j, scanId: 's$i'), at: DateTime(2026, 10, 25).add(Duration(days: 7 * i)));
    }
    await state.recordResult(ScanResult.fromJson(base, scanId: 'latest'), at: DateTime(2026, 12, 20, 8));
    await state.toggleTick(DateTime.now(), 'am', 'gentle_cleanser');
  }

  Future<void> shot(WidgetTester t, String name, Widget home, {Future<void> Function()? act}) async {
    await t.pumpWidget(AppScope(state: state, child: MaterialApp(debugShowCheckedModeBanner: false, theme: skinTheme(), home: home)));
    await t.pump(const Duration(milliseconds: 300));
    if (act != null) await act();
    await expectLater(find.byType(MaterialApp), matchesGoldenFile('out/$name.png'));
  }

  testWidgets('00 policy', (t) async {
    await setup(t);
    await shot(t, '00-policy', PolicyScreen(onAccept: () {}));
  });
  testWidgets('01 welcome', (t) async {
    await setup(t);
    await shot(t, '01-welcome', const WelcomeScreen());
  });
  testWidgets('02 about you', (t) async {
    await setup(t);
    await shot(t, '02-about-you', const ProfileScreen(), act: () async {
      await t.tap(find.text('Acne'));
      await t.tap(find.text('Oily areas'));
      await t.pump();
    });
  });
  testWidgets('03 camera', (t) async {
    await setup(t);
    await shot(t, '03-camera', const CameraScreen());
  });
  testWidgets('04 analysing', (t) async {
    await setup(t);
    final s = state;
    s.saveSettings(baseUrl: 'https://x', apiKey: '');
    await shot(t, '04-analysing', AnalysingScreen(photo: Uint8List(0), pollEvery: const Duration(hours: 1)), act: () async {
      for (var i = 0; i < 8; i++) {
        await t.pump(const Duration(milliseconds: 500));
      }
    });
    await t.pumpWidget(const SizedBox());
    await t.pump(const Duration(hours: 2));
  });
  testWidgets('05 results', (t) async {
    await setup(t);
    await shot(t, '05-results', HomeShell(key: GlobalKey(), initialTab: HomeShell.scan));
  });
  testWidgets('06 detail', (t) async {
    await setup(t);
    final r = state.lastResult!;
    await shot(t, '06-detail-age', DetailScreen(result: r, metric: r.metric('age')!));
  });
  testWidgets('07 routine', (t) async {
    await setup(t);
    await shot(t, '07-routine', HomeShell(key: GlobalKey(), initialTab: HomeShell.routine));
  });
  testWidgets('15 skin questions', (t) async {
    await setup(t);
    await state.loadSkinQuestions();
    await state.saveSkinAnswers(const {'tight_after_washing': 'no', 'forehead_nose_shiny': 'yes', 'cheeks_shiny': 'no'});
    await shot(t, '15-skin-questions', const SkinQuestionsScreen());
    await shot(t, '16-routine-answered', HomeShell(key: GlobalKey(), initialTab: HomeShell.routine));
  });
  testWidgets('08 progress', (t) async {
    await setup(t);
    await shot(t, '08-progress', HomeShell(key: GlobalKey(), initialTab: HomeShell.progress));
  });
  testWidgets('09 ingredients', (t) async {
    await setup(t);
    await shot(t, '09-ingredients', const IngredientsScreen(), act: () async {
      await t.enterText(find.byType(TextField), 'Aqua, Glycerin, Niacinamide, Salicylic Acid, Panthenol, Parfum');
      await t.tap(find.text('Check'));
      for (var i = 0; i < 5; i++) {
        await t.pump(const Duration(milliseconds: 50));
      }
    });
  });
  testWidgets('10 home', (t) async {
    await setup(t);
    await shot(t, '10-home', HomeShell(key: GlobalKey(), initialTab: HomeShell.home));
  });
  testWidgets('11 beta', (t) async {
    await setup(t);
    await shot(t, '11-beta', BetaScreen(result: state.lastResult!));
  });
  testWidgets('17 graded checks', (t) async {
    await setup(t);
    final r = ScanPoll.fromJson(fx('scan_reader')).result!;
    for (var i = 2; i > 0; i--) {
      await state.recordResult(r, at: DateTime(2026, 12, 28).subtract(Duration(days: 7 * i)));
    }
    await shot(t, '17-results-graded', HomeShell(key: GlobalKey(), initialTab: HomeShell.scan));
    await shot(t, '18-dark-circles', DetailScreen(result: r, metric: r.metric('under_eye_darkness')!));
    await shot(t, '19-pores', DetailScreen(result: r, metric: r.metric('pores')!));
    await shot(t, '20-skin-tone', DetailScreen(result: r, metric: r.metric('skin_tone')!));
  });
  testWidgets('12 settings', (t) async {
    await setup(t, photos: ProgressPhotos.inFolder(Directory.systemTemp.createTempSync('shots')));
    await shot(t, '12-settings', const SettingsScreen());
  });
  testWidgets('13 photos', (t) async {
    // plain colours stand in for a face
    final photos = ProgressPhotos.inFolder(Directory.systemTemp.createTempSync('shots'));
    for (final (i, c) in const [Color(0xFFC99A7B), Color(0xFFCFA489), Color(0xFFD6B09A), Color(0xFFDDBBA8)].indexed) {
      final rec = PictureRecorder();
      Canvas(rec)
        ..drawColor(const Color(0xFFE9ECE8), BlendMode.src)
        ..drawOval(const Rect.fromLTWH(60, 60, 180, 260), Paint()..color = c);
      await t.runAsync(() async {
        final im = await rec.endRecording().toImage(300, 400);
        photos.save((await im.toByteData(format: ImageByteFormat.png))!.buffer.asUint8List(), DateTime(2026, 12, 1 + 7 * i, 9));
      });
    }
    await setup(t, photos: photos);
    // files are decoded in real time, which the test clock does not wait for
    Future<void> realShot(String name, Widget home) async {
      await t.runAsync(() async {
        await t.pumpWidget(AppScope(state: state, child: MaterialApp(debugShowCheckedModeBanner: false, theme: skinTheme(), home: home)));
        await Future<void>.delayed(const Duration(milliseconds: 500));
      });
      await t.pump();
      await expectLater(find.byType(MaterialApp), matchesGoldenFile('out/$name.png'));
    }

    await realShot('13-photos', const Scaffold(body: SafeArea(child: Padding(padding: EdgeInsets.all(20), child: PhotoProgressCard()))));
    await realShot('14-compare', PhotoCompareScreen(before: photos.days.first, after: photos.days.last));
  });
}

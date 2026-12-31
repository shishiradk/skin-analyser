import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:image/image.dart' as img;
import 'package:material_ui/material_ui.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:skin_analyser/api/client.dart';
import 'package:skin_analyser/main.dart';
import 'package:skin_analyser/screens/analysing_screen.dart';
import 'package:skin_analyser/screens/detail_screen.dart';
import 'package:skin_analyser/screens/home_screen.dart';
import 'package:skin_analyser/screens/home_shell.dart';
import 'package:skin_analyser/screens/ingredients_screen.dart';
import 'package:skin_analyser/screens/policy_screen.dart';
import 'package:skin_analyser/screens/progress_screen.dart';
import 'package:skin_analyser/screens/results_screen.dart';
import 'package:skin_analyser/screens/routine_screen.dart';
import 'package:skin_analyser/screens/settings_screen.dart';
import 'package:skin_analyser/state/app_state.dart';
import 'package:skin_analyser/state/progress_photos.dart';
import 'package:skin_analyser/theme/skin_theme.dart';
import 'package:skin_analyser/widgets/common.dart';

import 'helpers.dart';

typedef Handler = Future<http.Response> Function(http.Request req);

final requests = <String>[];

http.Response jsonRes(Object body, [int status = 200]) =>
    http.Response(jsonEncode(body), status, headers: {'content-type': 'application/json'});

/// The policy counts as accepted unless a test says otherwise.
Future<AppState> makeState({Map<String, Object> prefs = const {}, Handler? handler, ProgressPhotos? photos}) async {
  SharedPreferences.setMockInitialValues({'acceptedPolicy': AppState.policyVersion, ...prefs});
  final p = await SharedPreferences.getInstance();
  requests.clear();
  return AppState(p,
      photos: photos,
      clientFactory: (u, k) => SkinApiClient(
            baseUrl: u,
            apiKey: k,
            httpClient: MockClient((req) async {
              requests.add('${req.method} ${req.url.path}');
              return (handler ?? (_) async => jsonRes({'detail': 'not stubbed'}, 500))(req);
            }),
          ));
}

Widget wrap(AppState s, Widget child) =>
    AppScope(state: s, child: MaterialApp(theme: skinTheme(), home: Scaffold(body: child)));

Uint8List tinyJpeg() => img.encodeJpg(img.Image(width: 30, height: 40));

void phone(WidgetTester t) {
  t.view.physicalSize = const Size(390 * 3, 844 * 3);
  t.view.devicePixelRatio = 3;
  addTearDown(t.view.reset);
}

Future<void> scrollTo(WidgetTester t, Finder f) async {
  await t.scrollUntilVisible(f, 250, scrollable: find.descendant(of: find.byType(ListView).last, matching: find.byType(Scrollable)).first);
  await t.pump();
}

Future<void> back(WidgetTester t) async {
  t.state<NavigatorState>(find.byType(Navigator).last).pop();
  await t.pumpAndSettle();
}

Future<void> settle(WidgetTester t, [int frames = 20]) async {
  for (var i = 0; i < frames; i++) {
    await t.pump(const Duration(milliseconds: 50));
  }
}

void main() {
  testWidgets('the policy is accepted once, before anything else opens', (t) async {
    phone(t);
    final s = await makeState(prefs: {'acceptedPolicy': 0});
    await t.pumpWidget(SkinAnalyserApp(state: s));
    expect(find.byType(PolicyScreen), findsOneWidget);
    expect(find.text('Get started'), findsNothing);
    await scrollTo(t, find.textContaining('See a dermatologist'));
    expect(find.text('Accept and continue'), findsOneWidget, reason: 'the button stays in view while reading');
    await t.tap(find.text('Accept and continue'));
    await t.pumpAndSettle();
    expect(find.byType(PolicyScreen), findsNothing);
    expect(find.text('Get started'), findsOneWidget);

    // a restart reads the saved answer and does not ask again
    expect(AppState(await SharedPreferences.getInstance()).policyAccepted, isTrue);
  });

  testWidgets('someone who already uses the app is asked once too, and again only for a newer policy', (t) async {
    phone(t);
    final s = await makeState(prefs: {'onboarded': true, 'acceptedPolicy': AppState.policyVersion - 1});
    await t.pumpWidget(SkinAnalyserApp(state: s));
    expect(find.byType(PolicyScreen), findsOneWidget);
    expect(find.byType(HomeShell), findsNothing);
    await t.tap(find.text('Accept and continue'));
    await t.pumpAndSettle();
    expect(find.byType(HomeShell), findsOneWidget);
  });

  testWidgets('settings opens the policy to read, with a way back and nothing to accept', (t) async {
    phone(t);
    final s = await makeState(prefs: {'onboarded': true});
    await t.pumpWidget(wrap(s, const SettingsScreen()));
    await scrollTo(t, find.text('Policy'));
    await t.tap(find.text('Policy'));
    await t.pumpAndSettle();
    expect(find.byType(PolicyScreen), findsOneWidget);
    expect(find.text('Accept and continue'), findsNothing);
    await t.tap(find.byIcon(Icons.arrow_back_ios_new).last);
    await t.pumpAndSettle();
    expect(find.byType(PolicyScreen), findsNothing);
  });

  testWidgets('first run: welcome, three questions, then the app', (t) async {
    phone(t);
    final s = await makeState();
    await t.pumpWidget(SkinAnalyserApp(state: s));
    expect(find.text('Get started'), findsOneWidget);
    expect(find.textContaining('Know your skin'), findsOneWidget);

    await t.tap(find.text('Get started'));
    await t.pumpAndSettle();
    expect(find.text('What would you like help with?'), findsOneWidget);
    await t.tap(find.text('Acne'));
    await t.tap(find.text('Continue'));
    await t.pumpAndSettle();
    expect(find.text('How does sun affect your skin?'), findsOneWidget);
    await t.tap(find.text('Burns a little, then tans'));
    await t.tap(find.text('Continue'));
    await t.pumpAndSettle();
    expect(find.text('Keep track of changes?'), findsOneWidget);
    expect(s.backupOnServer, isTrue, reason: 'scores also go to the server unless the person says no');
    expect(s.subjectId, isNull, reason: 'no id before the first scan is sent');
    await t.tap(find.text('Start my first scan'));
    await settle(t);

    expect(s.onboarded, isTrue);
    expect(s.focus, ['acne']);
    expect(s.sunReaction, 'Burns a little, then tans');
    // The camera opens next (no real camera in a test run, so only its frame shows).
    expect(find.text('Fit your face in the oval'), findsOneWidget);
    expect(find.text('Upload'), findsOneWidget);
  });

  testWidgets('a scan uploads once, polls the same id and lands on results', (t) async {
    phone(t);
    var polls = 0;
    final s = await makeState(
      prefs: {'onboarded': true},
      handler: (req) async {
        if (req.method == 'POST') return jsonRes({'scan_id': 'abc', 'status': 'pending', 'queue': {'ahead': 2, 'eta_seconds': 15.3}}, 202);
        polls++;
        if (polls == 1) return jsonRes({'scan_id': 'abc', 'status': 'pending', 'queue': {'ahead': 2, 'running': false, 'eta_seconds': 15.3}});
        return jsonRes(fixture('scan_ready')..['scan_id'] = 'abc');
      },
    );
    await t.pumpWidget(SkinAnalyserApp(state: s));
    final nav = t.state<NavigatorState>(find.byType(Navigator).first);
    nav.push(MaterialPageRoute<void>(builder: (_) => AnalysingScreen(photo: tinyJpeg(), pollEvery: const Duration(seconds: 1))));
    await t.pump();
    await t.pump();
    expect(find.text('Reading your skin'), findsOneWidget);
    await t.pump(const Duration(milliseconds: 100));
    expect(find.textContaining('2 ahead of you, about 15 s'), findsOneWidget);
    for (var i = 0; i < 6; i++) {
      await t.pump(const Duration(milliseconds: 500));
    }
    await settle(t, 20);

    expect(requests.where((r) => r == 'POST /v2/scans').length, 1);
    expect(requests.every((r) => r == 'POST /v2/scans' || r == 'GET /v2/scans/abc'), isTrue);
    expect(find.text('Nothing needs extra care right now.'), findsOneWidget);
    await scrollTo(t, find.text('See my routine'));
    expect(find.text('See my routine'), findsOneWidget);
    await scrollTo(t, find.textContaining('not medical advice'));
    expect(find.textContaining('not medical advice'), findsOneWidget);
    expect(s.history.length, 1);
  });

  testWidgets('the photo just taken shows while it is read and next to the result', (t) async {
    phone(t);
    final photo = tinyJpeg();
    final shown = find.byWidgetPredicate((w) => w is Image && w.image is MemoryImage && (w.image as MemoryImage).bytes == photo);
    final s = await makeState(prefs: {'onboarded': true}, handler: (req) async => jsonRes({'detail': 'bad key'}, 401));
    await t.pumpWidget(wrap(s, AnalysingScreen(photo: photo)));
    expect(shown, findsOneWidget);
    await settle(t, 5);

    // an older server sends no face-map layers; the photo must still show
    final r = readyResultFrom((fixture('scan_ready')['result'] as Map<String, dynamic>)..remove('overlays'));
    expect(r.overlays, isNull);
    await s.recordResult(r, photo: photo);
    await t.pumpWidget(wrap(s, ResultsScreen(result: r, onOpenTab: (_) {})));
    expect(shown, findsOneWidget);
    expect(find.byType(FaceIllustration), findsNothing);
  });

  testWidgets('a 401 on submit explains the key and offers no retry', (t) async {
    phone(t);
    final s = await makeState(prefs: {'onboarded': true}, handler: (req) async => jsonRes({'detail': 'bad key'}, 401));
    await t.pumpWidget(wrap(s, AnalysingScreen(photo: Uint8List(4), pollEvery: Duration.zero)));
    await settle(t, 5);
    expect(find.text('Scan stopped'), findsOneWidget);
    expect(find.textContaining('API key'), findsOneWidget);
    expect(find.text('Try again'), findsNothing);
    expect(find.text('Take a new photo'), findsOneWidget);
  });

  testWidgets('results rows open the detail, beta and face map screens', (t) async {
    phone(t);
    final s = await makeState(prefs: {'onboarded': true});
    final r = readyResult();
    await s.recordResult(r, at: DateTime(2026, 12, 20));
    await t.pumpWidget(wrap(s, ResultsScreen(result: r, at: DateTime(2026, 12, 20), onOpenTab: (_) {})));
    expect(find.text('Scan · 20 Dec · photo quality good'), findsOneWidget);
    expect(find.text('Breakouts · 82% sure'), findsOneWidget);
    expect(find.text('Clear to mild'), findsOneWidget);
    expect(find.text('Fine'), findsWidgets);
    expect(find.textContaining('Beta checks:'), findsOneWidget);

    await t.tap(find.text('Clear to mild'));
    await t.pumpAndSettle();
    expect(find.byType(DetailScreen), findsOneWidget);
    expect(find.text('Clear'), findsNothing);
    expect(find.text('What helps'), findsNothing, reason: 'a clear score gets no acne actives');
    for (final moved in ['About this result', 'ACNE04', 'dermatologist', 'Research demo']) {
      expect(find.textContaining(moved), findsNothing, reason: 'explained once, in the policy');
    }
    await back(t);
    await t.pumpAndSettle();

    await t.tap(find.textContaining('Beta checks:'));
    await t.pumpAndSettle();
    expect(find.byType(BetaScreen), findsOneWidget);
    expect(find.text('A little darker than your cheeks'), findsOneWidget);
    expect(find.textContaining('Not measured on this photo: face too small'), findsOneWidget);
    await back(t);
    await t.pumpAndSettle();

    await t.tap(find.byType(FaceMapView).first);
    await t.pumpAndSettle();
    expect(find.byType(FaceMapScreen), findsOneWidget);
    expect(find.text('Lines'), findsOneWidget);
  });

  testWidgets('graded dark circles have a row, a page and a trend of their own', (t) async {
    phone(t);
    final s = await makeState(prefs: {'onboarded': true});
    await s.recordResult(readyResult(), at: DateTime(2026, 12, 6));
    await t.pumpWidget(wrap(s, const ProgressScreen()));
    expect(find.text('Dark circles'), findsNothing, reason: 'no scan has a score for them yet');

    final r = gradedResult();
    await s.recordResult(r, at: DateTime(2026, 12, 13));
    await s.recordResult(r, at: DateTime(2026, 12, 20));
    await t.pumpWidget(wrap(s, ResultsScreen(result: r, onOpenTab: (_) {})));
    expect(find.text('Beta checks: dark spots'), findsOneWidget);
    await scrollTo(t, find.text('Dark circles'));
    await t.tap(find.text('Dark circles'));
    await t.pumpAndSettle();
    expect(find.byType(DetailScreen), findsOneWidget);
    expect(find.text('Clearly darker than your cheeks'), findsOneWidget);
    expect(find.text('Beta'), findsOneWidget);
    expect(find.text('Much darker'), findsOneWidget);
    expect(t.widget<LinearProgressIndicator>(find.byType(LinearProgressIndicator)).value, closeTo(.588, .001));
    expect(find.text('About the same as before.'), findsOneWidget);
    expect(find.text('What helps'), findsNothing, reason: 'an early check never changes the routine');
    await back(t);

    await t.pumpWidget(wrap(s, const ProgressScreen()));
    await t.ensureVisible(find.text('Dark circles'));
    await t.pump();
    await t.tap(find.text('Dark circles'));
    await t.pump();
    expect(find.text('About the same since 13 Dec'), findsOneWidget);
    expect(find.textContaining('(±10)'), findsOneWidget);

    // everything deleted, then a scan on a server that does not grade dark circles
    await s.setHistoryChoice(keepHistory: false, backupOnServer: false);
    await s.setHistoryChoice(keepHistory: true, backupOnServer: false);
    await s.recordResult(readyResult(), at: DateTime(2026, 12, 27));
    await t.pump();
    expect(find.text('Dark circles'), findsNothing);
    expect(find.text('One scan so far. Scan again next week to see a change.'), findsOneWidget);
  });

  testWidgets('an unclear photo is not compared with earlier scans', (t) async {
    phone(t);
    final s = await makeState(prefs: {'onboarded': true});
    Future<void> scan(int day, double acne, {bool usable = true}) {
      final j = fixture('scan_ready')['result'] as Map<String, dynamic>;
      ((j['metrics'] as List).first as Map)['score'] = acne;
      (j['image_quality'] as Map)['usable'] = usable;
      return s.recordResult(readyResultFrom(j), at: DateTime(2026, 12, day));
    }

    Widget page() => wrap(s, DetailScreen(result: s.lastResult!, metric: s.lastResult!.metric('acne')!));
    await scan(6, 60);
    await scan(13, 45);
    await t.pumpWidget(page());
    expect(find.textContaining('Better than before.'), findsOneWidget);
    await scan(20, 80, usable: false);
    await t.pumpWidget(page());
    expect(find.textContaining('than before'), findsNothing);
    await t.pumpWidget(wrap(s, HomeScreen(onOpenTab: (_) {}, now: () => DateTime(2026, 12, 20, 8))));
    expect(find.text('Unclear photo'), findsWidgets);
  });

  testWidgets('a low-quality photo shows retake hints and no routine', (t) async {
    phone(t);
    final s = await makeState(prefs: {'onboarded': true});
    final j = fixture('scan_ready')['result'] as Map<String, dynamic>;
    final q = (j['image_quality'] as Map).cast<String, dynamic>();
    q['usable'] = false;
    ((q['checks'] as List)[2] as Map)['pass'] = false;
    j['recommendations'] = {'status': 'retake', 'routine': {'am': [], 'pm': []}};
    final low = readyResultFrom(j);
    await t.pumpWidget(wrap(s, ResultsScreen(result: low, onOpenTab: (_) {})));
    expect(find.text('This photo is not reliable enough'), findsOneWidget);
    expect(find.text('• Hold still'), findsOneWidget);
    await scrollTo(t, find.text('Retake photo'));
    expect(find.text('Retake photo'), findsOneWidget);
  });

  testWidgets('routine ticks are saved per step and counted', (t) async {
    phone(t);
    final s = await makeState(prefs: {'onboarded': true});
    await s.recordResult(readyResult(), at: DateTime(2026, 12, 20, 8));
    final morning = DateTime(2026, 12, 20, 8);
    await t.pumpWidget(wrap(s, RoutineScreen(now: () => morning)));
    expect(find.text("Today's routine"), findsOneWidget);
    expect(find.text('0 of 4 done'), findsOneWidget);
    expect(find.text('Broad-spectrum sunscreen SPF 30+'), findsOneWidget);
    await t.tap(find.text('Broad-spectrum sunscreen SPF 30+'));
    await t.pump();
    expect(find.text('1 of 4 done'), findsOneWidget);
    expect(s.isTicked(morning, 'am', 'spf'), isTrue);
    await t.tap(find.text('Night'));
    await t.pump();
    expect(find.text('0 of 2 done'), findsOneWidget);
    expect(find.text('1'), findsOneWidget, reason: 'one-week streak');
  });

  testWidgets('progress shows the verdict, noise band and diary counts', (t) async {
    phone(t);
    final s = await makeState(prefs: {'onboarded': true});
    final base = fixture('scan_ready')['result'] as Map<String, dynamic>;
    final scores = [62.0, 50.0, 40.0];
    for (var i = 0; i < scores.length; i++) {
      final j = jsonDecode(jsonEncode(base)) as Map<String, dynamic>;
      ((j['metrics'] as List).first as Map)['score'] = scores[i];
      s.setPendingTags(i == 1 ? ['poor_sleep'] : []);
      await s.recordResult(readyResultFrom(j), at: DateTime(2026, 12, 6).add(Duration(days: 7 * i)));
    }
    await t.pumpWidget(wrap(s, const ProgressScreen()));
    expect(find.text('Better since 6 Dec'), findsOneWidget);
    expect(find.text('Scan again next week to be sure.'), findsOneWidget);
    expect(find.textContaining('Too small to count (±8)'), findsOneWidget);
    expect(find.text('Poor sleep · 1 week'), findsOneWidget);
    await t.ensureVisible(find.text('Age'));
    await t.pump();
    await t.tap(find.text('Age'));
    await t.pump();
    expect(find.text('About the same since 6 Dec'), findsOneWidget);
  });

  testWidgets('ingredient check sends the routine and shows clash and suits', (t) async {
    phone(t);
    String? body;
    final s = await makeState(
      prefs: {'onboarded': true},
      handler: (req) async {
        body = req.body;
        return jsonRes(fixture('ingredients_check'));
      },
    );
    await s.recordResult(readyResult());
    await t.pumpWidget(wrap(s, const IngredientsScreen()));
    await t.enterText(find.byType(TextField), 'Aqua, Niacinamide, Salicylic Acid');
    await t.tap(find.text('Check'));
    await settle(t, 5);
    expect(find.text('Fits your skin, with one clash'), findsOneWidget);
    expect(find.text('Clash'), findsOneWidget);
    expect(find.text('Suits'), findsOneWidget);
    expect(jsonDecode(body!)['scan_id'], '7b57dd6efe014484a1831faceac2e942');
    expect(jsonDecode(body!)['routine'], contains('sunscreen'));
  });

  testWidgets('home shows the weekly scan card, routine and latest metrics', (t) async {
    phone(t);
    final s = await makeState(prefs: {'onboarded': true});
    await s.recordResult(readyResult(), at: DateTime(2026, 12, 13, 9));
    await t.pumpWidget(wrap(s, HomeScreen(onOpenTab: (_) {}, now: () => DateTime(2026, 12, 20, 8))));
    expect(find.text('Sunday, 20 December'), findsOneWidget);
    expect(find.text('Good morning'), findsOneWidget);
    expect(find.text('Weekly scan due today'), findsOneWidget);
    expect(find.text('Morning routine'), findsOneWidget);
    expect(find.text('0 of 4'), findsOneWidget);
    expect(find.text('Oily areas'), findsOneWidget);
    expect(find.text('18%'), findsOneWidget);
    expect(find.text('Tip for this week'), findsOneWidget);
  });

  testWidgets('delete my data erases the server copy, then the phone copy', (t) async {
    phone(t);
    final s = await makeState(
      prefs: {'onboarded': true},
      handler: (req) async => jsonRes({'subject_id': 'x', 'deleted': 1, 'status': 'erased'}),
    );
    final sid = (await s.subjectIdForScan())!;
    await s.recordResult(readyResult());
    await t.pumpWidget(wrap(s, const SettingsScreen()));
    await scrollTo(t, find.text('Delete my data'));
    await t.tap(find.text('Delete my data'));
    await t.pumpAndSettle();
    await t.tap(find.text('Delete'));
    await settle(t, 5);
    expect(requests, contains('DELETE /v2/subjects/$sid'));
    expect(s.history, isEmpty);
    expect(s.lastResult, isNull);
    expect(s.subjectId, isNull);
  });

  testWidgets('delete my data clears the phone when the server keeps no history', (t) async {
    phone(t);
    final s = await makeState(
      prefs: {'onboarded': true},
      handler: (req) async => jsonRes({'detail': 'Subject history is disabled. Use anonymous scans.'}, 403),
    );
    final sid = (await s.subjectIdForScan())!;
    await s.recordResult(readyResult());
    await t.pumpWidget(wrap(s, const SettingsScreen()));
    await scrollTo(t, find.text('Delete my data'));
    await t.tap(find.text('Delete my data'));
    await t.pumpAndSettle();
    await t.tap(find.text('Delete'));
    await settle(t, 5);
    expect(s.history, isEmpty);
    expect(s.lastResult, isNull);
    expect(s.subjectId, isNull);
    expect(s.backupOnServer, isFalse);
    expect(find.text('Deleted from this phone'), findsOneWidget);
    expect(find.textContaining(sid), findsOneWidget);
    expect(find.text('All your data was deleted.'), findsNothing);
  });

  testWidgets('delete my data keeps the phone copy when the server fails', (t) async {
    phone(t);
    final s = await makeState(
      prefs: {'onboarded': true},
      handler: (req) async => jsonRes({'detail': 'down'}, 503),
    );
    await s.subjectIdForScan();
    await s.recordResult(readyResult());
    await expectLater(s.deleteAllData(), throwsA(isA<ApiException>()));
    expect(s.history, isNotEmpty);
    expect(s.subjectId, isNotNull);
  });

  testWidgets('the scan tab invites a first scan when there is no result', (t) async {
    phone(t);
    final s = await makeState(prefs: {'onboarded': true});
    await t.pumpWidget(wrap(s, ResultsTab(onOpenTab: (_) {})));
    expect(find.text('No scan yet'), findsOneWidget);
    expect(find.text('Start scan'), findsOneWidget);
  });

  testWidgets('scores go to the server by default; phone only stops that and erases the copy there', (t) async {
    phone(t);
    final s = await makeState(
      prefs: {'onboarded': true},
      handler: (req) async => jsonRes({'subject_id': 'x', 'deleted': 1, 'status': 'erased'}),
    );
    expect(s.backupOnServer, isTrue);
    final sid = (await s.subjectIdForScan())!;
    await s.scanAccepted(savedOnServer: true);
    await s.recordResult(readyResult());
    await t.pumpWidget(wrap(s, const SettingsScreen()));
    await scrollTo(t, find.text('Also save my scores on the server'));
    await t.tap(find.text('Also save my scores on the server'));
    await t.pumpAndSettle();
    expect(requests, isEmpty, reason: 'nothing is erased before the person confirms');
    await t.tap(find.text('Delete from server'));
    await settle(t, 5);
    expect(requests, ['DELETE /v2/subjects/$sid']);
    expect(s.backupOnServer, isFalse);
    expect(await s.subjectIdForScan(), isNull, reason: 'the next scan is anonymous');
    expect(s.history, isNotEmpty, reason: 'the scores on the phone stay');
    expect(find.text('Your scores are now only on this phone.'), findsOneWidget);
  });

  testWidgets('phone only holds even when the server cannot be reached, and the erase can be tried again', (t) async {
    phone(t);
    var up = false;
    final s = await makeState(
      prefs: {'onboarded': true},
      handler: (req) async => up ? jsonRes({'deleted': 1}) : jsonRes({'detail': 'down'}, 503),
    );
    await s.subjectIdForScan();
    await s.scanAccepted(savedOnServer: true);
    await expectLater(s.keepScoresOnlyOnPhone(), throwsA(isA<ApiException>()));
    expect(await s.subjectIdForScan(), isNull);
    await t.pumpWidget(wrap(s, const SettingsScreen()));
    final again = find.text('Old scores are still on the server. Delete them');
    await scrollTo(t, again);
    up = true;
    await t.tap(again);
    await t.pumpAndSettle();
    await t.tap(find.text('Delete from server'));
    await settle(t, 5);
    expect(s.subjectId, isNull);
    expect(again, findsNothing);
  });

  testWidgets('a server that keeps no scores leaves no id behind and Settings says so', (t) async {
    phone(t);
    final s = await makeState(prefs: {'onboarded': true});
    await s.subjectIdForScan();
    await s.scanAccepted(savedOnServer: false);
    expect(s.subjectId, isNull);
    expect(s.backupOnServer, isTrue, reason: 'the choice stays for a server that does keep them');
    await t.pumpWidget(wrap(s, const SettingsScreen()));
    await scrollTo(t, find.textContaining('This server is not saving scores right now'));
    expect(await s.deleteAllData(), isNull);
    expect(requests, isEmpty, reason: 'there is nothing on the server to erase');
  });

  testWidgets('someone who had the server copy off keeps it off', (t) async {
    final s = await makeState(prefs: {'onboarded': true, 'backupOnServer': false});
    expect(await s.subjectIdForScan(), isNull);
  });

  testWidgets('after a restart the result has its own photo again, and no drawn face without one', (t) async {
    phone(t);
    final dir = Directory.systemTemp.createTempSync('progress_photos');
    addTearDown(() => dir.deleteSync(recursive: true));
    final at = DateTime(2026, 12, 20, 9, 30, 1, 5, 250);
    final photos = ProgressPhotos.inFolder(dir)..save(tinyJpeg(), at);
    final raw = (jsonDecode(File('test/fixtures/scan_ready.json').readAsStringSync()) as Map)['result'] as Map;
    final saved = {'lastResult': jsonEncode({'scan_id': 'a', 'at': at.toIso8601String(), 'result': {...raw}..remove('overlays')})};
    Widget page(AppState s) => wrap(s, DetailScreen(result: s.lastResult!, metric: s.lastResult!.metric('skin_tone')!));

    final s = await makeState(prefs: {'onboarded': true, ...saved}, photos: photos);
    expect(s.lastPhoto, isNotNull);
    await t.pumpWidget(page(s));
    expect(find.byType(FaceMapView), findsOneWidget);
    s.deletePhoto(photos.days.single);
    await t.pump();
    expect(s.lastPhoto, isNull);
    expect(find.byType(FaceMapView), findsNothing, reason: 'no empty picture box');

    photos.save(tinyJpeg(), DateTime(2026, 12, 20, 11));
    final other = await makeState(prefs: {'onboarded': true, ...saved}, photos: photos);
    expect(other.lastPhoto, isNull, reason: 'a photo of another scan is not shown with this result');
  });

  testWidgets('progress shows the first and the latest photo, and one can be deleted', (t) async {
    phone(t);
    final dir = Directory.systemTemp.createTempSync('progress_photos');
    addTearDown(() => dir.deleteSync(recursive: true));
    final photos = ProgressPhotos.inFolder(dir);
    for (final d in [1, 8, 15]) {
      photos.save(tinyJpeg(), DateTime(DateTime.now().year, 12, d, 9));
    }
    final s = await makeState(prefs: {'onboarded': true}, photos: photos);
    await t.pumpWidget(wrap(s, const ProgressScreen()));
    await scrollTo(t, find.text('Your photos'));
    await t.drag(find.byType(ListView).first, const Offset(0, -200));
    await t.pump();
    expect(find.text('15 Dec'), findsOneWidget);
    expect(find.text('1 Dec'), findsNWidgets(2), reason: 'the chosen day and its place in the strip');
    await t.tap(find.text('8 Dec'));
    await t.pump();
    expect(find.text('8 Dec'), findsNWidgets(2));
    await t.tap(find.bySemanticsLabel('Your photo from 15 Dec').first, warnIfMissed: false);
    await t.pumpAndSettle();
    expect(find.text('Before and after'), findsOneWidget);
    await scrollTo(t, find.text('Delete the photo from 8 Dec'));
    await t.tap(find.text('Delete the photo from 8 Dec'));
    await t.pumpAndSettle();
    await t.tap(find.text('Delete'));
    await t.pumpAndSettle();
    expect([for (final d in photos.days) d.at.day], [1, 15]);
  });

  testWidgets('turning photos off deletes them, and so does delete my data', (t) async {
    final dir = Directory.systemTemp.createTempSync('progress_photos');
    addTearDown(() => dir.deleteSync(recursive: true));
    final photos = ProgressPhotos.inFolder(dir)..save(tinyJpeg(), DateTime(2026, 12, 1));
    final s = await makeState(prefs: {'onboarded': true}, photos: photos);
    await s.setKeepPhotos(false);
    expect(dir.listSync(), isEmpty);
    await s.setKeepPhotos(true);
    photos.save(tinyJpeg(), DateTime(2026, 12, 2));
    await s.deleteAllData();
    expect(dir.listSync(), isEmpty);
  });
}

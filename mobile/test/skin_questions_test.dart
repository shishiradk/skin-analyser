import 'dart:async';
import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:material_ui/material_ui.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:skin_analyser/api/client.dart';
import 'package:skin_analyser/screens/home_screen.dart';
import 'package:skin_analyser/screens/home_shell.dart';
import 'package:skin_analyser/screens/skin_questions_screen.dart';
import 'package:skin_analyser/state/app_state.dart';
import 'package:skin_analyser/theme/skin_theme.dart';

import 'helpers.dart';

const combination = {'tight_after_washing': 'no', 'forehead_nose_shiny': 'yes', 'cheeks_shiny': 'no'};
const where = 'On your cheeks and any dry spots; skip the forehead and nose';

http.Response jsonRes(Object body, [int status = 200]) =>
    http.Response.bytes(utf8.encode(jsonEncode(body)), status, headers: {'content-type': 'application/json'});

/// A server that has the questions; [routine] answers POST /v2/routine.
class Server {
  Server({this.hasQuestions = true, this.routine});
  bool hasQuestions;
  Future<http.Response> Function(Map body)? routine;
  final seen = <String>[];
  final bodies = <Map>[];

  Future<http.Response> call(http.Request req) async {
    seen.add('${req.method} ${req.url.path}');
    if (req.url.path == '/v2/skin-questions') {
      return hasQuestions ? jsonRes(fixture('skin_questions')) : jsonRes({'detail': 'Not Found'}, 404);
    }
    if (req.url.path == '/v2/routine') {
      final body = jsonDecode(req.body) as Map;
      bodies.add(body);
      return await routine?.call(body) ?? jsonRes(fixture('routine_combination'));
    }
    return jsonRes({'deleted': 0});
  }
}

Future<AppState> stateWith(Server server, {Map<String, Object> prefs = const {}}) async {
  SharedPreferences.setMockInitialValues({'acceptedPolicy': AppState.policyVersion, 'onboarded': true, ...prefs});
  return AppState(await SharedPreferences.getInstance(),
      clientFactory: (u, k) => SkinApiClient(baseUrl: u, apiKey: k, httpClient: MockClient(server.call)));
}

Future<void> openRoutine(WidgetTester t, AppState s) async {
  t.view.physicalSize = const Size(390 * 3, 1200 * 3);
  t.view.devicePixelRatio = 3;
  addTearDown(t.view.reset);
  await t.pumpWidget(AppScope(state: s, child: MaterialApp(theme: skinTheme(), home: const HomeShell())));
  await t.tap(find.text('Routine'));
  await t.pumpAndSettle();
}

Future<void> openQuestions(WidgetTester t, String card) async {
  await t.tap(find.text(card));
  await t.pumpAndSettle();
}

Future<void> answerCombination(WidgetTester t) async {
  await t.tap(find.text('No').at(0));
  await t.tap(find.text('Yes').at(1));
  await t.tap(find.text('No').at(2));
  await t.tap(find.text('Save'));
  await t.pumpAndSettle();
}

void main() {
  testWidgets('answers after a scan rebuild the routine, and say where a step goes', (t) async {
    final server = Server();
    final s = await stateWith(server);
    await s.recordResult(readyResult());
    await t.pumpWidget(AppScope(state: s, child: MaterialApp(theme: skinTheme(), home: const HomeShell())));
    expect(server.seen, isEmpty, reason: 'nothing is asked until the routine is opened');
    await openRoutine(t, s);
    await openQuestions(t, 'What is your skin type?');
    for (final q in fixture('skin_questions')['questions'] as List) {
      expect(find.text((q as Map)['text'] as String), findsOneWidget, reason: 'the wording is the server\'s own');
    }
    await answerCombination(t);

    final sent = server.bodies.single;
    expect(sent['skin_answers'], combination);
    expect(sent['scan_id'], '7b57dd6efe014484a1831faceac2e942');
    expect((sent['result'] as Map)['metrics'], isNotEmpty, reason: 'used once the scan has expired on the server');
    expect((sent['result'] as Map).containsKey('overlays'), isFalse);
    expect(utf8.encode(jsonEncode(sent)).length, lessThan(64 * 1024));

    expect(find.byType(SkinQuestionsScreen), findsNothing);
    expect(find.text('Combination skin'), findsOneWidget);
    expect(find.text('You said your forehead and nose get shiny but your cheeks do not'), findsOneWidget);
    expect(find.textContaining(where), findsOneWidget);
    expect(s.lastResult!.overlays, isNotNull, reason: 'the face map stays');

    // both survive a restart
    final again = AppState(await SharedPreferences.getInstance());
    expect(again.skinAnswers, combination);
    expect(again.lastResult!.recommendations.skinType!.label, 'combination');
    expect(again.routineUsesAnswers, isTrue);
  });

  testWidgets('any question can be left out, and an answer can be taken back', (t) async {
    final server = Server(
        routine: (body) async => jsonRes({
              'recommendations': {
                ...(fixture('routine_combination')['recommendations'] as Map),
                'skin_type': {
                  'label': null,
                  'because': 'your answers do not point to one skin type',
                  'answers': body['skin_answers'],
                },
              }
            }));
    final s = await stateWith(server);
    await s.recordResult(readyResult());
    await openRoutine(t, s);
    await openQuestions(t, 'What is your skin type?');
    await t.tap(find.text('Yes').at(0));
    await t.tap(find.text('Not sure').at(1));
    await t.pump();
    await t.tap(find.text('Yes').at(0));
    await t.tap(find.text('Save'));
    await t.pumpAndSettle();
    expect(server.bodies.single['skin_answers'], {'forehead_nose_shiny': 'not_sure'});
    expect(find.text('Skin type not clear'), findsOneWidget, reason: 'no type is guessed');
    expect(find.text('Your answers do not point to one skin type'), findsOneWidget);
  });

  testWidgets('a server without the questions shows none, and is not asked again', (t) async {
    final server = Server(hasQuestions: false);
    final s = await stateWith(server);
    await s.recordResult(readyResult());
    await openRoutine(t, s);
    expect(find.text('What is your skin type?'), findsNothing);
    await t.tap(find.text('Home'));
    await t.tap(find.text('Routine'));
    await t.pumpAndSettle();
    expect(server.seen, ['GET /v2/skin-questions']);

    server.hasQuestions = true;
    await s.saveSettings(baseUrl: 'https://other.example', apiKey: '');
    await s.loadSkinQuestions();
    expect(s.skinQuestions, isNotNull, reason: 'another server is asked for itself');
  });

  testWidgets('answers stay saved when the routine cannot be updated, and can be tried again', (t) async {
    var up = false;
    final server = Server(routine: (_) async => up ? jsonRes(fixture('routine_combination')) : jsonRes({'detail': 'down'}, 503));
    final s = await stateWith(server);
    await s.recordResult(readyResult());
    await openRoutine(t, s);
    await openQuestions(t, 'What is your skin type?');
    await answerCombination(t);
    expect(find.textContaining('Your answers are saved, but your routine could not be updated.'), findsOneWidget);
    expect(s.skinAnswers, combination);
    t.state<NavigatorState>(find.byType(Navigator).last).pop();
    await t.pumpAndSettle();
    expect(find.text('Your answers are saved'), findsOneWidget, reason: 'the old routine is not passed off as fitted');
    up = true;
    await openQuestions(t, 'Your answers are saved');
    await t.tap(find.text('Save'));
    await t.pumpAndSettle();
    expect(find.text('Combination skin'), findsOneWidget);
  });

  test('answers given before the first scan wait for it, without a request', () async {
    final server = Server();
    final s = await stateWith(server);
    await s.saveSkinAnswers(combination);
    expect(server.seen, isEmpty);
    expect(s.routineUsesAnswers, isFalse);
  });

  test('a routine for an older scan does not replace a newer one', () async {
    final gate = Completer<void>();
    final server = Server(routine: (_) async {
      await gate.future;
      return jsonRes(fixture('routine_combination'));
    });
    final s = await stateWith(server);
    await s.recordResult(readyResult());
    final saving = s.saveSkinAnswers(combination);
    await Future<void>.delayed(Duration.zero);
    final newer = readyResult();
    await s.recordResult(newer);
    gate.complete();
    await saving;
    expect(identical(s.lastResult, newer), isTrue);
  });

  test('delete my data removes every answer, also when it lands during an update', () async {
    final gate = Completer<void>();
    final server = Server(routine: (_) async {
      await gate.future;
      return jsonRes(fixture('routine_combination'));
    });
    final s = await stateWith(server, prefs: {'focus': ['acne'], 'sunReaction': 'Not sure'});
    await s.recordResult(readyResult());
    final saving = s.saveSkinAnswers(combination);
    await Future<void>.delayed(Duration.zero);
    await s.deleteAllData();
    gate.complete();
    await saving;
    expect(s.lastResult, isNull);
    expect(s.skinAnswers, isEmpty);
    final p = await SharedPreferences.getInstance();
    for (final k in ['skinAnswers', 'lastResult', 'focus', 'sunReaction']) {
      expect(p.containsKey(k), isFalse, reason: k);
    }
  });

  test('the home tip does not mistake where a moisturiser goes for a drying step', () async {
    final s = await stateWith(Server());
    await s.recordResult(readyResult());
    await s.saveSkinAnswers(combination);
    expect(weeklyTip(s), 'Put sunscreen on last, every morning.');
  });

  test('answers go with a scan, also when it is sent again without the subject id', () async {
    final bodies = <String>[];
    final client = SkinApiClient(
      baseUrl: 'https://api.example',
      httpClient: MockClient((req) async {
        bodies.add(req.body);
        if (bodies.length == 1) return jsonRes({'detail': 'Subject history is disabled. Use anonymous scans.'}, 403);
        return jsonRes({'scan_id': 'abc', 'status': 'pending'}, 202);
      }),
    );
    await client.submitScan(utf8.encode('jpeg'), subjectId: 'sub1', skinAnswers: combination);
    await client.submitScan(utf8.encode('jpeg'));
    expect(bodies[1], contains(jsonEncode(combination)));
    expect(bodies[1], isNot(contains('subject_id')));
    expect(bodies[2], isNot(contains('skin_answers')), reason: 'nothing answered, nothing sent');
  });

  test('a product check sends the answers', () async {
    late Map body;
    final client = SkinApiClient(
      baseUrl: 'https://api.example',
      httpClient: MockClient((req) async {
        body = jsonDecode(req.body) as Map;
        return jsonRes({...fixture('ingredients_check'), 'scan_used': false, 'answers_used': true});
      }),
    );
    final r = await client.checkIngredients('Aqua', skinAnswers: combination);
    expect(body['skin_answers'], combination);
    expect(r.answersUsed, isTrue);
  });
}

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:skin_analyser/screens/settings_screen.dart';
import 'package:skin_analyser/state/app_state.dart';
import 'package:skin_analyser/state/reminders.dart';

import 'screens_test.dart' show makeState, phone, scrollTo, settle, wrap;

const channel = MethodChannel('skin_analyser/reminders');
final calls = <MethodCall>[];

List<String> get methods => [for (final c in calls) c.method];
Map<Object?, Object?> get lastSent => calls.last.arguments as Map<Object?, Object?>;

/// Stands in for MainActivity.kt.
void fakePhone(WidgetTester t, {bool allow = true, bool alarmsWork = true}) {
  calls.clear();
  final messenger = t.binding.defaultBinaryMessenger;
  messenger.setMockMethodCallHandler(channel, (call) async {
    calls.add(call);
    return switch (call.method) { 'requestPermission' => allow, 'schedule' => alarmsWork, _ => true };
  });
  addTearDown(() => messenger.setMockMethodCallHandler(channel, null));
}

class NoReminders extends ReminderChannel {
  const NoReminders();
  @override
  bool get supported => false;
}

Finder tile(String title) => find.widgetWithText(SwitchListTile, title);
bool isOn(WidgetTester t, String title) => t.widget<SwitchListTile>(tile(title)).value;

Future<void> openReminders(WidgetTester t, AppState s) async {
  phone(t);
  await t.pumpWidget(wrap(s, const SettingsScreen()));
  await scrollTo(t, find.text('Reminders'));
}

void main() {
  testWidgets('every reminder is off by default and nothing is asked', (t) async {
    fakePhone(t);
    await openReminders(t, await makeState());
    for (final title in ['Morning routine', 'Night routine', 'Weekly scan', 'Water, every 2 hours']) {
      expect(isOn(t, title), isFalse, reason: title);
    }
    expect(find.text('A general habit reminder. It is not based on your scan.'), findsOneWidget);
    expect(find.text('Time'), findsNothing);
    expect(calls, isEmpty);
  });

  testWidgets('turning one on asks permission, then schedules and is remembered', (t) async {
    fakePhone(t);
    await openReminders(t, await makeState());
    await t.tap(tile('Morning routine'));
    await settle(t, 5);
    expect(methods, ['requestPermission', 'schedule']);
    expect(lastSent, const ReminderSettings(morningOn: true).toJson());
    expect(isOn(t, 'Morning routine'), isTrue);
    expect(find.text('8:00 AM'), findsOneWidget);
    expect(AppState(await SharedPreferences.getInstance()).reminders.morningOn, isTrue);

    calls.clear();
    await t.tap(tile('Morning routine'));
    await settle(t, 5);
    expect(methods, ['schedule'], reason: 'turning off never asks');
    expect(lastSent['morningOn'], isFalse);
    expect(isOn(t, 'Morning routine'), isFalse);
  });

  testWidgets('a denied permission leaves the switch off and says why', (t) async {
    fakePhone(t, allow: false);
    final s = await makeState();
    await openReminders(t, s);
    await t.tap(tile('Water, every 2 hours'));
    await settle(t, 5);
    expect(methods, ['requestPermission']);
    expect(isOn(t, 'Water, every 2 hours'), isFalse);
    expect(s.reminders.waterOn, isFalse);
    expect(find.textContaining('this reminder stays off'), findsOneWidget);
  });

  testWidgets('a reminder the phone could not set goes back off', (t) async {
    fakePhone(t, alarmsWork: false);
    await openReminders(t, await makeState());
    await t.tap(tile('Night routine'));
    await settle(t, 5);
    expect(methods, ['requestPermission', 'schedule']);
    expect(isOn(t, 'Night routine'), isFalse);
    expect(find.textContaining('could not be saved'), findsOneWidget);
    expect(AppState(await SharedPreferences.getInstance()).reminders.nightOn, isFalse);
  });

  testWidgets('the weekly day and the water hours can be changed', (t) async {
    fakePhone(t);
    await openReminders(t, await makeState());
    await t.tap(tile('Weekly scan'));
    await settle(t, 5);
    await t.tap(find.text('Day'));
    await t.pumpAndSettle();
    await t.tap(find.text('Wednesday'));
    await t.pumpAndSettle();
    expect(lastSent['weeklyDay'], DateTime.wednesday);
    expect(find.text('Wednesday'), findsOneWidget);

    await t.tap(tile('Water, every 2 hours'));
    await settle(t, 5);
    await t.tap(find.text('Until'));
    await t.pumpAndSettle();
    expect(find.widgetWithText(SimpleDialogOption, '10:00 AM'), findsNothing, reason: 'at least two hours after the start');
    await t.tap(find.widgetWithText(SimpleDialogOption, '11:00 AM'));
    await t.pumpAndSettle();
    expect(lastSent['waterEnd'], 11);
    expect(methods.where((m) => m == 'requestPermission').length, 2, reason: 'changing a time does not ask');
  });

  testWidgets('delete my data cancels the reminders and clears their settings', (t) async {
    fakePhone(t);
    final s = await makeState();
    await openReminders(t, s);
    await t.tap(tile('Night routine'));
    await settle(t, 5);
    expect(s.reminders.nightOn, isTrue);
    await scrollTo(t, find.text('Delete my data'));
    await t.tap(find.text('Delete my data'));
    await t.pumpAndSettle();
    await t.tap(find.text('Delete'));
    await settle(t, 5);
    expect(methods.last, 'cancelAll');
    expect(s.reminders.nightOn, isFalse);
    expect((await SharedPreferences.getInstance()).containsKey('reminders'), isFalse);
  });

  testWidgets('the section is hidden where reminders are not supported', (t) async {
    phone(t);
    SharedPreferences.setMockInitialValues({});
    final s = AppState(await SharedPreferences.getInstance(), reminderChannel: const NoReminders());
    await t.pumpWidget(wrap(s, const SettingsScreen()));
    // The section would sit between these two, so both being on screen shows it is not there.
    expect(find.text('Camera'), findsOneWidget);
    expect(find.text('Your data'), findsOneWidget);
    expect(find.text('Reminders'), findsNothing);
  });
}

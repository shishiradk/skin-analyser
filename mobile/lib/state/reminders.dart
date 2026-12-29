import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

/// What the person chose in Settings. Everything starts off. Times of day are minutes after
/// midnight, [weeklyDay] is DateTime.monday..sunday, and the water hours are whole hours.
class ReminderSettings {
  const ReminderSettings({
    this.morningOn = false,
    this.morningAt = 8 * 60,
    this.nightOn = false,
    this.nightAt = 21 * 60 + 30,
    this.weeklyOn = false,
    this.weeklyDay = DateTime.sunday,
    this.weeklyAt = 10 * 60,
    this.waterOn = false,
    this.waterStart = 9,
    this.waterEnd = 21,
  });

  factory ReminderSettings.fromJson(Map<String, dynamic> j) {
    const d = ReminderSettings();
    return ReminderSettings(
      morningOn: j['morningOn'] as bool? ?? d.morningOn,
      morningAt: j['morningAt'] as int? ?? d.morningAt,
      nightOn: j['nightOn'] as bool? ?? d.nightOn,
      nightAt: j['nightAt'] as int? ?? d.nightAt,
      weeklyOn: j['weeklyOn'] as bool? ?? d.weeklyOn,
      weeklyDay: j['weeklyDay'] as int? ?? d.weeklyDay,
      weeklyAt: j['weeklyAt'] as int? ?? d.weeklyAt,
      waterOn: j['waterOn'] as bool? ?? d.waterOn,
      waterStart: j['waterStart'] as int? ?? d.waterStart,
      waterEnd: j['waterEnd'] as int? ?? d.waterEnd,
    );
  }

  final bool morningOn;
  final int morningAt;
  final bool nightOn;
  final int nightAt;
  final bool weeklyOn;
  final int weeklyDay;
  final int weeklyAt;
  final bool waterOn;
  final int waterStart;
  final int waterEnd;

  /// Saved on the phone and sent over the channel; Reminders.kt reads the same keys.
  Map<String, Object> toJson() => {
        'morningOn': morningOn,
        'morningAt': morningAt,
        'nightOn': nightOn,
        'nightAt': nightAt,
        'weeklyOn': weeklyOn,
        'weeklyDay': weeklyDay,
        'weeklyAt': weeklyAt,
        'waterOn': waterOn,
        'waterStart': waterStart,
        'waterEnd': waterEnd,
      };

  ReminderSettings copyWith({
    bool? morningOn,
    int? morningAt,
    bool? nightOn,
    int? nightAt,
    bool? weeklyOn,
    int? weeklyDay,
    int? weeklyAt,
    bool? waterOn,
    int? waterStart,
    int? waterEnd,
  }) =>
      ReminderSettings(
        morningOn: morningOn ?? this.morningOn,
        morningAt: morningAt ?? this.morningAt,
        nightOn: nightOn ?? this.nightOn,
        nightAt: nightAt ?? this.nightAt,
        weeklyOn: weeklyOn ?? this.weeklyOn,
        weeklyDay: weeklyDay ?? this.weeklyDay,
        weeklyAt: weeklyAt ?? this.weeklyAt,
        waterOn: waterOn ?? this.waterOn,
        waterStart: waterStart ?? this.waterStart,
        waterEnd: waterEnd ?? this.waterEnd,
      );

  /// True when a reminder is on here that was off in [before].
  bool turnsOnFrom(ReminderSettings before) =>
      (morningOn && !before.morningOn) ||
      (nightOn && !before.nightOn) ||
      (weeklyOn && !before.weeklyOn) ||
      (waterOn && !before.waterOn);
}

/// The phone side of reminders (MainActivity.kt). Every call answers false when it did not work.
class ReminderChannel {
  const ReminderChannel();

  static const _channel = MethodChannel('skin_analyser/reminders');

  /// Only Android has the native half so far.
  bool get supported => !kIsWeb && defaultTargetPlatform == TargetPlatform.android;

  /// Shows Android's notification prompt when it is still needed; true when allowed.
  Future<bool> requestPermission() => _call('requestPermission');

  /// Replaces every alarm with the ones in [settings].
  Future<bool> schedule(ReminderSettings settings) => _call('schedule', settings.toJson());

  /// Cancels every alarm, clears shown reminders and forgets the phone's copy of the settings.
  Future<bool> cancelAll() => _call('cancelAll');

  static Future<bool> _call(String method, [Object? arguments]) async {
    try {
      return await _channel.invokeMethod<bool>(method, arguments) ?? false;
    } on PlatformException {
      return false;
    } on MissingPluginException {
      return false;
    }
  }
}

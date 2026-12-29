import 'dart:convert';
import 'dart:math';
import 'dart:typed_data';

import 'package:material_ui/material_ui.dart';
import 'package:shared_preferences/shared_preferences.dart';

import '../api/client.dart';
import '../api/models.dart';
import 'history.dart';
import 'reminders.dart';

/// Everything the screens share. Persisted with shared_preferences; photos never are.
class AppState extends ChangeNotifier {
  AppState(
    this._prefs, {
    SkinApiClient Function(String baseUrl, String apiKey)? clientFactory,
    this.reminderChannel = const ReminderChannel(),
  }) : _clientFactory = clientFactory ?? ((u, k) => SkinApiClient(baseUrl: u, apiKey: k)) {
    _load();
  }

  /// The public Space from docs/API.md. A setting, not hard-coded into requests.
  static const defaultBaseUrl = 'https://shishir11-skin-analyser-api.hf.space';

  final SharedPreferences _prefs;
  final SkinApiClient Function(String baseUrl, String apiKey) _clientFactory;
  final ReminderChannel reminderChannel;

  String baseUrl = defaultBaseUrl;
  String apiKey = '';
  bool onboarded = false;

  /// The policy text a person has to accept before anything else opens. Raise it to ask again.
  static const policyVersion = 1;
  int _acceptedPolicy = 0;
  bool get policyAccepted => _acceptedPolicy >= policyVersion;

  /// Metric ids the person picked in "About you"; they only reorder results.
  List<String> focus = [];
  String? sunReaction;
  bool keepHistory = true;
  bool backupOnServer = false;
  String? subjectId;
  bool autoShoot = false;
  ReminderSettings reminders = const ReminderSettings();

  List<LocalScan> history = [];
  ScanResult? lastResult;
  DateTime? lastResultAt;

  /// Held in memory only, so the face map can be drawn on the photo just taken.
  Uint8List? lastPhoto;

  /// Diary tags chosen for the next scan.
  List<String> pendingTags = [];

  /// "yyyy-mm-dd" -> ticked steps like "am:spf".
  Map<String, Set<String>> ticks = {};

  SkinApiClient? _client;
  SkinApiClient get client => _client ??= _clientFactory(baseUrl, apiKey);

  void _load() {
    final p = _prefs;
    baseUrl = p.getString('baseUrl') ?? defaultBaseUrl;
    apiKey = p.getString('apiKey') ?? '';
    onboarded = p.getBool('onboarded') ?? false;
    _acceptedPolicy = p.getInt('acceptedPolicy') ?? 0;
    focus = p.getStringList('focus') ?? [];
    sunReaction = p.getString('sunReaction');
    keepHistory = p.getBool('keepHistory') ?? true;
    backupOnServer = p.getBool('backupOnServer') ?? false;
    subjectId = p.getString('subjectId');
    autoShoot = p.getBool('autoShoot') ?? false;
    try {
      history = [
        for (final e in jsonDecode(p.getString('history') ?? '[]') as List) LocalScan.fromJson((e as Map).cast()),
      ];
    } catch (_) {
      history = [];
    }
    try {
      final raw = p.getString('lastResult');
      if (raw != null) {
        final j = (jsonDecode(raw) as Map).cast<String, dynamic>();
        lastResult = ScanResult.fromJson((j['result'] as Map).cast(), scanId: j['scan_id'] as String?);
        lastResultAt = DateTime.tryParse(j['at'] as String? ?? '');
      }
    } catch (_) {
      lastResult = null;
    }
    try {
      final t = (jsonDecode(p.getString('ticks') ?? '{}') as Map).cast<String, dynamic>();
      ticks = {for (final e in t.entries) e.key: {...(e.value as List).whereType<String>()}};
    } catch (_) {
      ticks = {};
    }
    try {
      reminders = ReminderSettings.fromJson((jsonDecode(p.getString('reminders') ?? '{}') as Map).cast());
    } catch (_) {
      reminders = const ReminderSettings();
    }
  }

  Future<void> saveSettings({required String baseUrl, required String apiKey, bool? autoShoot}) async {
    this.baseUrl = baseUrl.trim().isEmpty ? defaultBaseUrl : baseUrl.trim();
    this.apiKey = apiKey.trim();
    if (autoShoot != null) this.autoShoot = autoShoot;
    _client?.close();
    _client = null;
    await _prefs.setString('baseUrl', this.baseUrl);
    await _prefs.setString('apiKey', this.apiKey);
    await _prefs.setBool('autoShoot', this.autoShoot);
    notifyListeners();
  }

  Future<void> saveProfile({required List<String> focus, String? sunReaction, required bool keepHistory, required bool backupOnServer}) async {
    this.focus = focus;
    this.sunReaction = sunReaction;
    await setHistoryChoice(keepHistory: keepHistory, backupOnServer: backupOnServer, notify: false);
    onboarded = true;
    await _prefs.setStringList('focus', focus);
    if (sunReaction != null) await _prefs.setString('sunReaction', sunReaction);
    await _prefs.setBool('onboarded', true);
    notifyListeners();
  }

  Future<void> acceptPolicy() async {
    _acceptedPolicy = policyVersion;
    await _prefs.setInt('acceptedPolicy', policyVersion);
    notifyListeners();
  }

  Future<void> skipOnboarding() async {
    onboarded = true;
    await _prefs.setBool('onboarded', true);
    notifyListeners();
  }

  Future<void> setHistoryChoice({required bool keepHistory, required bool backupOnServer, bool notify = true}) async {
    this.keepHistory = keepHistory;
    this.backupOnServer = backupOnServer;
    if (backupOnServer && subjectId == null) {
      subjectId = _newSubjectId();
      await _prefs.setString('subjectId', subjectId!);
    }
    if (!keepHistory) {
      history = [];
      await _prefs.remove('history');
    }
    await _prefs.setBool('keepHistory', keepHistory);
    await _prefs.setBool('backupOnServer', backupOnServer);
    if (notify) notifyListeners();
  }

  /// Random id, generated on the phone; the server learns nothing else about the person.
  static String _newSubjectId() {
    final r = Random.secure();
    return List.generate(16, (_) => r.nextInt(256).toRadixString(16).padLeft(2, '0')).join();
  }

  /// subject_id to send with a scan, only when the person opted in to a server copy.
  String? get scanSubjectId => backupOnServer ? subjectId : null;

  void setPendingTags(List<String> tags) {
    pendingTags = tags;
    notifyListeners();
  }

  Future<void> recordResult(ScanResult r, {Uint8List? photo, DateTime? at}) async {
    final when = at ?? DateTime.now();
    lastResult = r;
    lastResultAt = when;
    lastPhoto = photo;
    final tags = pendingTags;
    pendingTags = [];
    if (keepHistory && r.faceDetected) {
      history = [...history, LocalScan.fromResult(r, at: when, tags: tags)];
      await _prefs.setString('history', jsonEncode([for (final s in history) s.toJson()]));
    }
    // Keep the latest result (without the face-map PNGs) so routine and home survive a restart.
    final slim = Map<String, dynamic>.from(r.raw)..remove('overlays');
    await _prefs.setString('lastResult', jsonEncode({'scan_id': r.scanId, 'at': when.toIso8601String(), 'result': slim}));
    notifyListeners();
  }

  static String dayKey(DateTime d) =>
      '${d.year.toString().padLeft(4, '0')}-${d.month.toString().padLeft(2, '0')}-${d.day.toString().padLeft(2, '0')}';

  bool isTicked(DateTime day, String slot, String stepId) => ticks[dayKey(day)]?.contains('$slot:$stepId') ?? false;

  Future<void> toggleTick(DateTime day, String slot, String stepId) async {
    final k = dayKey(day);
    final set = {...?ticks[k]};
    final id = '$slot:$stepId';
    set.contains(id) ? set.remove(id) : set.add(id);
    ticks = {...ticks, k: set};
    // keep two weeks of ticks; older ones are not shown anywhere
    final cutoff = dayKey(day.subtract(const Duration(days: 14)));
    ticks.removeWhere((key, _) => key.compareTo(cutoff) < 0);
    await _prefs.setString('ticks', jsonEncode({for (final e in ticks.entries) e.key: e.value.toList()}));
    notifyListeners();
  }

  Streak streak(DateTime now) => weeklyStreak(history, now);

  bool get remindersSupported => reminderChannel.supported;

  /// Saves the reminders and sets the phone's alarms. Android asks for permission when one is
  /// turned on. If that fails the old settings stay, and the text to show the person is returned.
  Future<String?> setReminders(ReminderSettings next) async {
    if (next.turnsOnFrom(reminders) && !await reminderChannel.requestPermission()) {
      return 'Notifications are not allowed, so this reminder stays off. You can allow them in your phone settings.';
    }
    final before = reminders;
    await _saveReminders(next);
    if (await reminderChannel.schedule(next)) return null;
    await _saveReminders(before);
    return 'The reminder could not be saved. Please try again.';
  }

  Future<void> _saveReminders(ReminderSettings r) async {
    reminders = r;
    await _prefs.setString('reminders', jsonEncode(r.toJson()));
    notifyListeners();
  }

  /// "Delete my data": erases the server copy (if any) and everything on the phone.
  /// A server with history off refuses the erase for good, so the phone copy still goes. The
  /// subject id is then returned: it is the only handle on scores saved before history was off.
  Future<String?> deleteAllData() async {
    final sid = subjectId;
    String? notErasedOnServer;
    if (sid != null) {
      try {
        await client.deleteSubject(sid);
      } on ApiException catch (e) {
        if (!e.isHistoryOff) rethrow; // may work later, so the phone copy stays until it does
        notErasedOnServer = sid;
      }
    }
    history = [];
    lastResult = null;
    lastResultAt = null;
    lastPhoto = null;
    ticks = {};
    subjectId = null;
    backupOnServer = false;
    for (final k in ['history', 'lastResult', 'ticks', 'subjectId']) {
      await _prefs.remove(k);
    }
    await _prefs.setBool('backupOnServer', false);
    // The key is written before any alarm is set, so without it there is nothing to cancel. If
    // cancelling fails the settings stay on screen, because the alarms are still there.
    if (_prefs.containsKey('reminders') && await reminderChannel.cancelAll()) {
      reminders = const ReminderSettings();
      await _prefs.remove('reminders');
    }
    notifyListeners();
    return notErasedOnServer;
  }
}

/// Makes [AppState] reachable from any screen without an extra package.
class AppScope extends InheritedNotifier<AppState> {
  const AppScope({super.key, required AppState state, required super.child}) : super(notifier: state);

  static AppState of(BuildContext context) => context.dependOnInheritedWidgetOfExactType<AppScope>()!.notifier!;
  static AppState read(BuildContext context) => context.getInheritedWidgetOfExactType<AppScope>()!.notifier!;
}

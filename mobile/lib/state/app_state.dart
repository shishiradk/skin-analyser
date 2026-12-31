import 'dart:async' show unawaited;
import 'dart:convert';
import 'dart:io' show FileSystemException;
import 'dart:math';
import 'dart:typed_data';

import 'package:flutter/foundation.dart' show compute, mapEquals;
import 'package:material_ui/material_ui.dart';
import 'package:shared_preferences/shared_preferences.dart';

import '../api/client.dart';
import '../api/models.dart';
import 'history.dart';
import 'progress_photos.dart';
import 'reminders.dart';

/// Everything the screens share. Persisted with shared_preferences; the photo of the day is kept
/// apart, in [photos].
class AppState extends ChangeNotifier {
  AppState(
    this._prefs, {
    SkinApiClient Function(String baseUrl, String apiKey)? clientFactory,
    this.reminderChannel = const ReminderChannel(),
    ProgressPhotos? photos,
  })  : _clientFactory = clientFactory ?? ((u, k) => SkinApiClient(baseUrl: u, apiKey: k)),
        photos = photos ?? ProgressPhotos.none() {
    _load();
  }

  /// The public Space from docs/API.md. A setting, not hard-coded into requests.
  static const defaultBaseUrl = 'https://shishir11-skin-analyser-api.hf.space';

  final SharedPreferences _prefs;
  final SkinApiClient Function(String baseUrl, String apiKey) _clientFactory;
  final ReminderChannel reminderChannel;
  final ProgressPhotos photos;

  String baseUrl = defaultBaseUrl;
  String apiKey = '';
  bool onboarded = false;

  /// The policy text a person has to accept before anything else opens. Raise it to ask again.
  static const policyVersion = 2;
  int _acceptedPolicy = 0;
  bool get policyAccepted => _acceptedPolicy >= policyVersion;

  /// Metric ids the person picked in "About you"; they only reorder results.
  List<String> focus = [];
  String? sunReaction;
  bool keepHistory = true;

  /// Scores are also saved on the server unless the person turns that off (the policy says so).
  bool backupOnServer = true;

  /// The id those scores are saved under. Null means the server holds nothing for this phone.
  String? subjectId;
  bool _subjectIdIsNew = false;

  /// The server refused to keep the last scan's scores, so they are only on this phone.
  bool serverKeepsNone = false;

  /// One photo a day for before and after, only on this phone.
  bool keepPhotos = true;
  int _photoRound = 0;
  bool autoShoot = false;
  ReminderSettings reminders = const ReminderSettings();

  /// Question id -> yes / no / not_sure, only what the person chose to answer. Kept on this phone
  /// and sent with a scan, so the routine fits; the server does not save them.
  Map<String, String> skinAnswers = {};

  /// The questions, from the server. Null while they are not known or when it has none.
  SkinQuestions? skinQuestions;
  bool _askedForQuestions = false;

  List<LocalScan> history = [];
  ScanResult? lastResult;
  DateTime? lastResultAt;

  /// The photo of [lastResult]. After a restart it is the small copy in [photos], if one was kept.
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
    backupOnServer = p.getBool('backupOnServer') ?? true;
    serverKeepsNone = p.getBool('serverKeepsNone') ?? false;
    keepPhotos = p.getBool('keepPhotos') ?? true;
    subjectId = p.getString('subjectId');
    autoShoot = p.getBool('autoShoot') ?? false;
    try {
      final a = (jsonDecode(p.getString('skinAnswers') ?? '{}') as Map).cast<String, dynamic>();
      skinAnswers = {for (final e in a.entries) if (e.value is String) e.key: e.value as String};
    } catch (_) {
      skinAnswers = {};
    }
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
        lastPhoto = _keptPhoto(lastResultAt);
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
    skinQuestions = null; // another server may not have them
    _askedForQuestions = false;
    await _prefs.setString('baseUrl', this.baseUrl);
    await _prefs.setString('apiKey', this.apiKey);
    await _prefs.setBool('autoShoot', this.autoShoot);
    notifyListeners();
  }

  Future<void> saveProfile({required List<String> focus, String? sunReaction, required bool keepHistory, required bool backupOnServer, bool? keepPhotos}) async {
    this.focus = focus;
    this.sunReaction = sunReaction;
    await setHistoryChoice(keepHistory: keepHistory, backupOnServer: backupOnServer, notify: false);
    if (keepPhotos != null) await setKeepPhotos(keepPhotos);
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

  /// subject_id to send with a scan, made on the first one; null when the person wants no
  /// server copy. Call [scanAccepted] once the server has answered.
  Future<String?> subjectIdForScan() async {
    if (!backupOnServer) return null;
    if (subjectId == null) {
      subjectId = _newSubjectId();
      _subjectIdIsNew = true;
      await _prefs.setString('subjectId', subjectId!);
    }
    return subjectId;
  }

  /// A server with history off keeps nothing, so an id it never accepted is forgotten.
  Future<void> scanAccepted({required bool savedOnServer}) async {
    if (!savedOnServer && _subjectIdIsNew) {
      subjectId = null;
      await _prefs.remove('subjectId');
    }
    _subjectIdIsNew = false;
    serverKeepsNone = backupOnServer && !savedOnServer;
    await _prefs.setBool('serverKeepsNone', serverKeepsNone);
    notifyListeners();
  }

  /// "Only on this phone": later scans are not saved on the server, and the copy there is erased.
  /// Saving stops first, so it holds even when the erase fails; the id is then kept to try again.
  /// Returns the id if the server refuses the erase for good (see [deleteAllData]).
  Future<String?> keepScoresOnlyOnPhone() async {
    backupOnServer = false;
    serverKeepsNone = false;
    await _prefs.setBool('backupOnServer', false);
    await _prefs.setBool('serverKeepsNone', false);
    notifyListeners();
    final notErased = await _eraseServerCopy();
    subjectId = null;
    await _prefs.remove('subjectId');
    notifyListeners();
    return notErased;
  }

  Future<String?> _eraseServerCopy() async {
    final sid = subjectId;
    if (sid == null) return null;
    try {
      await client.deleteSubject(sid);
      return null;
    } on ApiException catch (e) {
      if (!e.isHistoryOff) rethrow; // may work later
      return sid;
    }
  }

  /// Turning it off deletes the photos already kept.
  Future<void> setKeepPhotos(bool keep) async {
    keepPhotos = keep;
    if (!keep) {
      _photoRound++;
      photos.deleteAll();
      lastPhoto = null;
    }
    await _prefs.setBool('keepPhotos', keep);
    notifyListeners();
  }

  /// The file name holds the scan's time in milliseconds.
  static bool _isPhotoOf(DayPhoto p, DateTime? at) => p.at.millisecondsSinceEpoch == at?.millisecondsSinceEpoch;

  Uint8List? _keptPhoto(DateTime? at) {
    try {
      return photos.days.where((p) => _isPhotoOf(p, at)).firstOrNull?.file.readAsBytesSync();
    } on FileSystemException {
      return null;
    }
  }

  void deletePhoto(DayPhoto photo) {
    photos.delete(photo);
    if (_isPhotoOf(photo, lastResultAt)) lastPhoto = null;
    notifyListeners();
  }

  Future<void> _keepDayPhoto(Uint8List photo, DateTime at) async {
    final round = _photoRound;
    try {
      final small = await compute(progressPhotoSize, photo);
      if (!keepPhotos || round != _photoRound) return; // turned off or deleted meanwhile
      photos.save(small, at);
      notifyListeners();
    } on FileSystemException {
      return; // no room: the result still counts, only today's photo is missing
    }
  }

  /// Asks the server once. If it cannot be reached, the next visit to the routine asks again.
  Future<void> loadSkinQuestions() async {
    if (_askedForQuestions) return;
    _askedForQuestions = true;
    final from = client;
    try {
      final q = await from.skinQuestions();
      if (!identical(from, _client)) return; // the server was changed meanwhile
      skinQuestions = q == null || q.questions.isEmpty || q.answers.isEmpty ? null : q;
      notifyListeners();
    } on ApiException {
      if (identical(from, _client)) _askedForQuestions = false;
    }
  }

  /// Whether the routine on screen was built with the answers the person has now.
  bool get routineUsesAnswers => mapEquals(lastResult?.recommendations.skinType?.answers ?? const {}, skinAnswers);

  /// Saves the answers, then has the routine built again. The answers stay saved when that fails:
  /// the next scan sends them.
  Future<void> saveSkinAnswers(Map<String, String> answers) async {
    skinAnswers = {...answers};
    await _writeSkinAnswers();
    notifyListeners();
    final r = lastResult;
    if (r == null || routineUsesAnswers) return;
    final rec = await client.routine(skinAnswers, scanId: r.scanId, result: _withoutOverlays(r));
    if (!identical(r, lastResult)) return; // a new scan came in, or everything was deleted
    lastResult = ScanResult.fromJson({...r.raw, 'recommendations': rec}, scanId: r.scanId);
    await _writeLastResult();
    notifyListeners();
  }

  Future<void> _writeSkinAnswers() =>
      skinAnswers.isEmpty ? _prefs.remove('skinAnswers') : _prefs.setString('skinAnswers', jsonEncode(skinAnswers));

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
    if (photo != null && keepPhotos && photos.supported && r.usable) {
      unawaited(_keepDayPhoto(photo, when));
    }
    await _writeLastResult();
    notifyListeners();
  }

  /// The result without the face-map PNGs, which are too big to keep or send back.
  static Json _withoutOverlays(ScanResult r) => Map<String, dynamic>.from(r.raw)..remove('overlays');

  /// Keeps the latest result so routine and home survive a restart.
  Future<void> _writeLastResult() async {
    final r = lastResult;
    final at = lastResultAt;
    if (r == null || at == null) return;
    await _prefs.setString(
        'lastResult', jsonEncode({'scan_id': r.scanId, 'at': at.toIso8601String(), 'result': _withoutOverlays(r)}));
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
    final notErasedOnServer = await _eraseServerCopy(); // if this throws, the phone copy stays too
    _photoRound++;
    photos.deleteAll();
    history = [];
    lastResult = null;
    lastResultAt = null;
    lastPhoto = null;
    ticks = {};
    skinAnswers = {};
    focus = [];
    sunReaction = null;
    subjectId = null;
    backupOnServer = false;
    for (final k in ['history', 'lastResult', 'ticks', 'skinAnswers', 'focus', 'sunReaction', 'subjectId']) {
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

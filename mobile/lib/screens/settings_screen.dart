import 'package:material_ui/material_ui.dart';

import '../api/client.dart';
import '../state/app_state.dart';
import '../state/reminders.dart';
import '../theme/skin_theme.dart';
import '../widgets/common.dart';
import 'policy_screen.dart';

/// Server address and key (API.md: both are settings, the key may be rotated), reminders,
/// history choices, and "Delete my data" (stores require one when history is kept).
class SettingsScreen extends StatefulWidget {
  const SettingsScreen({super.key});

  @override
  State<SettingsScreen> createState() => _SettingsScreenState();
}

class _SettingsScreenState extends State<SettingsScreen> {
  late final TextEditingController _url;
  late final TextEditingController _key;
  String? _health;
  bool _checking = false;
  bool _savingReminder = false;

  static const _weekdays = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'];

  @override
  void initState() {
    super.initState();
    final s = AppScope.read(context);
    _url = TextEditingController(text: s.baseUrl);
    _key = TextEditingController(text: s.apiKey);
  }

  @override
  void dispose() {
    _url.dispose();
    _key.dispose();
    super.dispose();
  }

  Future<void> _saveAndCheck() async {
    final s = AppScope.read(context);
    await s.saveSettings(baseUrl: _url.text, apiKey: _key.text);
    setState(() {
      _checking = true;
      _health = null;
    });
    try {
      final h = await s.client.health();
      final loaded = (h['loaded'] as List?)?.length;
      setState(() => _health = 'Connected: ${h['status'] ?? 'ok'}${loaded == null ? '' : ', $loaded models loaded'}.');
    } on ApiException catch (e) {
      setState(() => _health = e.friendly);
    } finally {
      if (mounted) setState(() => _checking = false);
    }
  }

  Future<void> _delete() async {
    final s = AppScope.read(context);
    final ok = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Delete all your data?'),
        content: Text(s.subjectId == null
            ? 'This removes every score, photo, answer, routine tick, reminder and the last result from this phone. It cannot be undone.'
            : 'This erases your scores on the server and removes everything from this phone, photos too. It cannot be undone.'),
        actions: [
          TextButton(onPressed: () => Navigator.of(ctx).pop(false), child: const Text('Cancel')),
          TextButton(
            style: TextButton.styleFrom(foregroundColor: SkinColors.alert),
            onPressed: () => Navigator.of(ctx).pop(true),
            child: const Text('Delete'),
          ),
        ],
      ),
    );
    if (ok != true) return;
    try {
      final notErased = await s.deleteAllData();
      if (!mounted) return;
      if (notErased != null) return await _showNotErased('Deleted from this phone', notErased);
      ScaffoldMessenger.of(context).showSnackBar(const SnackBar(content: Text('All your data was deleted.')));
    } on ApiException catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context)
            .showSnackBar(SnackBar(content: Text('Nothing was deleted: ${e.friendly}${e.requestId == null ? '' : ' (request ${e.requestId})'}')));
      }
    }
  }

  Future<void> _showNotErased(String title, String id) => showDialog<void>(
        context: context,
        builder: (ctx) => AlertDialog(
          title: Text(title),
          content: SelectableText('Score history is turned off on this server, so it did not process the delete request. '
              'If your scores were backed up there earlier, ask the service to erase them and give this ID:\n\n$id'),
          actions: [TextButton(onPressed: () => Navigator.of(ctx).pop(), child: const Text('OK'))],
        ),
      );

  Future<bool> _confirm(String title, String text, String action) async =>
      await showDialog<bool>(
        context: context,
        builder: (ctx) => AlertDialog(
          title: Text(title),
          content: Text(text),
          actions: [
            TextButton(onPressed: () => Navigator.of(ctx).pop(false), child: const Text('Cancel')),
            TextButton(
              style: TextButton.styleFrom(foregroundColor: SkinColors.alert),
              onPressed: () => Navigator.of(ctx).pop(true),
              child: Text(action),
            ),
          ],
        ),
      ) ??
      false;

  /// Turning the server copy off also erases what is there, so "only on this phone" is true.
  Future<void> _setServerCopy(bool on) async {
    final s = AppScope.read(context);
    if (on) return s.setHistoryChoice(keepHistory: s.keepHistory, backupOnServer: true);
    if (s.subjectId != null &&
        !await _confirm('Keep scores only on this phone?', 'Your scores on our server will be deleted. The ones on this phone stay.', 'Delete from server')) {
      return;
    }
    if (!mounted) return;
    final messenger = ScaffoldMessenger.of(context);
    try {
      final notErased = await s.keepScoresOnlyOnPhone();
      if (!mounted) return;
      if (notErased != null) return await _showNotErased('New scores stay on this phone', notErased);
      messenger.showSnackBar(const SnackBar(content: Text('Your scores are now only on this phone.')));
    } on ApiException catch (e) {
      messenger.showSnackBar(SnackBar(content: Text('New scores stay on this phone, but the old ones are still on the server: ${e.friendly}')));
    }
  }

  Future<void> _setKeepPhotos(bool on) async {
    final s = AppScope.read(context);
    final n = s.photos.days.length;
    if (!on && n > 0 && !await _confirm('Delete your photos?', 'This deletes ${n == 1 ? 'the photo' : 'all $n photos'} kept on this phone. It cannot be undone.', 'Delete')) {
      return;
    }
    await s.setKeepPhotos(on);
  }

  Future<void> _setReminders(ReminderSettings next) async {
    if (_savingReminder || !mounted) return;
    _savingReminder = true;
    try {
      final problem = await AppScope.read(context).setReminders(next);
      if (problem != null && mounted) {
        ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(problem)));
      }
    } finally {
      _savingReminder = false;
    }
  }

  Future<void> _pickTime(int minutes, ReminderSettings Function(int minutes) change) async {
    final t = await showTimePicker(context: context, initialTime: TimeOfDay(hour: minutes ~/ 60, minute: minutes % 60));
    if (t != null) await _setReminders(change(t.hour * 60 + t.minute));
  }

  Future<void> _pickOne(String title, List<int> values, String Function(int value) label, ReminderSettings Function(int value) change) async {
    final v = await showDialog<int>(
      context: context,
      builder: (ctx) => SimpleDialog(
        title: Text(title),
        children: [
          for (final value in values)
            SimpleDialogOption(onPressed: () => Navigator.of(ctx).pop(value), child: Text(label(value), style: SkinText.bodyL)),
        ],
      ),
    );
    if (v != null) await _setReminders(change(v));
  }

  Widget _reminderSwitch(String title, bool value, ReminderSettings Function(bool on) change, {String? note}) => SwitchListTile(
        contentPadding: EdgeInsets.zero,
        title: Text(title),
        subtitle: note == null ? null : Text(note),
        value: value,
        onChanged: (v) => _setReminders(change(v)),
      );

  Widget _reminderDetail(String title, String value, VoidCallback onTap) => ListTile(
        contentPadding: EdgeInsets.zero,
        title: Text(title),
        trailing: Text(value, style: SkinText.label.copyWith(color: SkinColors.primary)),
        onTap: onTap,
      );

  List<Widget> _reminders(ReminderSettings r) {
    String clock(int minutes) => TimeOfDay(hour: minutes ~/ 60, minute: minutes % 60).format(context);
    String hour(int h) => clock(h * 60);
    String day(int d) => _weekdays[d - 1];
    return [
      const SizedBox(height: 12),
      const Text('Reminders', style: SkinText.label),
      _reminderSwitch('Morning routine', r.morningOn, (v) => r.copyWith(morningOn: v)),
      if (r.morningOn) _reminderDetail('Time', clock(r.morningAt), () => _pickTime(r.morningAt, (m) => r.copyWith(morningAt: m))),
      _reminderSwitch('Night routine', r.nightOn, (v) => r.copyWith(nightOn: v)),
      if (r.nightOn) _reminderDetail('Time', clock(r.nightAt), () => _pickTime(r.nightAt, (m) => r.copyWith(nightAt: m))),
      _reminderSwitch('Weekly scan', r.weeklyOn, (v) => r.copyWith(weeklyOn: v)),
      if (r.weeklyOn) ...[
        _reminderDetail('Day', day(r.weeklyDay),
            () => _pickOne('Day', [for (var d = 1; d <= 7; d++) d], day, (d) => r.copyWith(weeklyDay: d))),
        _reminderDetail('Time', clock(r.weeklyAt), () => _pickTime(r.weeklyAt, (m) => r.copyWith(weeklyAt: m))),
      ],
      _reminderSwitch('Water, every 2 hours', r.waterOn, (v) => r.copyWith(waterOn: v),
          note: 'Not based on your scan.'),
      if (r.waterOn) ...[
        _reminderDetail('From', hour(r.waterStart),
            () => _pickOne('From', [for (var h = 5; h <= r.waterEnd - 2; h++) h], hour, (h) => r.copyWith(waterStart: h))),
        _reminderDetail('Until', hour(r.waterEnd),
            () => _pickOne('Until', [for (var h = r.waterStart + 2; h <= 23; h++) h], hour, (h) => r.copyWith(waterEnd: h))),
      ],
    ];
  }

  @override
  Widget build(BuildContext context) {
    final s = AppScope.of(context);
    return Scaffold(
      body: SafeArea(
        child: ListView(padding: const EdgeInsets.fromLTRB(20, 12, 20, 24), children: [
          const BackHeader(title: 'Settings'),
          const SizedBox(height: 20),
          const Text('Camera', style: SkinText.label),
          SwitchListTile(
            contentPadding: EdgeInsets.zero,
            title: const Text('Shoot for me when every check is green'),
            value: s.autoShoot,
            onChanged: (v) => s.saveSettings(baseUrl: s.baseUrl, apiKey: s.apiKey, autoShoot: v),
          ),
          if (s.remindersSupported) ..._reminders(s.reminders),
          const SizedBox(height: 12),
          const Text('Your data', style: SkinText.label),
          SwitchListTile(
            contentPadding: EdgeInsets.zero,
            title: const Text('Keep my scores on this phone'),
            subtitle: const Text('For progress and streaks. Turning it off deletes them.'),
            value: s.keepHistory,
            onChanged: (v) => s.setHistoryChoice(keepHistory: v, backupOnServer: s.backupOnServer),
          ),
          SwitchListTile(
            contentPadding: EdgeInsets.zero,
            title: const Text('Also save my scores on the server'),
            subtitle: Text(s.backupOnServer && s.serverKeepsNone
                ? 'This server is not saving scores right now, so they are only on this phone.'
                : 'Scores only, never photos. Turning it off deletes them from the server.'),
            value: s.backupOnServer,
            onChanged: _setServerCopy,
          ),
          if (!s.backupOnServer && s.subjectId != null)
            TextButton(
              style: TextButton.styleFrom(foregroundColor: SkinColors.alert, minimumSize: const Size.fromHeight(44)),
              onPressed: () => _setServerCopy(false),
              child: const Text('Old scores are still on the server. Delete them'),
            ),
          if (s.photos.supported)
            SwitchListTile(
              contentPadding: EdgeInsets.zero,
              title: const Text('Keep one photo a day on this phone'),
              subtitle: const Text('For before and after. Turning it off deletes them.'),
              value: s.keepPhotos,
              onChanged: _setKeepPhotos,
            ),
          const SizedBox(height: 8),
          OutlinedButton(
            style: OutlinedButton.styleFrom(foregroundColor: SkinColors.alert, side: const BorderSide(color: SkinColors.alert)),
            onPressed: _delete,
            child: const Text('Delete my data'),
          ),
          const SizedBox(height: 16),
          ListTile(
            contentPadding: EdgeInsets.zero,
            title: const Text('Policy'),
            subtitle: const Text('Your photo, your data and how results work.'),
            trailing: const Icon(Icons.chevron_right),
            onTap: () => Navigator.of(context).push(MaterialPageRoute<void>(builder: (_) => const PolicyScreen())),
          ),
          ExpansionTile(
            title: const Text('Server'),
            tilePadding: EdgeInsets.zero,
            childrenPadding: const EdgeInsets.only(top: 8, bottom: 12),
            expandedCrossAxisAlignment: CrossAxisAlignment.stretch,
            shape: const Border(),
            children: [
              TextField(
                controller: _url,
                keyboardType: TextInputType.url,
                autocorrect: false,
                decoration: const InputDecoration(labelText: 'Server address', hintText: AppState.defaultBaseUrl),
              ),
              const SizedBox(height: 10),
              TextField(
                controller: _key,
                autocorrect: false,
                obscureText: true,
                decoration: const InputDecoration(labelText: 'API key (if the server has one)'),
              ),
              const SizedBox(height: 10),
              OutlinedButton(onPressed: _checking ? null : _saveAndCheck, child: Text(_checking ? 'Checking…' : 'Save and test connection')),
              if (_health != null) Padding(padding: const EdgeInsets.only(top: 8), child: Text(_health!, style: SkinText.caption)),
            ],
          ),
        ]),
      ),
    );
  }
}

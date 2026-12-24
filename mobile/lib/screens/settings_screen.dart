import 'package:material_ui/material_ui.dart';

import '../api/client.dart';
import '../state/app_state.dart';
import '../theme/skin_theme.dart';
import '../widgets/common.dart';

/// Server address and key (API.md: both are settings, the key may be rotated), history
/// choices, and "Delete my data" (stores require one when history is kept).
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
            ? 'This removes every score, routine tick and the last result from this phone. It cannot be undone.'
            : 'This erases your scores on the server and removes everything from this phone. It cannot be undone.'),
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
      if (notErased != null) {
        await showDialog<void>(
          context: context,
          builder: (ctx) => AlertDialog(
            title: const Text('Deleted from this phone'),
            content: SelectableText('Score history is turned off on this server, so it did not process the delete request. '
                'If your scores were backed up there earlier, ask the service to erase them and give this ID:\n\n$notErased'),
            actions: [TextButton(onPressed: () => Navigator.of(ctx).pop(), child: const Text('OK'))],
          ),
        );
        return;
      }
      ScaffoldMessenger.of(context).showSnackBar(const SnackBar(content: Text('All your data was deleted.')));
    } on ApiException catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context)
            .showSnackBar(SnackBar(content: Text('Nothing was deleted: ${e.friendly}${e.requestId == null ? '' : ' (request ${e.requestId})'}')));
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final s = AppScope.of(context);
    return Scaffold(
      body: SafeArea(
        child: ListView(padding: const EdgeInsets.fromLTRB(20, 12, 20, 24), children: [
          const BackHeader(title: 'Settings'),
          const SizedBox(height: 20),
          const Text('Server', style: SkinText.label),
          const SizedBox(height: 8),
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
            decoration: const InputDecoration(labelText: 'API key (leave empty if the server has none)'),
          ),
          const SizedBox(height: 10),
          OutlinedButton(onPressed: _checking ? null : _saveAndCheck, child: Text(_checking ? 'Checking…' : 'Save and test connection')),
          if (_health != null) Padding(padding: const EdgeInsets.only(top: 8), child: Text(_health!, style: SkinText.caption)),
          const SizedBox(height: 8),
          const Text('The free server sleeps when idle, so the first scan can take up to a minute.', style: SkinText.caption),
          const SizedBox(height: 24),
          const Text('Camera', style: SkinText.label),
          SwitchListTile(
            contentPadding: EdgeInsets.zero,
            title: const Text('Shoot for me when every check is green'),
            value: s.autoShoot,
            onChanged: (v) => s.saveSettings(baseUrl: s.baseUrl, apiKey: s.apiKey, autoShoot: v),
          ),
          const SizedBox(height: 12),
          const Text('Your data', style: SkinText.label),
          SwitchListTile(
            contentPadding: EdgeInsets.zero,
            title: const Text('Keep my scores on this phone'),
            subtitle: const Text('Needed for progress and streaks. Turning it off deletes the phone copy.'),
            value: s.keepHistory,
            onChanged: (v) => s.setHistoryChoice(keepHistory: v, backupOnServer: s.backupOnServer),
          ),
          SwitchListTile(
            contentPadding: EdgeInsets.zero,
            title: const Text('Also keep a copy on the server'),
            subtitle: const Text('Scores only, under a random id made on this phone.'),
            value: s.backupOnServer,
            onChanged: (v) => s.setHistoryChoice(keepHistory: s.keepHistory, backupOnServer: v),
          ),
          const SizedBox(height: 8),
          OutlinedButton(
            style: OutlinedButton.styleFrom(foregroundColor: SkinColors.alert, side: const BorderSide(color: SkinColors.alert)),
            onPressed: _delete,
            child: const Text('Delete my data'),
          ),
          const SizedBox(height: 24),
          const Text('Photos are analysed in memory and never stored, on the phone or the server.', style: SkinText.caption),
        ]),
      ),
    );
  }
}

import 'package:material_ui/material_ui.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'screens/home_shell.dart';
import 'screens/policy_screen.dart';
import 'screens/welcome_screen.dart';
import 'state/app_state.dart';
import 'state/progress_photos.dart';
import 'theme/skin_theme.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final prefs = await SharedPreferences.getInstance();
  runApp(SkinAnalyserApp(state: AppState(prefs, photos: await ProgressPhotos.open())));
}

class SkinAnalyserApp extends StatelessWidget {
  const SkinAnalyserApp({super.key, required this.state});
  final AppState state;

  @override
  Widget build(BuildContext context) => AppScope(
        state: state,
        child: MaterialApp(
          title: 'Skin Analyser',
          debugShowCheckedModeBanner: false,
          theme: skinTheme(),
          home: const _Root(),
        ),
      );
}

class _Root extends StatelessWidget {
  const _Root();

  @override
  Widget build(BuildContext context) {
    final s = AppScope.of(context);
    if (!s.policyAccepted) return PolicyScreen(onAccept: s.acceptPolicy);
    return s.onboarded ? HomeShell(key: HomeShell.shellKey) : const WelcomeScreen();
  }
}

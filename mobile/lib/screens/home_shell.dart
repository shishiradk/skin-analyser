import 'dart:async' show unawaited;

import 'package:material_ui/material_ui.dart';

import '../state/app_state.dart';
import '../theme/skin_theme.dart';
import 'camera_screen.dart';
import 'home_screen.dart';
import 'progress_screen.dart';
import 'results_screen.dart';
import 'routine_screen.dart';

/// Bottom tabs from the Home design: Home, Scan, Routine, Progress.
class HomeShell extends StatefulWidget {
  const HomeShell({super.key, this.initialTab = 0});
  final int initialTab;

  static const home = 0, scan = 1, routine = 2, progress = 3;

  /// Switch tab from anywhere below the shell.
  static void go(BuildContext context, int tab) => context.findAncestorStateOfType<_HomeShellState>()?.go(tab);

  /// After a scan: back to the shell, on the Scan tab, showing the new result.
  static void showResults(BuildContext context) {
    final shell = shellKey.currentState;
    Navigator.of(context).popUntil((r) => r.isFirst);
    shell?.go(scan);
  }

  static final shellKey = GlobalKey<_HomeShellState>();

  @override
  State<HomeShell> createState() => _HomeShellState();
}

class _HomeShellState extends State<HomeShell> {
  late int _tab = widget.initialTab;

  @override
  void initState() {
    super.initState();
    if (_tab == HomeShell.routine) _loadQuestions();
  }

  void go(int tab) {
    setState(() => _tab = tab);
    if (tab == HomeShell.routine) _loadQuestions();
  }

  /// Every tab is built at once, so the routine asks for its questions when it is opened.
  void _loadQuestions() => unawaited(AppScope.read(context).loadSkinQuestions());

  @override
  Widget build(BuildContext context) {
    final pages = [
      HomeScreen(onOpenTab: go),
      ResultsTab(onOpenTab: go),
      const RoutineScreen(),
      const ProgressScreen(),
    ];
    return Scaffold(
      body: IndexedStack(index: _tab, children: pages),
      bottomNavigationBar: DecoratedBox(
        decoration: const BoxDecoration(border: Border(top: BorderSide(color: SkinColors.line))),
        child: NavigationBar(
          selectedIndex: _tab,
          onDestinationSelected: go,
          destinations: const [
            NavigationDestination(icon: Icon(Icons.home_outlined), selectedIcon: Icon(Icons.home), label: 'Home'),
            NavigationDestination(icon: Icon(Icons.center_focus_weak), selectedIcon: Icon(Icons.center_focus_strong), label: 'Scan'),
            NavigationDestination(icon: Icon(Icons.checklist), label: 'Routine'),
            NavigationDestination(icon: Icon(Icons.show_chart), label: 'Progress'),
          ],
        ),
      ),
    );
  }
}

/// Opens the camera full screen (no tab bar), as in the Camera design.
Future<void> openCamera(BuildContext context) =>
    Navigator.of(context).push(MaterialPageRoute<void>(fullscreenDialog: true, builder: (_) => const CameraScreen()));

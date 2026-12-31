import 'dart:async';

import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';

/// Lets the volume buttons take the photo, as in the phone's own camera app. The Android half
/// is MainActivity.kt: it catches the buttons before the phone changes the volume (Flutter's own
/// key events did not arrive on a Samsung phone). iOS has no such half: nothing happens there.
class VolumeShutter extends StatefulWidget {
  const VolumeShutter({super.key, required this.onPress, required this.child});
  final VoidCallback onPress;
  final Widget child;

  static const channel = MethodChannel('skin_analyser/volume');

  @override
  State<VolumeShutter> createState() => _VolumeShutterState();
}

class _VolumeShutterState extends State<VolumeShutter> {
  @override
  void initState() {
    super.initState();
    VolumeShutter.channel.setMethodCallHandler(_onCall);
    unawaited(_listen(true));
  }

  @override
  void dispose() {
    VolumeShutter.channel.setMethodCallHandler(null);
    unawaited(_listen(false));
    super.dispose();
  }

  Future<void> _listen(bool on) async {
    try {
      await VolumeShutter.channel.invokeMethod<void>('listen', on);
    } on MissingPluginException {
      // iOS and tests: the on-screen shutter still works.
    }
  }

  Future<void> _onCall(MethodCall call) async {
    // Not while the diary tags are open over the camera.
    if (call.method == 'press' && mounted && (ModalRoute.of(context)?.isCurrent ?? true)) widget.onPress();
  }

  @override
  Widget build(BuildContext context) => widget.child;
}

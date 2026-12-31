import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:skin_analyser/widgets/volume_shutter.dart';

void main() {
  testWidgets('a volume button takes a photo, only while the camera is on top', (t) async {
    var shots = 0;
    final listening = <Object?>[];
    final messenger = t.binding.defaultBinaryMessenger;
    messenger.setMockMethodCallHandler(VolumeShutter.channel, (c) async {
      listening.add(c.arguments);
      return null;
    });
    Future<void> press() => messenger.handlePlatformMessage(
        VolumeShutter.channel.name, const StandardMethodCodec().encodeMethodCall(const MethodCall('press')), (_) {});

    final nav = GlobalKey<NavigatorState>();
    await t.pumpWidget(MaterialApp(navigatorKey: nav, home: VolumeShutter(onPress: () => shots++, child: const SizedBox())));
    expect(listening, [true]);
    await press();
    expect(shots, 1);

    nav.currentState!.push(MaterialPageRoute<void>(builder: (_) => const SizedBox()));
    await t.pumpAndSettle();
    await press();
    expect(shots, 1, reason: 'another screen is on top');

    await t.pumpWidget(const SizedBox());
    expect(listening, [true, false], reason: 'the buttons change the volume again');
  });
}

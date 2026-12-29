import 'dart:io';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:skin_analyser/camera/photo_file.dart';

void main() {
  final messenger = TestWidgetsFlutterBinding.ensureInitialized().defaultBinaryMessenger;
  const channel = MethodChannel('skin_analyser/photos');
  late Directory dir;
  setUp(() => dir = Directory.systemTemp.createTempSync('photo_file_test'));
  tearDown(() => dir.deleteSync(recursive: true));

  test('the photo file is gone once it has been read, and Android is asked to clear copies', () async {
    final calls = <String>[];
    messenger.setMockMethodCallHandler(channel, (call) async {
      calls.add(call.method);
      return null;
    });
    addTearDown(() => messenger.setMockMethodCallHandler(channel, null));
    final f = File('${dir.path}/CAP1.jpg')..writeAsBytesSync([1, 2, 3]);
    expect(await readAndDeletePhoto(f.path), [1, 2, 3]);
    expect(f.existsSync(), isFalse);
    expect(calls, ['clear']);
  });

  test('without the native half the file still goes', () async {
    final f = File('${dir.path}/CAP2.jpg')..writeAsBytesSync([4]);
    expect(await readAndDeletePhoto(f.path), [4]);
    expect(f.existsSync(), isFalse);
  });

  test('a photo that cannot be read reports that error, not the clean-up', () async {
    await expectLater(readAndDeletePhoto('${dir.path}/missing.jpg'), throwsA(isA<FileSystemException>()));
  });
}

import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:skin_analyser/state/progress_photos.dart';

void main() {
  late Directory dir;
  setUp(() => dir = Directory.systemTemp.createTempSync('progress_photos'));
  tearDown(() => dir.deleteSync(recursive: true));
  Uint8List bytes(int v) => Uint8List.fromList([v]);

  test('one photo a day, the later scan wins, oldest first', () {
    final p = ProgressPhotos.inFolder(dir);
    p.save(bytes(1), DateTime(2026, 12, 2, 8));
    p.save(bytes(2), DateTime(2026, 12, 1, 8));
    p.save(bytes(3), DateTime(2026, 12, 2, 21));
    expect([for (final d in p.days) d.at], [DateTime(2026, 12, 1, 8), DateTime(2026, 12, 2, 21)]);
    expect(p.days.last.file.readAsBytesSync(), [3]);
    expect(dir.listSync().length, 2);
  });

  test('the photos are found again after a restart; other files are ignored', () {
    ProgressPhotos.inFolder(dir).save(bytes(1), DateTime(2026, 12, 1));
    File('${dir.path}/123.jpg.part').writeAsBytesSync([9]);
    expect(ProgressPhotos.inFolder(dir).days.single.at, DateTime(2026, 12, 1));
  });

  test('without a folder nothing is kept', () {
    final p = ProgressPhotos.none()..save(bytes(1), DateTime(2026, 12, 1));
    expect(p.supported, isFalse);
    expect(p.days, isEmpty);
    p.deleteAll();
  });
}

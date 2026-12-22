import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:skin_analyser/camera/frame_convert.dart';

void main() {
  test('yuv420 frame becomes a small upright JPEG', () {
    const w = 640, h = 480;
    final y = Uint8List(w * h)..fillRange(0, w * h, 200);
    final u = Uint8List(w * h ~/ 4)..fillRange(0, w * h ~/ 4, 128);
    final v = Uint8List(w * h ~/ 4)..fillRange(0, w * h ~/ 4, 128);
    final jpeg = frameToJpeg(FrameData(
      width: w,
      height: h,
      format: 'yuv420',
      planes: [y, u, v],
      rowStrides: [w, w ~/ 2, w ~/ 2],
      pixelStrides: [1, 1, 1],
      rotation: 270,
      targetLongSide: 320,
    ));
    final out = img.decodeJpg(jpeg)!;
    expect(out.width, 240, reason: 'rotated to portrait');
    expect(out.height, 320);
    final p = out.getPixel(10, 10);
    expect(p.r, closeTo(200, 6));
    expect(p.g, closeTo(200, 6));
  });

  test('bgra frame keeps colour order', () {
    const w = 8, h = 4;
    final px = Uint8List(w * h * 4);
    for (var i = 0; i < w * h; i++) {
      px.setAll(i * 4, [10, 20, 230, 255]); // b g r a
    }
    final out = img.decodeJpg(frameToJpeg(FrameData(
        width: w, height: h, format: 'bgra8888', planes: [px], rowStrides: [w * 4], pixelStrides: [4], rotation: 0, targetLongSide: 8)))!;
    expect(out.getPixel(2, 2).r, greaterThan(180));
    expect(out.getPixel(2, 2).b, lessThan(60));
  });

  test('photos are capped at 2000 px on the long side', () {
    final big = img.encodeJpg(img.Image(width: 3000, height: 4000));
    final out = img.decodeJpg(preparePhoto(big))!;
    expect(out.height, 2000);
    expect(out.width, 1500);
  });
}

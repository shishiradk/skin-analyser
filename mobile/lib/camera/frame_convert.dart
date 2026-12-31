// Camera preview frame -> small upright JPEG for POST /v2/precheck, and full photo ->
// JPEG of at most [maxPhotoSide] px for POST /v2/scans. Pure Dart so it can run in an isolate
// (compute) and be unit-tested without a phone.
import 'dart:typed_data';

import 'package:image/image.dart' as img;

/// Plain copy of a CameraImage, safe to send to an isolate.
class FrameData {
  FrameData({
    required this.width,
    required this.height,
    required this.format,
    required this.planes,
    required this.rowStrides,
    required this.pixelStrides,
    required this.rotation,
    this.targetLongSide = 480,
  });

  final int width;
  final int height;

  /// 'yuv420' (Android) or 'bgra8888' (iOS).
  final String format;
  final List<Uint8List> planes;
  final List<int> rowStrides;
  final List<int?> pixelStrides;

  /// Clockwise degrees to turn the sensor image upright (sensorOrientation).
  final int rotation;
  final int targetLongSide;
}

int _clamp(num v) => v < 0 ? 0 : (v > 255 ? 255 : v.toInt());

/// Downscales while converting (samples every `step` pixels), rotates upright, encodes JPEG.
Uint8List frameToJpeg(FrameData f) {
  final step = (f.width > f.height ? f.width : f.height) ~/ f.targetLongSide;
  final s = step < 1 ? 1 : step;
  final outW = f.width ~/ s, outH = f.height ~/ s;
  var image = img.Image(width: outW, height: outH);

  if (f.format == 'bgra8888') {
    final p = f.planes[0], stride = f.rowStrides[0];
    for (var y = 0; y < outH; y++) {
      for (var x = 0; x < outW; x++) {
        final i = y * s * stride + x * s * 4;
        image.setPixelRgb(x, y, p[i + 2], p[i + 1], p[i]);
      }
    }
  } else {
    final yp = f.planes[0], yStride = f.rowStrides[0];
    final hasUv = f.planes.length >= 3;
    final up = hasUv ? f.planes[1] : null, vp = hasUv ? f.planes[2] : null;
    final uvStride = hasUv ? f.rowStrides[1] : 0;
    final uvPixel = hasUv ? (f.pixelStrides[1] ?? 1) : 1;
    for (var y = 0; y < outH; y++) {
      final sy = y * s;
      for (var x = 0; x < outW; x++) {
        final sx = x * s;
        final yy = yp[sy * yStride + sx];
        if (!hasUv) {
          image.setPixelRgb(x, y, yy, yy, yy);
          continue;
        }
        final uvIndex = (sy >> 1) * uvStride + (sx >> 1) * uvPixel;
        final u = up![uvIndex] - 128, v = vp![uvIndex] - 128;
        image.setPixelRgb(x, y, _clamp(yy + 1.402 * v), _clamp(yy - 0.344136 * u - 0.714136 * v), _clamp(yy + 1.772 * u));
      }
    }
  }
  if (f.rotation % 360 != 0) image = img.copyRotate(image, angle: f.rotation % 360);
  return img.encodeJpg(image, quality: 80);
}

/// Long side of the photo sent for a scan. At 2000 a selfie's face is about 500 px;
/// this gives about 600, for more detail in small spots.
const maxPhotoSide = 2600;

/// Bakes EXIF orientation in so the face map lines up with what the phone shows.
Uint8List preparePhoto(Uint8List bytes, {int maxLongSide = maxPhotoSide}) {
  final decoded = img.decodeImage(bytes);
  if (decoded == null) return bytes;
  var image = img.bakeOrientation(decoded);
  final long = image.width > image.height ? image.width : image.height;
  if (long > maxLongSide) {
    image = image.width >= image.height
        ? img.copyResize(image, width: maxLongSide, interpolation: img.Interpolation.average)
        : img.copyResize(image, height: maxLongSide, interpolation: img.Interpolation.average);
  }
  return img.encodeJpg(image, quality: 90);
}

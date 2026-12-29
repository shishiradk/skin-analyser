import 'dart:io';

import 'package:flutter/services.dart';

const _channel = MethodChannel('skin_analyser/photos');

/// Reads a photo and removes it from the phone at once.
///
/// The camera and the gallery picker both hand a photo over as a temporary file in the app's own
/// folder (never the original in the gallery) and leave it there. The policy says photos are not
/// saved, so the file goes even when reading it fails.
Future<Uint8List> readAndDeletePhoto(String path) async {
  try {
    return await File(path).readAsBytes();
  } finally {
    await _discard(path);
  }
}

Future<void> _discard(String path) async {
  try {
    await File(path).delete();
  } on FileSystemException {
    // Already gone, or Android clears it below or when the app next opens.
  }
  try {
    // On Android the picker leaves a second, full-size copy next to the one it returns.
    await _channel.invokeMethod<void>('clear');
  } on PlatformException {
    return;
  } on MissingPluginException {
    return; // only Android has the native half
  }
}

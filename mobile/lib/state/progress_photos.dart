import 'dart:io';

import 'package:flutter/services.dart';

import '../camera/frame_convert.dart';

/// The size kept for before and after: enough for a full screen, about 0.1 to 0.2 MB each.
Uint8List progressPhotoSize(Uint8List jpeg) => preparePhoto(jpeg, maxLongSide: 960);

class DayPhoto {
  const DayPhoto(this.at, this.file);
  final DateTime at;
  final File file;
}

/// One photo a day for before and after. The files stay inside the app on this phone: not in the
/// gallery, not on the server, and in the Android folder that Google backup leaves out.
class ProgressPhotos {
  /// Nothing is kept, for platforms without the native half and for tests.
  ProgressPhotos.none() : _folder = null;

  ProgressPhotos.inFolder(Directory folder) : _folder = folder {
    _list();
  }

  static const _channel = MethodChannel('skin_analyser/photos');

  static Future<ProgressPhotos> open() async {
    try {
      final path = await _channel.invokeMethod<String>('folder');
      if (path != null) return ProgressPhotos.inFolder(Directory(path));
    } on PlatformException {
      return ProgressPhotos.none();
    } on MissingPluginException {
      return ProgressPhotos.none(); // only Android has the native half
    } on FileSystemException {
      return ProgressPhotos.none();
    }
    return ProgressPhotos.none();
  }

  final Directory? _folder;
  bool get supported => _folder != null;

  /// Oldest first, at most one a day.
  List<DayPhoto> days = const [];

  static bool _sameDay(DateTime a, DateTime b) => a.year == b.year && a.month == b.month && a.day == b.day;

  void _list() {
    final found = <DayPhoto>[];
    for (final f in _folder!.listSync().whereType<File>()) {
      final ms = int.tryParse(f.uri.pathSegments.last.replaceFirst('.jpg', ''));
      if (ms != null) found.add(DayPhoto(DateTime.fromMillisecondsSinceEpoch(ms), f));
    }
    days = found..sort((a, b) => a.at.compareTo(b.at));
  }

  /// Saves [jpeg] as the photo of that day; a later scan on the same day takes its place.
  void save(Uint8List jpeg, DateTime at) {
    final folder = _folder;
    if (folder == null) return;
    final path = '${folder.path}/${at.millisecondsSinceEpoch}.jpg';
    // Written under another name first, so a full disk never leaves half a photo in the list.
    final part = File('$path.part')..writeAsBytesSync(jpeg, flush: true);
    part.renameSync(path);
    for (final d in days) {
      if (_sameDay(d.at, at) && d.at != at) d.file.deleteSync();
    }
    _list();
  }

  void delete(DayPhoto photo) {
    if (photo.file.existsSync()) photo.file.deleteSync();
    _list();
  }

  void deleteAll() {
    final folder = _folder;
    if (folder == null) return;
    for (final f in folder.listSync()) {
      f.deleteSync(recursive: true);
    }
    _list();
  }
}

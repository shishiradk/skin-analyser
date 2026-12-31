import 'dart:convert';
import 'dart:io';

import 'package:skin_analyser/api/models.dart';

/// Fixtures were produced by the server's own code (serve/schema.normalise,
/// serve/recommend.check_ingredients, serve/progress.summarise), not written by hand.
Map<String, dynamic> fixture(String name) =>
    (jsonDecode(File('test/fixtures/$name.json').readAsStringSync()) as Map).cast<String, dynamic>();

ScanResult readyResult() {
  final poll = ScanPoll.fromJson(fixture('scan_ready'));
  return poll.result!;
}

/// The same photo read by a server whose skin reader grades breakouts, dark circles, redness and pores.
ScanResult gradedResult() => ScanPoll.fromJson(fixture('scan_reader')).result!;

ScanResult readyResultFrom(Map<String, dynamic> result) =>
    ScanResult.fromJson(result, scanId: '7b57dd6efe014484a1831faceac2e942');

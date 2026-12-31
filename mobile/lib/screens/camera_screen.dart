import 'dart:async';

import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:image_picker/image_picker.dart';
import 'package:material_ui/material_ui.dart';

import '../api/client.dart';
import '../api/models.dart';
import '../camera/frame_convert.dart';
import '../camera/photo_file.dart';
import '../state/app_state.dart';
import '../state/present.dart';
import '../theme/skin_theme.dart';
import '../widgets/common.dart';
import '../widgets/volume_shutter.dart';
import 'analysing_screen.dart';

/// Design: AppCamera. Live preview, face oval, one hint at a time from /v2/precheck,
/// status chips, shutter that fills in when every check is green.
class CameraScreen extends StatefulWidget {
  const CameraScreen({super.key});

  @override
  State<CameraScreen> createState() => _CameraScreenState();
}

/// Groups /v2/precheck hint ids (serve/quality.py guidance) into the four design chips.
class GuideChip {
  const GuideChip(this.okLabel, this.ids);
  final String okLabel;
  final Set<String> ids;
}

const guideChips = [
  GuideChip('Light good', {'light', 'dark', 'bright', 'tint'}),
  GuideChip('Face in oval', {'face', 'center'}),
  GuideChip('Head level', {'level', 'turn'}),
  GuideChip('Distance good', {'closer', 'back'}),
];

class _CameraScreenState extends State<CameraScreen> with WidgetsBindingObserver {
  List<CameraDescription> _cameras = [];
  CameraController? _controller;
  int _cameraIndex = 0;
  String? _cameraError;
  bool _taking = false;
  bool _torch = false;

  /// The camera was closed (or could not open) because the app left the foreground, so
  /// resume must reopen it.
  bool _closedInBackground = false;
  bool _inForeground = true;
  Future<void>? _closing;

  Precheck? _guide;
  String? _guideError;
  bool _precheckBusy = false;
  DateTime _lastPrecheck = DateTime.fromMillisecondsSinceEpoch(0);
  int _readyStreak = 0;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _initCameras();
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _controller?.dispose();
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState s) {
    if (s == AppLifecycleState.inactive) {
      _inForeground = false;
      final c = _controller; // null while still opening: _startCamera then closes it itself
      if (c == null || !c.value.isInitialized) return;
      _closedInBackground = true;
      setState(() {
        _controller = null;
        _guide = null;
        _readyStreak = 0;
      });
      _closing = c.dispose();
    } else if (s == AppLifecycleState.resumed) {
      _inForeground = true;
      if (!_closedInBackground) return;
      // Only when we closed it: the first permission dialog also pauses and resumes the app,
      // while the camera is still starting.
      _closedInBackground = false;
      unawaited(_startCamera(_cameraIndex));
    }
  }

  Future<void> _initCameras() async {
    try {
      _cameras = await availableCameras();
    } on CameraException catch (e) {
      if (mounted) setState(() => _cameraError = e.description ?? e.code);
      return;
    } catch (_) {
      if (mounted) setState(() => _cameraError = 'The camera is not available. You can upload a photo instead.');
      return;
    }
    if (!mounted) return;
    if (_cameras.isEmpty) {
      setState(() => _cameraError = 'No camera found on this device.');
      return;
    }
    final front = _cameras.indexWhere((c) => c.lensDirection == CameraLensDirection.front);
    await _startCamera(front < 0 ? 0 : front);
  }

  Future<void> _startCamera(int index) async {
    final old = _controller;
    _controller = null;
    await old?.dispose();
    await _closing;
    _closing = null;
    if (!mounted) return;
    final c = CameraController(
      _cameras[index],
      // Up to 4K: at 1080p a selfie's face is under 500 px; this gives small spots more pixels. This opens the camera directly, so the phone camera app's beauty mode is not used.
      ResolutionPreset.ultraHigh,
      enableAudio: false,
      imageFormatGroup: defaultTargetPlatform == TargetPlatform.iOS ? ImageFormatGroup.bgra8888 : ImageFormatGroup.yuv420,
    );
    try {
      await c.initialize();
      await c.startImageStream(_onFrame);
    } on CameraException catch (e) {
      if (!_inForeground && e.code != 'CameraAccessDenied') {
        // Android refuses the camera to a background app: try again on resume.
        _cameraIndex = index;
        _closedInBackground = true;
        _closing = c.dispose();
        return;
      }
      if (mounted) {
        setState(() => _cameraError =
            e.code == 'CameraAccessDenied' ? 'Camera access is off. Allow it in the phone settings, or upload a photo.' : (e.description ?? e.code));
      }
      return;
    }
    if (!mounted) {
      await c.dispose();
      return;
    }
    if (!_inForeground) {
      // The app left again while the camera was opening.
      _cameraIndex = index;
      _closedInBackground = true;
      _closing = c.dispose();
      return;
    }
    setState(() {
      _controller = c;
      _cameraIndex = index;
      _cameraError = null;
      _torch = false;
    });
  }

  /// About 1-2 prechecks a second, one request in flight at a time (API.md).
  void _onFrame(CameraImage frame) {
    if (_precheckBusy || _taking) return;
    final now = DateTime.now();
    if (now.difference(_lastPrecheck) < const Duration(milliseconds: 650)) return;
    _lastPrecheck = now;
    _precheckBusy = true;
    final cam = _cameras[_cameraIndex];
    final data = FrameData(
      width: frame.width,
      height: frame.height,
      format: frame.format.group == ImageFormatGroup.bgra8888 ? 'bgra8888' : 'yuv420',
      planes: [for (final p in frame.planes) Uint8List.fromList(p.bytes)],
      rowStrides: [for (final p in frame.planes) p.bytesPerRow],
      pixelStrides: [for (final p in frame.planes) p.bytesPerPixel],
      rotation: cam.sensorOrientation,
    );
    final longSide = frame.width > frame.height ? frame.width : frame.height;
    unawaited(_runPrecheck(data, longSide));
  }

  Future<void> _runPrecheck(FrameData data, int sourceLongSide) async {
    final state = AppScope.read(context);
    try {
      final jpeg = await compute(frameToJpeg, data);
      final g = await state.client.precheck(jpeg, sourceLongSide: sourceLongSide);
      if (!mounted) return;
      setState(() {
        _guide = g;
        _guideError = null;
        _readyStreak = g.ready ? _readyStreak + 1 : 0;
      });
      // "It can shoot for you": a few ready answers in a row, if the setting is on.
      if (state.autoShoot && _readyStreak >= 3 && !_taking) unawaited(_takePhoto());
    } on ApiException catch (e) {
      if (mounted) setState(() => _guideError = e.isBusy ? null : 'Live guide offline: ${e.friendly}');
    } catch (_) {
      if (mounted) setState(() => _guideError = 'Live guide offline');
    } finally {
      _precheckBusy = false;
    }
  }

  Future<void> _takePhoto() async {
    final c = _controller;
    if (c == null || !c.value.isInitialized || _taking) return;
    setState(() => _taking = true);
    try {
      if (c.value.isStreamingImages) await c.stopImageStream();
      final shot = await c.takePicture();
      final jpeg = await compute(preparePhoto, await readAndDeletePhoto(shot.path));
      if (!mounted) return;
      _goAnalyse(jpeg);
    } on CameraException catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text('Could not take the photo: ${e.description ?? e.code}')));
        setState(() => _taking = false);
        // Not if the app went to the background meanwhile: that camera is already closed.
        if (identical(_controller, c)) await c.startImageStream(_onFrame);
      }
    }
  }

  Future<void> _upload() async {
    final picked = await ImagePicker().pickImage(source: ImageSource.gallery, maxWidth: maxPhotoSide.toDouble(), maxHeight: maxPhotoSide.toDouble(), imageQuality: 92);
    if (picked == null) return;
    final jpeg = await compute(preparePhoto, await readAndDeletePhoto(picked.path));
    if (mounted) _goAnalyse(jpeg);
  }

  void _goAnalyse(Uint8List jpeg) {
    Navigator.of(context).pushReplacement(MaterialPageRoute<void>(builder: (_) => AnalysingScreen(photo: jpeg)));
  }

  Future<void> _toggleTorch() async {
    final c = _controller;
    if (c == null) return;
    try {
      await c.setFlashMode(_torch ? FlashMode.off : FlashMode.torch);
      setState(() => _torch = !_torch);
    } on CameraException {
      if (mounted) {
        ScaffoldMessenger.of(context)
            .showSnackBar(const SnackBar(content: Text('This camera has no light. Face a window or a lamp instead.')));
      }
    }
  }

  Future<void> _pickTags() async {
    final state = AppScope.read(context);
    final chosen = {...state.pendingTags};
    final result = await showModalBottomSheet<List<String>>(
      context: context,
      showDragHandle: true,
      builder: (ctx) => StatefulBuilder(
        builder: (ctx, set) => Padding(
          padding: const EdgeInsets.fromLTRB(20, 0, 20, 24),
          child: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, children: [
            const Text('Anything different this week?', style: SkinText.titleM),
            const SizedBox(height: 14),
            Wrap(spacing: 8, runSpacing: 8, children: [
              for (final t in SkinApiClient.diaryTags)
                ChoicePill(
                  label: tagLabel(t),
                  selected: chosen.contains(t),
                  onTap: () => set(() => chosen.contains(t) ? chosen.remove(t) : chosen.add(t)),
                ),
            ]),
            const SizedBox(height: 16),
            FilledButton(onPressed: () => Navigator.of(ctx).pop(chosen.toList()), child: const Text('Done')),
          ]),
        ),
      ),
    );
    if (result != null) state.setPendingTags([for (final t in SkinApiClient.diaryTags) if (result.contains(t)) t]);
  }

  @override
  Widget build(BuildContext context) {
    final state = AppScope.of(context);
    final c = _controller;
    final ready = _guide?.ready ?? false;
    final failing = _guide?.ids.toSet() ?? <String>{};
    final hint = _cameraError ?? _guideError ?? (_guide == null ? 'Fit your face in the oval' : (ready ? 'Hold still' : _guide!.hint));
    final status = state.history.isEmpty ? 'First scan · even light, face the camera' : 'Weekly scan · same spot as last time';

    return Scaffold(
      backgroundColor: const Color(0xFF1E2D28),
      body: VolumeShutter(
        onPress: () => unawaited(_takePhoto()),
        child: Stack(fit: StackFit.expand, children: [
        if (c != null && c.value.isInitialized)
          FittedBox(
            fit: BoxFit.cover,
            child: SizedBox(
              width: c.value.previewSize?.height ?? 1,
              height: c.value.previewSize?.width ?? 1,
              child: CameraPreview(c),
            ),
          )
        else
          Container(color: const Color(0xFF2A3B35)),
        const _OvalMask(),
        SafeArea(
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 8),
            child: Column(children: [
              Row(children: [
                CircleIconButton(icon: Icons.close, label: 'Close camera', dark: true, onPressed: () => Navigator.of(context).pop()),
                Expanded(
                  child: Text(status,
                      textAlign: TextAlign.center, style: SkinText.caption.copyWith(fontSize: 14, color: SkinColors.nightTextSoft)),
                ),
                CircleIconButton(
                  icon: _torch ? Icons.flash_on : Icons.flash_off,
                  label: _torch ? 'Turn off light' : 'Turn on light',
                  dark: true,
                  onPressed: _toggleTorch,
                ),
              ]),
              const SizedBox(height: 16),
              if (hint != null)
                Semantics(
                  liveRegion: true,
                  child: Container(
                    padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 12),
                    decoration: BoxDecoration(color: SkinColors.surface, borderRadius: BorderRadius.circular(SkinRadius.chip)),
                    child: Text(hint, textAlign: TextAlign.center, style: SkinText.label.copyWith(fontSize: 17)),
                  ),
                ),
              const Spacer(),
              if (_guide != null)
                Wrap(spacing: 8, runSpacing: 8, alignment: WrapAlignment.center, children: [
                  for (final g in guideChips) _GuideChipView(chip: g, failing: failing, hints: _guide!),
                ]),
              const SizedBox(height: 16),
              Text(
                '${state.autoShoot ? 'It takes the photo when every check is green.' : 'Take the photo when every check is green.'}'
                ' Uploading? Use a photo with beauty and filters off.',
                textAlign: TextAlign.center,
                style: SkinText.caption.copyWith(color: SkinColors.nightTextSoft),
              ),
              TextButton(
                onPressed: _pickTags,
                style: TextButton.styleFrom(foregroundColor: SkinColors.mint, minimumSize: const Size(44, 44)),
                child: Text(state.pendingTags.isEmpty ? 'Add diary tags' : 'Diary tags (${state.pendingTags.length})'),
              ),
              Row(mainAxisAlignment: MainAxisAlignment.spaceAround, children: [
                TextButton(
                  onPressed: _taking ? null : _upload,
                  style: TextButton.styleFrom(foregroundColor: SkinColors.nightText, minimumSize: const Size(72, 44)),
                  child: const Text('Upload'),
                ),
                _Shutter(ready: ready, busy: _taking, onTap: c == null ? null : _takePhoto),
                SizedBox(
                  width: 72,
                  height: 44,
                  child: IconButton(
                    tooltip: 'Switch camera',
                    color: SkinColors.nightText,
                    onPressed: _cameras.length < 2 || _taking ? null : () => _startCamera((_cameraIndex + 1) % _cameras.length),
                    icon: const Icon(Icons.cameraswitch_outlined, size: 26),
                  ),
                ),
              ]),
              const SizedBox(height: 16),
            ]),
          ),
        ),
      ]),
      ),
    );
  }
}

class _GuideChipView extends StatelessWidget {
  const _GuideChipView({required this.chip, required this.failing, required this.hints});
  final GuideChip chip;
  final Set<String> failing;
  final Precheck hints;

  @override
  Widget build(BuildContext context) {
    final badIndex = hints.ids.indexWhere(chip.ids.contains);
    final bad = badIndex >= 0;
    final label = bad && badIndex < hints.hints.length ? _short(hints.ids[badIndex]) : chip.okLabel;
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 7),
      decoration: BoxDecoration(color: bad ? SkinColors.alertBg : SkinColors.night, borderRadius: BorderRadius.circular(SkinRadius.chip)),
      child: Text(label,
          style: SkinText.chip.copyWith(fontSize: 13, color: bad ? SkinColors.alertInk : SkinColors.mint, fontWeight: bad ? FontWeight.w600 : FontWeight.w400)),
    );
  }

  static String _short(String id) => switch (id) {
        'light' || 'dark' => 'Too dark',
        'bright' => 'Too bright',
        'tint' => 'Tinted light',
        'face' => 'No face yet',
        'center' => 'Not centred',
        'level' => 'Head tilted',
        'turn' => 'Head turned',
        'closer' => 'Too far',
        'back' => 'Too close',
        _ => id,
      };
}

class _Shutter extends StatelessWidget {
  const _Shutter({required this.ready, required this.busy, this.onTap});
  final bool ready;
  final bool busy;
  final VoidCallback? onTap;

  @override
  Widget build(BuildContext context) => Semantics(
        button: true,
        label: 'Take photo',
        child: GestureDetector(
          onTap: busy ? null : onTap,
          child: Container(
            width: 84,
            height: 84,
            decoration: BoxDecoration(shape: BoxShape.circle, border: Border.all(color: SkinColors.mint, width: 4)),
            alignment: Alignment.center,
            child: busy
                ? const CircularProgressIndicator(color: SkinColors.mint)
                : AnimatedContainer(
                    duration: const Duration(milliseconds: 200),
                    width: 64,
                    height: 64,
                    decoration: BoxDecoration(
                      shape: BoxShape.circle,
                      color: ready ? SkinColors.mint : SkinColors.nightText.withValues(alpha: 0.55),
                    ),
                  ),
          ),
        ),
      );
}

/// Dark veil with an oval cut-out and a mint outline.
class _OvalMask extends StatelessWidget {
  const _OvalMask();
  @override
  Widget build(BuildContext context) => IgnorePointer(child: CustomPaint(painter: _OvalPainter()));
}

class _OvalPainter extends CustomPainter {
  @override
  void paint(Canvas canvas, Size size) {
    final oval = Rect.fromCenter(center: Offset(size.width / 2, size.height * 0.44), width: size.width * 0.667, height: size.width * 0.9);
    final veil = Path()
      ..fillType = PathFillType.evenOdd
      ..addRect(Offset.zero & size)
      ..addOval(oval);
    canvas.drawPath(veil, Paint()..color = SkinColors.night.withValues(alpha: 0.62));
    canvas.drawOval(oval, Paint()
      ..color = SkinColors.mint
      ..style = PaintingStyle.stroke
      ..strokeWidth = 4);
  }

  @override
  bool shouldRepaint(covariant CustomPainter oldDelegate) => false;
}

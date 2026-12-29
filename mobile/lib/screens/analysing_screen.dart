import 'dart:async';
import 'dart:typed_data';

import 'package:material_ui/material_ui.dart';

import '../api/client.dart';
import '../api/models.dart';
import '../state/app_state.dart';
import '../theme/skin_theme.dart';
import '../widgets/common.dart';
import 'camera_screen.dart';
import 'home_shell.dart';

/// Design: AppAnalysing. Uploads once, polls the same scan id, shows the queue position
/// ("3 ahead of you, ~15 s") and a staged list of what is being read.
class AnalysingScreen extends StatefulWidget {
  const AnalysingScreen({super.key, required this.photo, this.pollEvery = const Duration(milliseconds: 1500)});
  final Uint8List photo;
  final Duration pollEvery;

  @override
  State<AnalysingScreen> createState() => _AnalysingScreenState();
}

const analysisSteps = [
  'Photo quality checked',
  'Face found and lined up',
  'Acne and skin type',
  'Lines and oily areas',
  'Visible age and skin tone',
  'Building your routine',
];

class _AnalysingScreenState extends State<AnalysingScreen> {
  QueueInfo? _queue;
  String? _error;
  String? _requestId;
  bool _canRetry = false;
  bool _busyRetried = false;
  int _stage = 0;
  DateTime? _runningSince;
  Timer? _ticker;
  StreamSubscription<ScanPoll>? _sub;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) => _start());
    // The server has no per-stage progress, so stages advance on time while it runs
    // (about 8 s per scan) and all tick when the result arrives.
    _ticker = Timer.periodic(const Duration(milliseconds: 1200), (_) {
      if (_runningSince == null || _stage >= analysisSteps.length - 1) return;
      setState(() => _stage++);
    });
  }

  @override
  void dispose() {
    _ticker?.cancel();
    _sub?.cancel();
    super.dispose();
  }

  Future<void> _start() async {
    final state = AppScope.read(context);
    setState(() {
      _error = null;
      _canRetry = false;
      _stage = 0;
    });
    try {
      final submitted = await state.client.submitScan(widget.photo, subjectId: state.scanSubjectId, tags: state.pendingTags);
      if (submitted.historyOff) {
        // no copy was saved there, so Settings must not keep saying there is one
        await state.setHistoryChoice(keepHistory: state.keepHistory, backupOnServer: false);
      }
      if (!mounted) return;
      setState(() => _queue = submitted.queue);
      _sub = state.client.watchScan(submitted.scanId, every: widget.pollEvery).listen(
        (p) async {
          if (!mounted) return;
          if (p.status == ScanStatus.pending) {
            setState(() {
              _queue = p.queue;
              if ((p.queue?.running ?? false) || (p.queue?.ahead ?? 1) == 0) _runningSince ??= DateTime.now();
            });
          } else if (p.status == ScanStatus.ready && p.result != null) {
            setState(() => _stage = analysisSteps.length);
            await state.recordResult(p.result!, photo: widget.photo);
            if (mounted) HomeShell.showResults(context);
          } else {
            setState(() => _error = "Couldn't analyse this photo. Please try again with a new one.");
          }
        },
        onError: (Object e) {
          if (!mounted) return;
          setState(() {
            _error = e is ApiException ? e.friendly : 'Something went wrong.';
            _requestId = e is ApiException ? e.requestId : null;
          });
        },
      );
    } on ApiException catch (e) {
      if (!mounted) return;
      if (e.isBusy) {
        // 429 on submit: wait Retry-After, then try once more (API.md: "retry once").
        setState(() => _error = 'The server is busy. Trying again in ${e.retryAfter?.inSeconds ?? 5} s.');
        await Future<void>.delayed(e.retryAfter ?? const Duration(seconds: 5));
        if (mounted && !_busyRetried) {
          _busyRetried = true;
          return _start();
        }
        if (mounted) setState(() => _canRetry = true);
        return;
      }
      setState(() {
        _error = e.friendly;
        _requestId = e.requestId;
        _canRetry = !e.isAuth && e.statusCode != 400 && e.statusCode != 413;
      });
    }
  }

  String _queueText() {
    final q = _queue;
    if (q == null) return 'Uploading your photo…';
    if (q.running || q.ahead == 0) return 'About 8 seconds. Your photo is deleted when this ends.';
    final eta = q.etaSeconds == null ? '' : ', about ${q.etaSeconds!.round()} s';
    return '${q.ahead} ahead of you$eta. Keep this screen open.';
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: SafeArea(
        child: Padding(
          padding: const EdgeInsets.fromLTRB(24, 48, 24, 24),
          child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
            Center(
              child: SizedBox(
                width: 180,
                height: 180,
                child: Stack(alignment: Alignment.center, children: [
                  Container(decoration: const BoxDecoration(shape: BoxShape.circle, color: SkinColors.primarySoft)),
                  // the photo just taken, so it is clear which one is being read
                  ClipOval(
                    child: Image.memory(widget.photo,
                        width: 164,
                        height: 164,
                        fit: BoxFit.cover,
                        gaplessPlayback: true,
                        semanticLabel: 'Your photo',
                        errorBuilder: (_, _, _) => const Center(child: FaceIllustration(size: 110))),
                  ),
                  if (_error == null)
                    const SizedBox.expand(child: CircularProgressIndicator(strokeWidth: 4, color: SkinColors.primary)),
                ]),
              ),
            ),
            const SizedBox(height: 32),
            Text(_error == null ? 'Reading your skin' : 'Scan stopped', textAlign: TextAlign.center, style: SkinText.titleL.copyWith(fontSize: 26)),
            const SizedBox(height: 8),
            Semantics(
              liveRegion: true,
              child: Text(_error ?? _queueText(), textAlign: TextAlign.center, style: SkinText.body),
            ),
            if (_requestId != null)
              Padding(
                padding: const EdgeInsets.only(top: 6),
                child: SelectableText('Request ID: $_requestId', textAlign: TextAlign.center, style: SkinText.caption),
              ),
            const SizedBox(height: 28),
            if (_error == null)
              for (var i = 0; i < analysisSteps.length; i++) _StepRow(label: analysisSteps[i], state: i < _stage ? 2 : (i == _stage ? 1 : 0)),
            const Spacer(),
            if (_error != null) ...[
              if (_canRetry) FilledButton(onPressed: _start, child: const Text('Try again')),
              const SizedBox(height: 8),
              OutlinedButton(
                style: OutlinedButton.styleFrom(minimumSize: const Size.fromHeight(48)),
                onPressed: () => Navigator.of(context)
                    .pushReplacement(MaterialPageRoute<void>(fullscreenDialog: true, builder: (_) => const CameraScreen())),
                child: const Text('Take a new photo'),
              ),
            ],
          ]),
        ),
      ),
    );
  }
}

class _StepRow extends StatelessWidget {
  const _StepRow({required this.label, required this.state});
  final String label;

  /// 0 to do, 1 now, 2 done
  final int state;

  @override
  Widget build(BuildContext context) {
    final Widget dot = switch (state) {
      2 => Container(
          width: 28,
          height: 28,
          decoration: const BoxDecoration(shape: BoxShape.circle, color: SkinColors.primary),
          child: const Icon(Icons.check, size: 16, color: Colors.white),
        ),
      1 => Container(
          width: 28,
          height: 28,
          decoration: BoxDecoration(shape: BoxShape.circle, border: Border.all(color: SkinColors.primary, width: 3)),
          alignment: Alignment.center,
          child: Container(width: 10, height: 10, decoration: const BoxDecoration(shape: BoxShape.circle, color: SkinColors.primary)),
        ),
      _ => Container(
          width: 28,
          height: 28,
          decoration: BoxDecoration(shape: BoxShape.circle, border: Border.all(color: const Color(0xFFBFC7C3), width: 2)),
        ),
    };
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 8, horizontal: 4),
      child: Row(children: [
        dot,
        const SizedBox(width: 14),
        Expanded(
          child: Text(label,
              style: SkinText.bodyL.copyWith(
                fontSize: 16,
                color: state == 0 ? SkinColors.inkMuted : SkinColors.ink,
                fontWeight: state == 1 ? FontWeight.w600 : FontWeight.w400,
              )),
        ),
      ]),
    );
  }
}

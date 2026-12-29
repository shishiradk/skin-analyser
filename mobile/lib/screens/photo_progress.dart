import 'package:intl/intl.dart' show DateFormat;
import 'package:material_ui/material_ui.dart';

import '../state/app_state.dart';
import '../state/progress_photos.dart';
import '../theme/skin_theme.dart';
import '../widgets/common.dart';

/// "1 Dec", with the year only when it is not the current one.
String photoDate(DateTime at) => DateFormat(at.year == DateTime.now().year ? 'd MMM' : 'd MMM y').format(at);

Widget _photo(DayPhoto p, {double? decodeWidth, required BuildContext context}) => Image.file(
      p.file,
      fit: BoxFit.cover,
      width: double.infinity,
      height: double.infinity,
      gaplessPlayback: true,
      cacheWidth: decodeWidth == null ? null : (decodeWidth * MediaQuery.devicePixelRatioOf(context)).round(),
      semanticLabel: 'Your photo from ${photoDate(p.at)}',
      errorBuilder: (_, _, _) => const Center(child: FaceIllustration()),
    );

/// Before and after on the Progress page: an earlier day on the left, the latest on the right,
/// and every other day in a strip to pick from.
class PhotoProgressCard extends StatefulWidget {
  const PhotoProgressCard({super.key});

  @override
  State<PhotoProgressCard> createState() => _PhotoProgressCardState();
}

class _PhotoProgressCardState extends State<PhotoProgressCard> {
  DateTime? _picked;

  @override
  Widget build(BuildContext context) {
    final days = AppScope.of(context).photos.days;
    final latest = days.lastOrNull;
    final earlier = days.isEmpty ? days : days.sublist(0, days.length - 1);
    final before = earlier.where((d) => d.at == _picked).firstOrNull ?? earlier.firstOrNull;

    void open() => Navigator.of(context)
        .push(MaterialPageRoute<void>(builder: (_) => PhotoCompareScreen(before: before, after: latest!)));

    return SkinCard(
      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        const Text('Your photos', style: SkinText.titleM),
        const SizedBox(height: 6),
        Text(
          latest == null
              ? 'Your next clear scan starts your before and after.'
              : before == null
                  ? 'Scan on another day to compare.'
                  : 'Tap to compare.',
          style: SkinText.body.copyWith(fontSize: 14),
        ),
        if (latest != null) ...[
          const SizedBox(height: 12),
          Row(children: [
            for (final p in [?before, latest]) ...[
              if (p == latest && before != null) const SizedBox(width: 10),
              Expanded(
                child: Column(children: [
                  Material(
                    color: SkinColors.surfaceMuted,
                    borderRadius: BorderRadius.circular(SkinRadius.m),
                    clipBehavior: Clip.antiAlias,
                    child: InkWell(
                      onTap: open,
                      child: SizedBox(height: before == null ? 240 : 190, child: _photo(p, decodeWidth: 200, context: context)),
                    ),
                  ),
                  const SizedBox(height: 6),
                  Text(photoDate(p.at), style: SkinText.label.copyWith(fontSize: 14)),
                ]),
              ),
            ],
          ]),
        ],
        if (earlier.length > 1) ...[
          const SizedBox(height: 12),
          SizedBox(
            height: 84,
            child: ListView.separated(
              scrollDirection: Axis.horizontal,
              itemCount: earlier.length,
              separatorBuilder: (_, _) => const SizedBox(width: 8),
              itemBuilder: (context, i) {
                final p = earlier[i];
                final selected = p.at == before!.at;
                return Semantics(
                  button: true,
                  selected: selected,
                  child: GestureDetector(
                    onTap: () => setState(() => _picked = p.at),
                    child: Column(children: [
                      Container(
                        width: 56,
                        height: 62,
                        clipBehavior: Clip.antiAlias,
                        foregroundDecoration: BoxDecoration(
                          borderRadius: BorderRadius.circular(SkinRadius.s),
                          border: Border.all(color: selected ? SkinColors.primary : SkinColors.line, width: selected ? 2.5 : 1),
                        ),
                        decoration: BoxDecoration(color: SkinColors.surfaceMuted, borderRadius: BorderRadius.circular(SkinRadius.s)),
                        child: _photo(p, decodeWidth: 56, context: context),
                      ),
                      const SizedBox(height: 2),
                      Text(DateFormat('d MMM').format(p.at), style: SkinText.caption.copyWith(fontSize: 12)),
                    ]),
                  ),
                );
              },
            ),
          ),
        ],
      ]),
    );
  }
}

/// One photo full size, or two with a line to drag between them.
class PhotoCompareScreen extends StatefulWidget {
  const PhotoCompareScreen({super.key, this.before, required this.after});
  final DayPhoto? before;
  final DayPhoto after;

  @override
  State<PhotoCompareScreen> createState() => _PhotoCompareScreenState();
}

class _PhotoCompareScreenState extends State<PhotoCompareScreen> {
  double _split = 0.5;

  Future<void> _delete(DayPhoto p) async {
    final s = AppScope.read(context);
    final ok = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: Text('Delete the photo from ${photoDate(p.at)}?'),
        content: const Text('Your scores stay. The photo cannot be brought back.'),
        actions: [
          TextButton(onPressed: () => Navigator.of(ctx).pop(false), child: const Text('Cancel')),
          TextButton(
            style: TextButton.styleFrom(foregroundColor: SkinColors.alert),
            onPressed: () => Navigator.of(ctx).pop(true),
            child: const Text('Delete'),
          ),
        ],
      ),
    );
    if (ok != true || !mounted) return;
    s.deletePhoto(p);
    Navigator.of(context).pop();
  }

  @override
  Widget build(BuildContext context) {
    final before = widget.before, after = widget.after;
    return Scaffold(
      body: SafeArea(
        child: ListView(padding: const EdgeInsets.fromLTRB(20, 12, 20, 24), children: [
          BackHeader(title: before == null ? 'Your photo' : 'Before and after'),
          const SizedBox(height: 12),
          ClipRRect(
            borderRadius: BorderRadius.circular(SkinRadius.l),
            child: AspectRatio(
              aspectRatio: 3 / 4,
              child: LayoutBuilder(builder: (context, box) {
                final w = box.maxWidth;
                if (before == null) return _photo(after, context: context);
                void moveTo(double x) => setState(() => _split = (x / w).clamp(0.0, 1.0));
                return Semantics(
                  slider: true,
                  label: 'Drag to compare ${photoDate(before.at)} with ${photoDate(after.at)}',
                  value: '${(_split * 100).round()}%',
                  increasedValue: '${((_split + 0.1).clamp(0, 1) * 100).round()}%',
                  decreasedValue: '${((_split - 0.1).clamp(0, 1) * 100).round()}%',
                  onIncrease: () => moveTo((_split + 0.1) * w),
                  onDecrease: () => moveTo((_split - 0.1) * w),
                  child: GestureDetector(
                    behavior: HitTestBehavior.opaque,
                    onTapDown: (d) => moveTo(d.localPosition.dx),
                    onHorizontalDragUpdate: (d) => moveTo(d.localPosition.dx),
                    child: Stack(fit: StackFit.expand, children: [
                      _photo(after, context: context),
                      ClipRect(clipper: _LeftPart(_split), child: _photo(before, context: context)),
                      Positioned(left: w * _split - 1.5, top: 0, bottom: 0, width: 3, child: const ColoredBox(color: SkinColors.surface)),
                      Positioned(
                        left: (w * _split - 20).clamp(0.0, w - 40),
                        top: box.maxHeight / 2 - 20,
                        child: Container(
                          width: 40,
                          height: 40,
                          decoration: const BoxDecoration(color: SkinColors.surface, shape: BoxShape.circle),
                          child: const Icon(Icons.swap_horiz, color: SkinColors.primary),
                        ),
                      ),
                    ]),
                  ),
                );
              }),
            ),
          ),
          const SizedBox(height: 10),
          Row(mainAxisAlignment: MainAxisAlignment.spaceBetween, children: [
            if (before != null) Text(photoDate(before.at), style: SkinText.label),
            Text(photoDate(after.at), style: SkinText.label),
          ]),
          const SizedBox(height: 14),
          for (final p in [?before, after])
            TextButton(
              style: TextButton.styleFrom(foregroundColor: SkinColors.alert, minimumSize: const Size.fromHeight(44)),
              onPressed: () => _delete(p),
              child: Text('Delete the photo from ${photoDate(p.at)}'),
            ),
        ]),
      ),
    );
  }
}

class _LeftPart extends CustomClipper<Rect> {
  const _LeftPart(this.share);
  final double share;

  @override
  Rect getClip(Size size) => Rect.fromLTWH(0, 0, size.width * share, size.height);

  @override
  bool shouldReclip(_LeftPart old) => old.share != share;
}

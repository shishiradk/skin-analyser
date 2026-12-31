import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:skin_analyser/widgets/tone_line.dart';

void main() {
  test('names follow the server bands', () {
    String name(double v) => ToneLine.bands[ToneLine.bandOf(v)].$1;
    expect([60.0, 55.0, 36.7, 28.0, 27.3, 10.0, -30.0, -80.0].map(name),
        ['Very light', 'Light', 'Intermediate', 'Tan', 'Tan', 'Brown', 'Dark', 'Dark']);
  });

  test('the mark moves from light to dark and stays on the line', () {
    final p = [90.0, 60.0, 45.0, 36.7, 27.3, 0.0, -40.0, -90.0].map(ToneLine.position).toList();
    for (var i = 1; i < p.length; i++) {
      expect(p[i], greaterThan(p[i - 1]));
    }
    expect(p.first, 0);
    expect(p.last, 1);
  });

  testWidgets('shows the line, its ends and what the word means', (t) async {
    await t.pumpWidget(const MaterialApp(home: Scaffold(body: SizedBox(width: 320, child: ToneLine(ita: 36.7)))));
    expect(find.text('Very light'), findsOneWidget);
    expect(find.text('Dark'), findsOneWidget);
    expect(find.textContaining('Intermediate means between light and tan.'), findsOneWidget);
    final x = t.getCenter(find.byKey(const Key('tone-mark'))).dx;
    expect(x, inInclusiveRange(320 * 2 / 6, 320 * 3 / 6), reason: 'inside the third of six groups');
  });
}

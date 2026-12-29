import 'package:material_ui/material_ui.dart';

import '../state/app_state.dart';
import '../theme/skin_theme.dart';
import '../widgets/common.dart';

/// Everything the result pages used to explain, in one place. Accepted once, before the camera
/// can open, and readable later from Settings.
///
/// The privacy facts come from docs/STORE-READINESS.md section 1 and the accuracy figures from the
/// server's model cards. Raise [AppState.policyVersion] when a change here needs a new "yes".
class PolicyScreen extends StatelessWidget {
  const PolicyScreen({super.key, this.onAccept});

  /// Set on the first run only; without it this is a page to read, with a way back.
  final VoidCallback? onAccept;

  static const sections = <(String, List<String>)>[
    (
      'What this app is',
      [
        'It estimates how your skin looks from one photo. It is a research demo, not a medical device. It does not diagnose, and it is not medical advice.',
        'It is not made for children.',
      ]
    ),
    (
      'Your photo',
      [
        'Your photo is sent to our server to be read, then deleted. While the camera is open, small preview images are also sent so the app can guide you.',
        'Photos are never saved, never used for training, and never matched to a person.',
      ]
    ),
    (
      'Your scores',
      [
        'Scores stay on this phone. If Google backup is on, your phone may include them in it.',
        'The server holds each result for up to 30 minutes. It keeps a longer copy, for up to a year, only if you turn that on.',
        'An ingredient list you paste is also sent to the server to be checked.',
        'The server log notes the time and your IP address, never your photo or scores.',
        'You can delete your data any time in Settings.',
      ]
    ),
    (
      'How far to trust a result',
      [
        'Light, make-up and the camera all change a result. Compare scans taken in the same light.',
        'Breakouts: the exact grade was right for about 85 of 100 test photos. About one in three severe cases was graded too low.',
        'Skin type: right for about 9 of 10 test photos, but those were not phone selfies. There is no "combination" type.',
        'Lines: your photo compared with a set of 1,000 others. It is not a medical grade.',
        'Perceived age: about 4 years off on average, and more after 40. In our tests it was least accurate on Black faces.',
        'T-zone: the area where skin tends to be oily. It does not measure oil.',
        'Skin tone: the colour in this photo, not a score.',
        'Beta checks, such as dark circles: not yet compared with people\'s own ratings. Shadow can look like darkness. They never change your routine.',
      ]
    ),
    (
      'Your routine',
      [
        'The routine is general skincare information. Try anything new on a small area for a few days first.',
        'Do not use retinoids (adapalene, retinol) if you are pregnant, trying to conceive or breastfeeding.',
      ]
    ),
    (
      'When to see a doctor',
      [
        'See a dermatologist for painful lumps, scarring, or anything that spreads, changes fast or does not go away. Do this even if the app says your skin is fine.',
      ]
    ),
  ];

  @override
  Widget build(BuildContext context) {
    final accept = onAccept;
    return Scaffold(
      body: SafeArea(
        child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
          Expanded(
            child: ListView(padding: const EdgeInsets.fromLTRB(20, 12, 20, 24), children: [
              if (accept == null)
                const BackHeader(title: 'Policy')
              else ...[
                const SizedBox(height: 12),
                Text('Before you start', style: SkinText.titleL.copyWith(fontSize: 27)),
                const SizedBox(height: 6),
                const Text('You only need to accept this once.', style: SkinText.body),
              ],
              for (final (title, lines) in sections) ...[
                const SizedBox(height: 20),
                Semantics(header: true, child: Text(title, style: SkinText.label.copyWith(fontSize: 17))),
                for (final line in lines)
                  Padding(
                    padding: const EdgeInsets.only(top: 8),
                    child: Text(line, style: SkinText.body.copyWith(color: SkinColors.inkSoft)),
                  ),
              ],
            ]),
          ),
          if (accept != null)
            Container(
              padding: const EdgeInsets.fromLTRB(20, 12, 20, 16),
              decoration: const BoxDecoration(border: Border(top: BorderSide(color: SkinColors.line))),
              child: FilledButton(onPressed: accept, child: const Text('Accept and continue')),
            ),
        ]),
      ),
    );
  }
}

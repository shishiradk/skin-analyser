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
        'Your photo is sent to our server to be read, and deleted there straight after. While the camera is open, small preview images are also sent so the app can guide you.',
        'The server never keeps photos, never uses them for training and never matches them to a person.',
        'The app keeps one photo a day on this phone, so you can see before and after. It is not in your gallery or in Google backup.',
      ]
    ),
    (
      'Your scores',
      [
        'Your scores and scan tags are saved on this phone, and also on our server for up to a year. There they are under a random ID, without your name or photo.',
        'If you answer the skin type questions, your answers stay on this phone. They are sent to the server to build your routine and check products, and are not saved there.',
        'If Google backup is on, it may include the scores and answers on this phone.',
        'The server also holds each result, with any answers sent, for up to 30 minutes so the app can fetch it.',
        'An ingredient list you paste is also sent to the server to be checked.',
        'The server log notes the time and your IP address, never your photo or scores.',
      ]
    ),
    (
      'Your choice',
      [
        'In Settings you can keep your scores only on this phone. That also deletes them from our server.',
        'You can also stop keeping photos, or delete all your data, any time.',
      ]
    ),
    (
      'How far to trust a result',
      [
        'Light, make-up and the camera all change a result. Compare scans taken in the same light.',
        'Small changes between scans are not counted. Where we draw that line is our own estimate for now.',
        'Breakouts: one or two small pimples are easy to miss, and some severe cases are graded too low. It is not a doctor\'s grade.',
        'Lines: your photo compared with a set of 1,000 others. It is not a medical grade.',
        'Perceived age: about 4 years off on average, and more after 40. In our tests it was least accurate on Black faces.',
        'T-zone: the area where skin tends to be oily. It does not measure oil.',
        'Skin tone: the colour in this photo, not a score.',
        'Beta checks, such as dark circles, redness and pores: tested on few photos so far, none of them from this app. Shadow can look like darkness. They never change your routine.',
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

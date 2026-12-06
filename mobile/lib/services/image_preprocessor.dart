import 'dart:typed_data';

import 'package:image/image.dart' as img;

/// Preprocesses raw image bytes into [1, 224, 224, 3] Float32 in [0.0, 255.0],
/// matching MobileNetV3Small(include_preprocessing=True) in ml/02_train_baseline.py.
class ImagePreprocessor {
  static const int inputWidth = 224;
  static const int inputHeight = 224;
  static const int channels = 3;

  static List<List<List<List<double>>>> preprocessBytes(Uint8List imageBytes) {
    final decoded = img.decodeImage(imageBytes);
    if (decoded == null) {
      throw const FormatException('Unable to decode image bytes');
    }

    final resized = img.copyResize(
      decoded,
      width: inputWidth,
      height: inputHeight,
      interpolation: img.Interpolation.linear,
    );

    final rows = List<List<List<double>>>.generate(inputHeight, (y) {
      return List<List<double>>.generate(inputWidth, (x) {
        final pixel = resized.getPixel(x, y);
        return <double>[
          pixel.r.toDouble(),
          pixel.g.toDouble(),
          pixel.b.toDouble(),
        ];
      }, growable: false);
    }, growable: false);

    return <List<List<List<double>>>>[rows];
  }
}

import 'dart:typed_data';

import 'package:ecosort_mobile/services/image_preprocessor.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;

void main() {
  test('preprocessBytes outputs [1, 224, 224, 3] in [0, 255] range', () {
    final source = img.Image(width: 64, height: 48);
    img.fill(source, color: img.ColorRgb8(200, 100, 50));
    final pngBytes = Uint8List.fromList(img.encodePng(source));

    final tensor = ImagePreprocessor.preprocessBytes(pngBytes);
    expect(tensor.length, 1);
    expect(tensor[0].length, 224);
    expect(tensor[0][0].length, 224);
    expect(tensor[0][0][0].length, 3);

    final pixel = tensor[0][0][0];
    expect(pixel[0], closeTo(200.0, 1e-3));
    expect(pixel[1], closeTo(100.0, 1e-3));
    expect(pixel[2], closeTo(50.0, 1e-3));
  });
}

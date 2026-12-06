import 'package:ecosort_mobile/models/waste_category.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('orderedLabels matches canonical six-class config', () {
    expect(
      WasteCategoryGuide.orderedLabels,
      <String>['Cardboard', 'Glass', 'Metal', 'Paper', 'Plastic', 'Trash'],
    );
  });

  test('all six categories have guides and preparation steps', () {
    for (var i = 0; i < WasteCategoryGuide.orderedLabels.length; i++) {
      final label = WasteCategoryGuide.orderedLabels[i];
      final guide = WasteCategoryGuide.forLabel(label);
      expect(guide.index, i);
      expect(guide.label, label);
      expect(guide.preparationSteps, isNotEmpty);
    }
  });
}

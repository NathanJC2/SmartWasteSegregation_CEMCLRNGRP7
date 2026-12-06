import 'waste_category.dart';

class PredictionResult {
  const PredictionResult({
    required this.predictedLabel,
    required this.classIndex,
    required this.confidence,
    required this.scores,
    required this.inferenceMs,
    required this.modelVersion,
    required this.imagePath,
    required this.timestamp,
  });

  final String predictedLabel;
  final int classIndex;
  final double confidence;
  final Map<String, double> scores;
  final int inferenceMs;
  final String modelVersion;
  final String imagePath;
  final DateTime timestamp;

  bool get isLowConfidence => confidence < WasteCategoryGuide.confidenceThreshold;

  WasteCategoryGuide get guide => WasteCategoryGuide.forLabel(predictedLabel);
}

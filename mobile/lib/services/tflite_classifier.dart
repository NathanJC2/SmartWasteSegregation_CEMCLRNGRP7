import 'dart:convert';
import 'dart:io';

import 'package:flutter/services.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

import '../models/prediction_result.dart';
import '../models/waste_category.dart';
import 'image_preprocessor.dart';

class TfliteClassifier {
  Interpreter? _interpreter;
  List<String> _labels = WasteCategoryGuide.orderedLabels;
  String _activeVersion = 'v1-bundled';
  String? _activeFilePath;

  String get activeVersion => _activeVersion;
  String? get activeFilePath => _activeFilePath;
  List<String> get labels => List<String>.unmodifiable(_labels);
  bool get isReady => _interpreter != null;

  Future<void> loadLabelsFromAsset() async {
    final raw = await rootBundle.loadString('assets/labels.json');
    final decoded = jsonDecode(raw) as Map<String, dynamic>;
    final names = (decoded['class_names'] as List<dynamic>).map((e) => e.toString()).toList();
    if (names.length != 6) {
      throw StateError('Expected 6 labels in assets/labels.json, got ${names.length}');
    }
    _labels = names;
  }

  Future<void> loadBundledModel() async {
    await loadLabelsFromAsset();
    final interpreter = await Interpreter.fromAsset('assets/models/mobilenet_v1.tflite');
    _validateInterpreterShapes(interpreter);
    _interpreter?.close();
    _interpreter = interpreter;
    _activeVersion = 'v1-bundled';
    _activeFilePath = null;
  }

  Future<void> loadModelFromFile(File modelFile, {required String version}) async {
    await loadLabelsFromAsset();
    if (!await modelFile.exists()) {
      throw FileSystemException('TFLite model file does not exist', modelFile.path);
    }
    final interpreter = Interpreter.fromFile(modelFile);
    try {
      _validateInterpreterShapes(interpreter);
    } catch (_) {
      interpreter.close();
      rethrow;
    }
    _interpreter?.close();
    _interpreter = interpreter;
    _activeVersion = version;
    _activeFilePath = modelFile.path;
  }

  /// Validates that a downloaded TFLite file loads cleanly and passes a dummy forward pass.
  Future<void> validateModelFile(File modelFile) async {
    final probe = Interpreter.fromFile(modelFile);
    try {
      _validateInterpreterShapes(probe);
      final dummyInput = List.generate(
        1,
        (_) => List.generate(
          224,
          (_) => List.generate(224, (_) => <double>[127.0, 127.0, 127.0]),
        ),
      );
      final dummyOutput = List.generate(1, (_) => List<double>.filled(_labels.length, 0.0));
      probe.run(dummyInput, dummyOutput);
    } finally {
      probe.close();
    }
  }

  void _validateInterpreterShapes(Interpreter interpreter) {
    final inputShape = interpreter.getInputTensor(0).shape;
    final outputShape = interpreter.getOutputTensor(0).shape;
    if (inputShape.length != 4 ||
        inputShape[0] != 1 ||
        inputShape[1] != 224 ||
        inputShape[2] != 224 ||
        inputShape[3] != 3) {
      throw StateError('Incompatible TFLite input shape: $inputShape');
    }
    if (outputShape.length != 2 || outputShape[0] != 1 || outputShape[1] != _labels.length) {
      throw StateError('Incompatible TFLite output shape: $outputShape');
    }
  }

  Future<PredictionResult> classifyImageFile(File imageFile) async {
    final interpreter = _interpreter;
    if (interpreter == null) {
      throw StateError('TFLite interpreter is not initialized');
    }

    final bytes = await imageFile.readAsBytes();
    final input = ImagePreprocessor.preprocessBytes(bytes);
    final output = List.generate(1, (_) => List<double>.filled(_labels.length, 0.0));

    final watch = Stopwatch()..start();
    interpreter.run(input, output);
    watch.stop();

    final probs = output[0];
    var bestIdx = 0;
    var bestScore = probs[0];
    final scoreMap = <String, double>{};
    for (var i = 0; i < _labels.length; i++) {
      scoreMap[_labels[i]] = probs[i];
      if (probs[i] > bestScore) {
        bestScore = probs[i];
        bestIdx = i;
      }
    }

    return PredictionResult(
      predictedLabel: _labels[bestIdx],
      classIndex: bestIdx,
      confidence: bestScore,
      scores: scoreMap,
      inferenceMs: watch.elapsedMilliseconds,
      modelVersion: _activeVersion,
      imagePath: imageFile.path,
      timestamp: DateTime.now(),
    );
  }

  void dispose() {
    _interpreter?.close();
    _interpreter = null;
  }
}

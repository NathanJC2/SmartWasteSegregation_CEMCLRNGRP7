import 'dart:convert';
import 'dart:io';

import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';

import '../models/feedback_item.dart';

class FeedbackQueueService {
  static const _queueFileName = 'feedback_queue.json';
  static const _imagesFolderName = 'queued_images';

  Future<Directory> _baseDir() => getApplicationDocumentsDirectory();

  Future<File> _queueFile() async {
    final base = await _baseDir();
    return File(p.join(base.path, _queueFileName));
  }

  Future<List<FeedbackItem>> loadAll() async {
    final file = await _queueFile();
    if (!await file.exists()) {
      return <FeedbackItem>[];
    }
    final content = await file.readAsString();
    if (content.trim().isEmpty) {
      return <FeedbackItem>[];
    }
    final decoded = jsonDecode(content) as List<dynamic>;
    return decoded
        .map((entry) => FeedbackItem.fromJson(Map<String, dynamic>.from(entry as Map)))
        .toList();
  }

  Future<void> saveAll(List<FeedbackItem> items) async {
    final file = await _queueFile();
    await file.writeAsString(
      jsonEncode(items.map((item) => item.toJson()).toList()),
    );
  }

  Future<FeedbackItem> enqueue({
    required File sourceImage,
    required String predictedLabel,
    required double confidence,
    required bool confirmed,
    String? correctedLabel,
    required String modelVersion,
  }) async {
    final base = await _baseDir();
    final imagesDir = Directory(p.join(base.path, _imagesFolderName));
    if (!await imagesDir.exists()) {
      await imagesDir.create(recursive: true);
    }

    final submissionId =
        'mob-${DateTime.now().microsecondsSinceEpoch}-${sourceImage.path.hashCode.abs()}';
    final ext = p.extension(sourceImage.path).isEmpty ? '.jpg' : p.extension(sourceImage.path);
    final persistedImage = File(p.join(imagesDir.path, '$submissionId$ext'));
    await sourceImage.copy(persistedImage.path);

    final item = FeedbackItem(
      clientSubmissionId: submissionId,
      imagePath: persistedImage.path,
      predictedLabel: predictedLabel,
      confidence: confidence,
      confirmed: confirmed,
      correctedLabel: correctedLabel,
      modelVersion: modelVersion,
      createdAt: DateTime.now().toUtc().toIso8601String(),
    );

    final items = await loadAll();
    items.insert(0, item);
    await saveAll(items);
    return item;
  }
}

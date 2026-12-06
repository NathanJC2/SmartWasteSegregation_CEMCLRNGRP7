import 'dart:io';

import 'package:crypto/crypto.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';
import 'package:shared_preferences/shared_preferences.dart';

import '../models/model_metadata.dart';
import 'api_client.dart';
import 'tflite_classifier.dart';

class ModelManagerService {
  ModelManagerService({required this.apiClient, required this.classifier});

  static const _activeVersionKey = 'ecosort_active_model_version';
  static const _activePathKey = 'ecosort_active_model_path';
  static const _previousVersionKey = 'ecosort_previous_model_version';
  static const _previousPathKey = 'ecosort_previous_model_path';

  final ApiClient apiClient;
  final TfliteClassifier classifier;

  Future<void> initializeActiveModel() async {
    final prefs = await SharedPreferences.getInstance();
    final savedPath = prefs.getString(_activePathKey);
    final savedVersion = prefs.getString(_activeVersionKey);

    if (savedPath != null && savedVersion != null) {
      final file = File(savedPath);
      if (await file.exists()) {
        try {
          await classifier.loadModelFromFile(file, version: savedVersion);
          return;
        } catch (_) {
          // Fall back to bundled V1 if stored file fails validation.
        }
      }
    }
    await classifier.loadBundledModel();
  }

  Future<ModelMetadata> checkForUpdate() => apiClient.fetchLatestModel();

  Future<void> downloadAndActivate(ModelMetadata metadata) async {
    if (!metadata.approved) {
      throw StateError('Model ${metadata.version} is not approved for deployment');
    }
    if (metadata.inputShape.join(',') != '1,224,224,3') {
      throw StateError('Incompatible model input shape: ${metadata.inputShape}');
    }

    final docsDir = await getApplicationDocumentsDirectory();
    final modelsDir = Directory(p.join(docsDir.path, 'models'));
    if (!await modelsDir.exists()) {
      await modelsDir.create(recursive: true);
    }

    final stagingFile = File(p.join(modelsDir.path, '${metadata.version}.tflite.tmp'));
    final targetFile = File(p.join(modelsDir.path, 'mobilenet_${metadata.version}.tflite'));

    await apiClient.downloadModelToFile(metadata.downloadUrl, stagingFile);

    final bytes = await stagingFile.readAsBytes();
    final actualSha = sha256.convert(bytes).toString();
    if (actualSha.toLowerCase() != metadata.sha256.toLowerCase()) {
      await stagingFile.delete();
      throw StateError(
        'Model checksum mismatch: expected ${metadata.sha256}, got $actualSha',
      );
    }

    await classifier.validateModelFile(stagingFile);
    if (await targetFile.exists()) {
      await targetFile.delete();
    }
    await stagingFile.rename(targetFile.path);

    final prefs = await SharedPreferences.getInstance();
    final prevPath = prefs.getString(_activePathKey);
    final prevVersion = prefs.getString(_activeVersionKey);

    try {
      await classifier.loadModelFromFile(targetFile, version: metadata.version);
      if (prevPath != null && prevVersion != null && prevPath != targetFile.path) {
        await prefs.setString(_previousPathKey, prevPath);
        await prefs.setString(_previousVersionKey, prevVersion);
      }
      await prefs.setString(_activePathKey, targetFile.path);
      await prefs.setString(_activeVersionKey, metadata.version);
    } catch (err) {
      await rollback();
      rethrow;
    }
  }

  Future<bool> canRollbackToPrevious() async {
    final prefs = await SharedPreferences.getInstance();
    final prevPath = prefs.getString(_previousPathKey);
    return prevPath != null && await File(prevPath).exists();
  }

  Future<void> rollback() async {
    final prefs = await SharedPreferences.getInstance();
    final prevPath = prefs.getString(_previousPathKey);
    final prevVersion = prefs.getString(_previousVersionKey);

    if (prevPath != null && prevVersion != null && await File(prevPath).exists()) {
      try {
        await classifier.loadModelFromFile(File(prevPath), version: prevVersion);
        await prefs.setString(_activePathKey, prevPath);
        await prefs.setString(_activeVersionKey, prevVersion);
        return;
      } catch (_) {
        // Fall through to bundled V1 model.
      }
    }

    await prefs.remove(_activePathKey);
    await prefs.remove(_activeVersionKey);
    await classifier.loadBundledModel();
  }
}

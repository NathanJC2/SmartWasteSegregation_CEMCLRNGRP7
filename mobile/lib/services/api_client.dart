import 'dart:convert';
import 'dart:io';

import 'package:http/http.dart' as http;

import '../models/feedback_item.dart';
import '../models/model_metadata.dart';

class ApiClient {
  ApiClient({required this.baseUrl, http.Client? client})
      : _client = client ?? http.Client();

  String baseUrl;
  final http.Client _client;

  Uri _uri(String path) {
    final cleanBase = baseUrl.endsWith('/') ? baseUrl.substring(0, baseUrl.length - 1) : baseUrl;
    final cleanPath = path.startsWith('/') ? path : '/$path';
    return Uri.parse('$cleanBase$cleanPath');
  }

  Future<bool> checkHealth() async {
    try {
      final response = await _client.get(_uri('/health')).timeout(const Duration(seconds: 5));
      return response.statusCode == 200;
    } catch (_) {
      return false;
    }
  }

  Future<Map<String, dynamic>> uploadFeedback(FeedbackItem item) async {
    final imageFile = File(item.imagePath);
    if (!await imageFile.exists()) {
      throw FileSystemException('Queued image missing on device', item.imagePath);
    }

    final request = http.MultipartRequest('POST', _uri('/feedback'))
      ..fields['predicted_label'] = item.predictedLabel
      ..fields['confidence'] = item.confidence.toStringAsFixed(6)
      ..fields['confirmed'] = item.confirmed ? 'true' : 'false'
      ..fields['model_version'] = item.modelVersion
      ..fields['source'] = 'mobile'
      ..fields['client_submission_id'] = item.clientSubmissionId;

    if (item.correctedLabel != null && item.correctedLabel!.isNotEmpty) {
      request.fields['corrected_label'] = item.correctedLabel!;
    }

    request.files.add(await http.MultipartFile.fromPath('image', imageFile.path));

    final streamed = await _client.send(request).timeout(const Duration(seconds: 25));
    final response = await http.Response.fromStream(streamed);
    if (response.statusCode != 200 && response.statusCode != 201) {
      throw HttpException(
        'Feedback upload failed (${response.statusCode}): ${response.body}',
      );
    }
    return jsonDecode(response.body) as Map<String, dynamic>;
  }

  Future<ModelMetadata> fetchLatestModel() async {
    final response =
        await _client.get(_uri('/models/latest')).timeout(const Duration(seconds: 10));
    if (response.statusCode != 200) {
      throw HttpException('Failed to fetch latest model (${response.statusCode})');
    }
    return ModelMetadata.fromJson(jsonDecode(response.body) as Map<String, dynamic>);
  }

  Future<void> downloadModelToFile(String downloadUrl, File destination) async {
    final uri = downloadUrl.startsWith('http') ? Uri.parse(downloadUrl) : _uri(downloadUrl);
    final response = await _client.get(uri).timeout(const Duration(seconds: 60));
    if (response.statusCode != 200) {
      throw HttpException('Model download failed (${response.statusCode})');
    }
    await destination.parent.mkdirIfNeeded();
    await destination.writeAsBytes(response.bodyBytes, flush: true);
  }
}

extension on Directory {
  Future<void> mkdirIfNeeded() async {
    if (!await exists()) {
      await create(recursive: true);
    }
  }
}

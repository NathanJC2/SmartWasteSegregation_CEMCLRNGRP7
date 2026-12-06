import 'dart:async';
import 'dart:io';

import 'package:connectivity_plus/connectivity_plus.dart';
import 'package:flutter/material.dart';
import 'package:shared_preferences/shared_preferences.dart';

import '../models/feedback_item.dart';
import '../models/model_metadata.dart';
import '../models/prediction_result.dart';
import '../services/api_client.dart';
import '../services/feedback_queue_service.dart';
import '../services/model_manager_service.dart';
import '../services/tflite_classifier.dart';

class AppController extends ChangeNotifier {
  AppController({
    String initialBaseUrl = defaultBaseUrl,
  })  : _apiClient = ApiClient(baseUrl: initialBaseUrl),
        _classifier = TfliteClassifier(),
        _queueService = FeedbackQueueService() {
    _modelManager = ModelManagerService(
      apiClient: _apiClient,
      classifier: _classifier,
    );
  }

  static const String defaultBaseUrl = 'http://10.0.2.2:8000';
  static const String _baseUrlPrefKey = 'ecosort_backend_url';

  final ApiClient _apiClient;
  final TfliteClassifier _classifier;
  final FeedbackQueueService _queueService;
  late final ModelManagerService _modelManager;

  StreamSubscription<List<ConnectivityResult>>? _connectivitySub;

  bool _initializing = true;
  bool _isOnline = false;
  bool _isSyncing = false;
  bool _isUpdatingModel = false;
  String? _initError;
  String? _lastSyncMessage;
  ModelMetadata? _latestRemoteModel;
  List<FeedbackItem> _queue = <FeedbackItem>[];

  bool get initializing => _initializing;
  bool get isOnline => _isOnline;
  bool get isSyncing => _isSyncing;
  bool get isUpdatingModel => _isUpdatingModel;
  String? get initError => _initError;
  String? get lastSyncMessage => _lastSyncMessage;
  String get backendUrl => _apiClient.baseUrl;
  String get activeModelVersion => _classifier.activeVersion;
  bool get isModelReady => _classifier.isReady;
  ModelMetadata? get latestRemoteModel => _latestRemoteModel;
  List<FeedbackItem> get queue => List<FeedbackItem>.unmodifiable(_queue);

  int get pendingCount => _queue
      .where((item) => item.syncStatus == SyncStatus.pending || item.syncStatus == SyncStatus.failed)
      .length;

  Future<void> initialize() async {
    _initializing = true;
    _initError = null;
    notifyListeners();

    try {
      final prefs = await SharedPreferences.getInstance();
      final savedUrl = prefs.getString(_baseUrlPrefKey);
      if (savedUrl != null && savedUrl.trim().isNotEmpty) {
        _apiClient.baseUrl = savedUrl.trim();
      }

      await _modelManager.initializeActiveModel();
      _queue = await _queueService.loadAll();

      final connectivity = await Connectivity().checkConnectivity();
      _isOnline = !connectivity.contains(ConnectivityResult.none);
      _connectivitySub = Connectivity().onConnectivityChanged.listen((results) {
        final onlineNow = !results.contains(ConnectivityResult.none);
        final changed = onlineNow != _isOnline;
        _isOnline = onlineNow;
        if (changed) {
          notifyListeners();
          if (_isOnline && pendingCount > 0) {
            syncPendingFeedback();
          }
        }
      });
    } catch (err) {
      _initError = err.toString();
    } finally {
      _initializing = false;
      notifyListeners();
    }
  }

  Future<void> updateBackendUrl(String newUrl) async {
    final clean = newUrl.trim();
    if (clean.isEmpty) return;
    _apiClient.baseUrl = clean;
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString(_baseUrlPrefKey, clean);
    notifyListeners();
  }

  Future<bool> testBackendConnection() async {
    final healthy = await _apiClient.checkHealth();
    _isOnline = healthy;
    notifyListeners();
    return healthy;
  }

  Future<PredictionResult> classifyImage(File imageFile) {
    return _classifier.classifyImageFile(imageFile);
  }

  Future<FeedbackItem> submitFeedback({
    required PredictionResult prediction,
    required bool confirmed,
    String? correctedLabel,
  }) async {
    final item = await _queueService.enqueue(
      sourceImage: File(prediction.imagePath),
      predictedLabel: prediction.predictedLabel,
      confidence: prediction.confidence,
      confirmed: confirmed,
      correctedLabel: correctedLabel,
      modelVersion: prediction.modelVersion,
    );
    _queue = await _queueService.loadAll();
    notifyListeners();

    if (_isOnline) {
      await syncPendingFeedback();
    }
    return item;
  }

  Future<void> syncPendingFeedback() async {
    if (_isSyncing) return;
    _isSyncing = true;
    _lastSyncMessage = null;
    notifyListeners();

    var syncedCount = 0;
    var failedCount = 0;
    final updated = <FeedbackItem>[];

    for (final item in _queue) {
      if (item.syncStatus == SyncStatus.synced || item.syncStatus == SyncStatus.duplicate) {
        updated.add(item);
        continue;
      }

      try {
        final response = await _apiClient.uploadFeedback(item);
        final isDup = response['duplicate'] == true;
        updated.add(
          item.copyWith(
            syncStatus: isDup ? SyncStatus.duplicate : SyncStatus.synced,
            lastError: null,
          ),
        );
        syncedCount += 1;
      } catch (err) {
        failedCount += 1;
        updated.add(
          item.copyWith(
            syncStatus: SyncStatus.failed,
            retryCount: item.retryCount + 1,
            lastError: err.toString(),
          ),
        );
      }
    }

    _queue = updated;
    await _queueService.saveAll(_queue);
    _lastSyncMessage = 'Synced $syncedCount item(s), $failedCount failed.';
    _isSyncing = false;
    notifyListeners();
  }

  Future<ModelMetadata?> checkForModelUpdate() async {
    _latestRemoteModel = await _modelManager.checkForUpdate();
    notifyListeners();
    return _latestRemoteModel;
  }

  Future<void> downloadAndActivateLatestModel() async {
    final meta = _latestRemoteModel ?? await checkForModelUpdate();
    if (meta == null) return;
    _isUpdatingModel = true;
    notifyListeners();
    try {
      await _modelManager.downloadAndActivate(meta);
    } finally {
      _isUpdatingModel = false;
      notifyListeners();
    }
  }

  Future<void> rollbackModel() async {
    _isUpdatingModel = true;
    notifyListeners();
    try {
      await _modelManager.rollback();
    } finally {
      _isUpdatingModel = false;
      notifyListeners();
    }
  }

  @override
  void dispose() {
    _connectivitySub?.cancel();
    _classifier.dispose();
    super.dispose();
  }
}

enum SyncStatus { pending, synced, duplicate, failed }

class FeedbackItem {
  const FeedbackItem({
    required this.clientSubmissionId,
    required this.imagePath,
    required this.predictedLabel,
    required this.confidence,
    required this.confirmed,
    this.correctedLabel,
    required this.modelVersion,
    required this.createdAt,
    this.syncStatus = SyncStatus.pending,
    this.retryCount = 0,
    this.lastError,
  });

  final String clientSubmissionId;
  final String imagePath;
  final String predictedLabel;
  final double confidence;
  final bool confirmed;
  final String? correctedLabel;
  final String modelVersion;
  final String createdAt;
  final SyncStatus syncStatus;
  final int retryCount;
  final String? lastError;

  String get verifiedLabel => confirmed ? predictedLabel : (correctedLabel ?? predictedLabel);

  FeedbackItem copyWith({
    SyncStatus? syncStatus,
    int? retryCount,
    String? lastError,
  }) {
    return FeedbackItem(
      clientSubmissionId: clientSubmissionId,
      imagePath: imagePath,
      predictedLabel: predictedLabel,
      confidence: confidence,
      confirmed: confirmed,
      correctedLabel: correctedLabel,
      modelVersion: modelVersion,
      createdAt: createdAt,
      syncStatus: syncStatus ?? this.syncStatus,
      retryCount: retryCount ?? this.retryCount,
      lastError: lastError,
    );
  }

  Map<String, dynamic> toJson() {
    return {
      'clientSubmissionId': clientSubmissionId,
      'imagePath': imagePath,
      'predictedLabel': predictedLabel,
      'confidence': confidence,
      'confirmed': confirmed,
      'correctedLabel': correctedLabel,
      'modelVersion': modelVersion,
      'createdAt': createdAt,
      'syncStatus': syncStatus.name,
      'retryCount': retryCount,
      'lastError': lastError,
    };
  }

  factory FeedbackItem.fromJson(Map<String, dynamic> json) {
    final statusName = json['syncStatus'] as String? ?? 'pending';
    final status = SyncStatus.values.firstWhere(
      (value) => value.name == statusName,
      orElse: () => SyncStatus.pending,
    );
    return FeedbackItem(
      clientSubmissionId: json['clientSubmissionId'] as String,
      imagePath: json['imagePath'] as String,
      predictedLabel: json['predictedLabel'] as String,
      confidence: (json['confidence'] as num).toDouble(),
      confirmed: json['confirmed'] as bool,
      correctedLabel: json['correctedLabel'] as String?,
      modelVersion: json['modelVersion'] as String? ?? 'v1',
      createdAt: json['createdAt'] as String,
      syncStatus: status,
      retryCount: (json['retryCount'] as num?)?.toInt() ?? 0,
      lastError: json['lastError'] as String?,
    );
  }
}

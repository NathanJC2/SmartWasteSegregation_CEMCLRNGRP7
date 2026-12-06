class ModelMetadata {
  const ModelMetadata({
    required this.version,
    required this.architecture,
    required this.downloadUrl,
    required this.sha256,
    required this.sizeBytes,
    required this.inputShape,
    required this.inputDtype,
    required this.preprocessing,
    required this.classNames,
    required this.metrics,
    required this.isActive,
    required this.approved,
    required this.createdAt,
  });

  final String version;
  final String architecture;
  final String downloadUrl;
  final String sha256;
  final int sizeBytes;
  final List<int> inputShape;
  final String inputDtype;
  final String preprocessing;
  final List<String> classNames;
  final Map<String, dynamic> metrics;
  final bool isActive;
  final bool approved;
  final String createdAt;

  factory ModelMetadata.fromJson(Map<String, dynamic> json) {
    return ModelMetadata(
      version: json['version'] as String,
      architecture: json['architecture'] as String,
      downloadUrl: json['download_url'] as String,
      sha256: json['sha256'] as String,
      sizeBytes: (json['size_bytes'] as num).toInt(),
      inputShape: (json['input_shape'] as List<dynamic>).map((e) => (e as num).toInt()).toList(),
      inputDtype: json['input_dtype'] as String,
      preprocessing: json['preprocessing'] as String,
      classNames: (json['class_names'] as List<dynamic>).map((e) => e.toString()).toList(),
      metrics: Map<String, dynamic>.from(json['metrics'] as Map? ?? const {}),
      isActive: json['is_active'] as bool? ?? false,
      approved: json['approved'] as bool? ?? false,
      createdAt: json['created_at'] as String? ?? '',
    );
  }
}

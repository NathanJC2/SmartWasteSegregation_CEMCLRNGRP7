import 'package:flutter/material.dart';

import '../state/app_controller.dart';

class ModelInfoScreen extends StatefulWidget {
  const ModelInfoScreen({super.key, required this.controller});

  final AppController controller;

  @override
  State<ModelInfoScreen> createState() => _ModelInfoScreenState();
}

class _ModelInfoScreenState extends State<ModelInfoScreen> {
  late final TextEditingController _urlController;
  String? _statusMessage;

  @override
  void initState() {
    super.initState();
    _urlController = TextEditingController(text: widget.controller.backendUrl);
  }

  @override
  void dispose() {
    _urlController.dispose();
    super.dispose();
  }

  Future<void> _saveAndTestUrl() async {
    await widget.controller.updateBackendUrl(_urlController.text);
    final ok = await widget.controller.testBackendConnection();
    setState(() {
      _statusMessage = ok
          ? 'Connected to EcoSort FastAPI backend.'
          : 'Could not reach backend health endpoint.';
    });
  }

  Future<void> _checkUpdates() async {
    try {
      final meta = await widget.controller.checkForModelUpdate();
      setState(() {
        _statusMessage = meta == null
            ? 'No remote model found.'
            : 'Latest remote model: ${meta.version} (${meta.architecture}, '
                '${(meta.sizeBytes / (1024 * 1024)).toStringAsFixed(2)} MB)';
      });
    } catch (err) {
      setState(() => _statusMessage = 'Update check failed: $err');
    }
  }

  Future<void> _downloadAndActivate() async {
    try {
      await widget.controller.downloadAndActivateLatestModel();
      setState(() {
        _statusMessage = 'Activated model ${widget.controller.activeModelVersion}.';
      });
    } catch (err) {
      setState(() => _statusMessage = 'Model update failed (kept working model): $err');
    }
  }

  Future<void> _rollback() async {
    await widget.controller.rollbackModel();
    setState(() {
      _statusMessage = 'Rolled back to ${widget.controller.activeModelVersion}.';
    });
  }

  @override
  Widget build(BuildContext context) {
    return AnimatedBuilder(
      animation: widget.controller,
      builder: (context, _) {
        final ctrl = widget.controller;
        final remote = ctrl.latestRemoteModel;

        return Scaffold(
          appBar: AppBar(title: const Text('Model & Cloud Settings')),
          body: ListView(
            padding: const EdgeInsets.all(16),
            children: [
              Card(
                child: ListTile(
                  leading: const Icon(Icons.memory),
                  title: Text('Active Local Model: ${ctrl.activeModelVersion}'),
                  subtitle: const Text(
                    'Architecture: MobileNetV3-Small • Input: 224x224 RGB Float32 [0..255]',
                  ),
                ),
              ),
              const SizedBox(height: 12),
              Card(
                child: Padding(
                  padding: const EdgeInsets.all(16),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      const Text(
                        'FastAPI Backend URL',
                        style: TextStyle(fontWeight: FontWeight.bold),
                      ),
                      const SizedBox(height: 8),
                      TextField(
                        controller: _urlController,
                        decoration: const InputDecoration(
                          border: OutlineInputBorder(),
                          hintText: 'http://10.0.2.2:8000',
                        ),
                      ),
                      const SizedBox(height: 10),
                      FilledButton.tonal(
                        onPressed: _saveAndTestUrl,
                        child: const Text('Save & Test Connection'),
                      ),
                    ],
                  ),
                ),
              ),
              const SizedBox(height: 12),
              Card(
                child: Padding(
                  padding: const EdgeInsets.all(16),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      const Text(
                        'Over-the-Air Model Updates',
                        style: TextStyle(fontWeight: FontWeight.bold),
                      ),
                      const SizedBox(height: 8),
                      if (remote != null)
                        Text(
                          'Remote: ${remote.version} • SHA-256: ${remote.sha256.substring(0, 12)}...',
                        ),
                      const SizedBox(height: 12),
                      Wrap(
                        spacing: 8,
                        runSpacing: 8,
                        children: [
                          OutlinedButton.icon(
                            onPressed: ctrl.isUpdatingModel ? null : _checkUpdates,
                            icon: const Icon(Icons.refresh),
                            label: const Text('Check Update'),
                          ),
                          FilledButton.icon(
                            onPressed: ctrl.isUpdatingModel ? null : _downloadAndActivate,
                            icon: const Icon(Icons.download),
                            label: Text(
                              ctrl.isUpdatingModel ? 'Updating...' : 'Download & Activate',
                            ),
                          ),
                          TextButton.icon(
                            onPressed: ctrl.isUpdatingModel ? null : _rollback,
                            icon: const Icon(Icons.restore),
                            label: const Text('Rollback'),
                          ),
                        ],
                      ),
                    ],
                  ),
                ),
              ),
              if (_statusMessage != null) ...[
                const SizedBox(height: 12),
                Card(
                  child: Padding(
                    padding: const EdgeInsets.all(14),
                    child: Text(_statusMessage!),
                  ),
                ),
              ],
            ],
          ),
        );
      },
    );
  }
}

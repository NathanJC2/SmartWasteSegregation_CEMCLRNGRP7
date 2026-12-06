import 'dart:io';

import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';

import '../state/app_controller.dart';
import 'classification_result_screen.dart';
import 'model_info_screen.dart';
import 'sync_queue_screen.dart';

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key, required this.controller});

  final AppController controller;

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  final ImagePicker _picker = ImagePicker();
  bool _classifying = false;

  Future<void> _pickAndClassify(ImageSource source) async {
    if (_classifying) return;
    final picked = await _picker.pickImage(source: source, maxWidth: 1600, imageQuality: 92);
    if (picked == null) return;

    setState(() => _classifying = true);
    try {
      final result = await widget.controller.classifyImage(File(picked.path));
      if (!mounted) return;
      await Navigator.of(context).push(
        MaterialPageRoute<void>(
          builder: (_) => ClassificationResultScreen(
            controller: widget.controller,
            result: result,
          ),
        ),
      );
    } catch (err) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Classification failed: $err')),
      );
    } finally {
      if (mounted) {
        setState(() => _classifying = false);
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    return AnimatedBuilder(
      animation: widget.controller,
      builder: (context, _) {
        final ctrl = widget.controller;
        final colorScheme = Theme.of(context).colorScheme;

        return Scaffold(
          appBar: AppBar(
            title: const Text('EcoSort'),
            actions: [
              IconButton(
                tooltip: 'Sync Queue',
                onPressed: () {
                  Navigator.of(context).push(
                    MaterialPageRoute<void>(
                      builder: (_) => SyncQueueScreen(controller: ctrl),
                    ),
                  );
                },
                icon: Badge.count(
                  count: ctrl.pendingCount,
                  isLabelVisible: ctrl.pendingCount > 0,
                  child: const Icon(Icons.cloud_upload_outlined),
                ),
              ),
              IconButton(
                tooltip: 'Model & Settings',
                onPressed: () {
                  Navigator.of(context).push(
                    MaterialPageRoute<void>(
                      builder: (_) => ModelInfoScreen(controller: ctrl),
                    ),
                  );
                },
                icon: const Icon(Icons.settings_outlined),
              ),
            ],
          ),
          body: SafeArea(
            child: ListView(
              padding: const EdgeInsets.all(20),
              children: [
                Wrap(
                  spacing: 8,
                  runSpacing: 8,
                  children: [
                    Chip(
                      avatar: Icon(
                        ctrl.isOnline ? Icons.cloud_done : Icons.cloud_off,
                        size: 18,
                        color: ctrl.isOnline ? Colors.green.shade700 : Colors.orange.shade800,
                      ),
                      label: Text(ctrl.isOnline ? 'Online' : 'Offline Mode (Local TFLite Ready)'),
                    ),
                    Chip(
                      avatar: const Icon(Icons.memory, size: 18),
                      label: Text('Model: ${ctrl.activeModelVersion}'),
                    ),
                  ],
                ),
                const SizedBox(height: 16),
                if (ctrl.initializing)
                  const Card(
                    child: Padding(
                      padding: EdgeInsets.all(24),
                      child: Row(
                        children: [
                          CircularProgressIndicator(),
                          SizedBox(width: 16),
                          Text('Loading local TensorFlow Lite model...'),
                        ],
                      ),
                    ),
                  )
                else if (ctrl.initError != null)
                  Card(
                    color: colorScheme.errorContainer,
                    child: Padding(
                      padding: const EdgeInsets.all(16),
                      child: Text(
                        'Model initialization error: ${ctrl.initError}',
                        style: TextStyle(color: colorScheme.onErrorContainer),
                      ),
                    ),
                  ),
                Card(
                  elevation: 0,
                  color: colorScheme.primaryContainer.withValues(alpha: 0.45),
                  child: Padding(
                    padding: const EdgeInsets.all(20),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          'Smart Waste Segregation Assistant',
                          style: Theme.of(context).textTheme.headlineSmall?.copyWith(
                                fontWeight: FontWeight.bold,
                              ),
                        ),
                        const SizedBox(height: 8),
                        const Text(
                          'Capture or pick a photo of household waste or packaging. '
                          'Classification runs 100% locally on your phone even without internet.',
                        ),
                        const SizedBox(height: 20),
                        Row(
                          children: [
                            Expanded(
                              child: FilledButton.icon(
                                onPressed: (!ctrl.isModelReady || _classifying)
                                    ? null
                                    : () => _pickAndClassify(ImageSource.camera),
                                icon: const Icon(Icons.camera_alt_outlined),
                                label: const Text('Take Photo'),
                              ),
                            ),
                            const SizedBox(width: 12),
                            Expanded(
                              child: OutlinedButton.icon(
                                onPressed: (!ctrl.isModelReady || _classifying)
                                    ? null
                                    : () => _pickAndClassify(ImageSource.gallery),
                                icon: const Icon(Icons.photo_library_outlined),
                                label: const Text('Gallery'),
                              ),
                            ),
                          ],
                        ),
                        if (_classifying) ...[
                          const SizedBox(height: 16),
                          const LinearProgressIndicator(),
                        ],
                      ],
                    ),
                  ),
                ),
                const SizedBox(height: 16),
                Card(
                  child: ListTile(
                    leading: const Icon(Icons.sync),
                    title: Text('${ctrl.pendingCount} pending feedback upload(s)'),
                    subtitle: Text(
                      ctrl.pendingCount == 0
                          ? 'All confirmed/corrected items are synchronized.'
                          : 'Queued locally. Will upload when connected to EcoSort Cloud.',
                    ),
                    trailing: TextButton(
                      onPressed: () {
                        Navigator.of(context).push(
                          MaterialPageRoute<void>(
                            builder: (_) => SyncQueueScreen(controller: ctrl),
                          ),
                        );
                      },
                      child: const Text('View'),
                    ),
                  ),
                ),
              ],
            ),
          ),
        );
      },
    );
  }
}

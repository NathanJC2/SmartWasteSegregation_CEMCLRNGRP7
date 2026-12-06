import 'package:flutter/material.dart';

import '../models/feedback_item.dart';
import '../state/app_controller.dart';

class SyncQueueScreen extends StatelessWidget {
  const SyncQueueScreen({super.key, required this.controller});

  final AppController controller;

  Color _statusColor(SyncStatus status) {
    switch (status) {
      case SyncStatus.synced:
      case SyncStatus.duplicate:
        return Colors.green;
      case SyncStatus.pending:
        return Colors.orange;
      case SyncStatus.failed:
        return Colors.red;
    }
  }

  @override
  Widget build(BuildContext context) {
    return AnimatedBuilder(
      animation: controller,
      builder: (context, _) {
        final items = controller.queue;
        return Scaffold(
          appBar: AppBar(
            title: const Text('Cloud Sync Queue'),
            actions: [
              TextButton.icon(
                onPressed: controller.isSyncing ? null : () => controller.syncPendingFeedback(),
                icon: const Icon(Icons.sync),
                label: Text(controller.isSyncing ? 'Syncing...' : 'Sync Now'),
              ),
            ],
          ),
          body: Column(
            children: [
              if (controller.lastSyncMessage != null)
                MaterialBanner(
                  content: Text(controller.lastSyncMessage!),
                  actions: [
                    TextButton(
                      onPressed: () {},
                      child: const Text('OK'),
                    ),
                  ],
                ),
              Expanded(
                child: items.isEmpty
                    ? const Center(child: Text('No feedback items queued yet.'))
                    : ListView.separated(
                        padding: const EdgeInsets.all(16),
                        itemCount: items.length,
                        separatorBuilder: (_, __) => const SizedBox(height: 8),
                        itemBuilder: (context, index) {
                          final item = items[index];
                          return Card(
                            child: ListTile(
                              leading: Icon(
                                item.syncStatus == SyncStatus.synced
                                    ? Icons.cloud_done
                                    : Icons.cloud_queue,
                                color: _statusColor(item.syncStatus),
                              ),
                              title: Text(
                                'Label: ${item.verifiedLabel} '
                                '(${item.confirmed ? "Confirmed" : "Corrected"})',
                              ),
                              subtitle: Text(
                                'Predicted: ${item.predictedLabel} '
                                '(${(item.confidence * 100).toStringAsFixed(1)}%)\n'
                                'Status: ${item.syncStatus.name.toUpperCase()}'
                                '${item.lastError != null ? "\nError: ${item.lastError}" : ""}',
                              ),
                              isThreeLine: true,
                            ),
                          );
                        },
                      ),
              ),
            ],
          ),
        );
      },
    );
  }
}

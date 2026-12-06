import 'dart:io';

import 'package:flutter/material.dart';

import '../models/prediction_result.dart';
import '../models/waste_category.dart';
import '../state/app_controller.dart';

class ClassificationResultScreen extends StatefulWidget {
  const ClassificationResultScreen({
    super.key,
    required this.controller,
    required this.result,
  });

  final AppController controller;
  final PredictionResult result;

  @override
  State<ClassificationResultScreen> createState() => _ClassificationResultScreenState();
}

class _ClassificationResultScreenState extends State<ClassificationResultScreen> {
  bool _submitting = false;
  bool _submitted = false;
  String? _submittedLabel;

  Future<void> _submit({required bool confirmed, String? correctedLabel}) async {
    setState(() => _submitting = true);
    try {
      final item = await widget.controller.submitFeedback(
        prediction: widget.result,
        confirmed: confirmed,
        correctedLabel: correctedLabel,
      );
      if (!mounted) return;
      setState(() {
        _submitted = true;
        _submittedLabel = item.verifiedLabel;
      });
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text(
            widget.controller.isOnline
                ? 'Feedback saved (${item.verifiedLabel}) and queued for sync.'
                : 'Saved offline (${item.verifiedLabel}). Will sync when online.',
          ),
        ),
      );
    } catch (err) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Could not save feedback: $err')),
      );
    } finally {
      if (mounted) {
        setState(() => _submitting = false);
      }
    }
  }

  Future<void> _showCorrectionSheet() async {
    final chosen = await showModalBottomSheet<String>(
      context: context,
      builder: (context) {
        return SafeArea(
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              const Padding(
                padding: EdgeInsets.all(16),
                child: Text(
                  'Select Correct Waste Category',
                  style: TextStyle(fontSize: 18, fontWeight: FontWeight.bold),
                ),
              ),
              ...WasteCategoryGuide.orderedLabels.map((label) {
                final guide = WasteCategoryGuide.forLabel(label);
                return ListTile(
                  leading: Icon(guide.icon, color: guide.color),
                  title: Text(label),
                  subtitle: Text(guide.binCategory),
                  onTap: () => Navigator.of(context).pop(label),
                );
              }),
            ],
          ),
        );
      },
    );

    if (chosen != null) {
      await _submit(confirmed: false, correctedLabel: chosen);
    }
  }

  @override
  Widget build(BuildContext context) {
    final res = widget.result;
    final guide = res.guide;
    final pct = (res.confidence * 100).toStringAsFixed(1);
    final sortedScores = res.scores.entries.toList()
      ..sort((a, b) => b.value.compareTo(a.value));

    return Scaffold(
      appBar: AppBar(title: const Text('Classification Result')),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          ClipRRect(
            borderRadius: BorderRadius.circular(12),
            child: Image.file(
              File(res.imagePath),
              height: 220,
              width: double.infinity,
              fit: BoxFit.cover,
            ),
          ),
          const SizedBox(height: 16),
          if (res.isLowConfidence)
            Card(
              color: Colors.amber.shade100,
              child: Padding(
                padding: const EdgeInsets.all(12),
                child: Row(
                  children: [
                    Icon(Icons.warning_amber_rounded, color: Colors.amber.shade900),
                    const SizedBox(width: 12),
                    const Expanded(
                      child: Text(
                        'Low confidence (< 60%). Please verify or correct the category '
                        'before submitting to cloud training data.',
                      ),
                    ),
                  ],
                ),
              ),
            ),
          Card(
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    children: [
                      CircleAvatar(
                        backgroundColor: guide.color.withValues(alpha: 0.15),
                        child: Icon(guide.icon, color: guide.color),
                      ),
                      const SizedBox(width: 12),
                      Expanded(
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Text(
                              res.predictedLabel,
                              style: Theme.of(context).textTheme.headlineSmall?.copyWith(
                                    fontWeight: FontWeight.bold,
                                  ),
                            ),
                            Text('Confidence: $pct% • ${res.inferenceMs} ms (${res.modelVersion})'),
                          ],
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 12),
                  LinearProgressIndicator(
                    value: res.confidence.clamp(0.0, 1.0),
                    color: res.isLowConfidence ? Colors.amber.shade700 : guide.color,
                    minHeight: 8,
                    borderRadius: BorderRadius.circular(4),
                  ),
                  const SizedBox(height: 16),
                  Text(
                    'Segregation Guide: ${guide.binCategory}',
                    style: const TextStyle(fontWeight: FontWeight.bold),
                  ),
                  const SizedBox(height: 6),
                  Text(guide.summary),
                  const SizedBox(height: 8),
                  ...guide.preparationSteps.map(
                    (step) => Padding(
                      padding: const EdgeInsets.only(top: 4),
                      child: Row(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          const Text('• '),
                          Expanded(child: Text(step)),
                        ],
                      ),
                    ),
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
                    'Class Probabilities',
                    style: TextStyle(fontWeight: FontWeight.bold),
                  ),
                  const SizedBox(height: 8),
                  ...sortedScores.map(
                    (entry) => Padding(
                      padding: const EdgeInsets.symmetric(vertical: 3),
                      child: Row(
                        children: [
                          SizedBox(width: 85, child: Text(entry.key)),
                          Expanded(
                            child: LinearProgressIndicator(value: entry.value.clamp(0.0, 1.0)),
                          ),
                          const SizedBox(width: 8),
                          SizedBox(
                            width: 48,
                            child: Text('${(entry.value * 100).toStringAsFixed(1)}%'),
                          ),
                        ],
                      ),
                    ),
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(height: 16),
          if (_submitted)
            Card(
              color: Colors.green.shade50,
              child: ListTile(
                leading: Icon(Icons.check_circle, color: Colors.green.shade700),
                title: Text('Feedback Recorded: $_submittedLabel'),
                subtitle: const Text('Thank you for helping improve EcoSort.'),
              ),
            )
          else
            Row(
              children: [
                Expanded(
                  child: FilledButton.icon(
                    onPressed: _submitting ? null : () => _submit(confirmed: true),
                    icon: const Icon(Icons.check),
                    label: const Text('Confirm'),
                  ),
                ),
                const SizedBox(width: 12),
                Expanded(
                  child: OutlinedButton.icon(
                    onPressed: _submitting ? null : _showCorrectionSheet,
                    icon: const Icon(Icons.edit_outlined),
                    label: const Text('Correct Label'),
                  ),
                ),
              ],
            ),
        ],
      ),
    );
  }
}

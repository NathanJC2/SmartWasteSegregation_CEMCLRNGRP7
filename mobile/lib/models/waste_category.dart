import 'package:flutter/material.dart';

/// Canonical six-class waste mapping matching configs/labels.json.
class WasteCategoryGuide {
  const WasteCategoryGuide({
    required this.index,
    required this.label,
    required this.binCategory,
    required this.summary,
    required this.preparationSteps,
    required this.color,
    required this.icon,
  });

  final int index;
  final String label;
  final String binCategory;
  final String summary;
  final List<String> preparationSteps;
  final Color color;
  final IconData icon;

  static const double confidenceThreshold = 0.60;

  static const List<String> orderedLabels = <String>[
    'Cardboard',
    'Glass',
    'Metal',
    'Paper',
    'Plastic',
    'Trash',
  ];

  static const Map<String, WasteCategoryGuide> guides = {
    'Cardboard': WasteCategoryGuide(
      index: 0,
      label: 'Cardboard',
      binCategory: 'Recyclable (Dry / Paper & Carton)',
      summary: 'Clean, dry corrugated boxes and packaging cartons can be recycled.',
      preparationSteps: [
        'Flatten boxes to save space.',
        'Remove packing tape, staples, and plastic liners.',
        'Keep dry; grease-soaked food boxes go to Residual/Trash.',
      ],
      color: Color(0xFF8D6E63),
      icon: Icons.inventory_2_outlined,
    ),
    'Glass': WasteCategoryGuide(
      index: 1,
      label: 'Glass',
      binCategory: 'Recyclable (Glass Bottles & Jars)',
      summary: 'Glass bottles and jars are infinitely recyclable when separated safely.',
      preparationSteps: [
        'Empty contents and rinse lightly.',
        'Remove metal or plastic caps and sort them separately.',
        'Wrap broken glass in newspaper and label before residual disposal.',
      ],
      color: Color(0xFF00897B),
      icon: Icons.wine_bar_outlined,
    ),
    'Metal': WasteCategoryGuide(
      index: 2,
      label: 'Metal',
      binCategory: 'Recyclable (Tin & Aluminum Cans)',
      summary: 'Aluminum beverage cans, tin cans, and clean foil are high-value recyclables.',
      preparationSteps: [
        'Rinse out food or drink residue.',
        'Allow cans to dry to prevent odor and pests.',
        'Keep sharp lids tucked inside the can.',
      ],
      color: Color(0xFF546E7A),
      icon: Icons.takeout_dining_outlined,
    ),
    'Paper': WasteCategoryGuide(
      index: 3,
      label: 'Paper',
      binCategory: 'Recyclable (Clean Paper)',
      summary: 'Office paper, newspapers, notebooks, and clean paper bags are recyclable.',
      preparationSteps: [
        'Keep clean and dry.',
        'Remove plastic windows from envelopes and spiral bindings.',
        'Soiled tissue or wet paper belongs in Compost/Residual.',
      ],
      color: Color(0xFF1E88E5),
      icon: Icons.description_outlined,
    ),
    'Plastic': WasteCategoryGuide(
      index: 4,
      label: 'Plastic',
      binCategory: 'Recyclable (Clean Plastics / PET & HDPE)',
      summary: 'Rigid bottles, jugs, and clean containers can be recycled at local MRFs.',
      preparationSteps: [
        'Empty and rinse bottles or food tubs.',
        'Crush bottles to save space and keep caps on if accepted locally.',
        'Multi-layer sachets without MRF recovery go to Residual Trash.',
      ],
      color: Color(0xFFFB8C00),
      icon: Icons.local_drink_outlined,
    ),
    'Trash': WasteCategoryGuide(
      index: 5,
      label: 'Trash',
      binCategory: 'Residual Waste (Non-Recyclable)',
      summary: 'Mixed, contaminated, or multi-layer packaging that cannot be recycled locally.',
      preparationSteps: [
        'Ensure no recyclable bottles, cans, or clean cardboard are mixed in.',
        'Seal food-contaminated wrappers securely to avoid odor.',
        'Place in the Residual / General Waste bin for Barangay collection.',
      ],
      color: Color(0xFF616161),
      icon: Icons.delete_outline,
    ),
  };

  static WasteCategoryGuide forLabel(String label) {
    return guides[label] ?? guides['Trash']!;
  }
}

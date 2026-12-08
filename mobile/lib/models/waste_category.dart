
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
      binCategory: 'Recyclable (Dry Cardboard & Cartons)',
      summary:
          'Clean, dry delivery boxes, shipping cartons, and other cardboard packaging may be brought to a junkshop or barangay MRF that accepts them.',
      preparationSteps: [
        'Flatten boxes and remove excess packing materials.',
        'Remove plastic liners and separate tape or other materials when practical.',
        'Keep cardboard dry. Greasy or food-soiled boxes should go to Residual Waste.',
      ],
      color: Color(0xFF8D6E63),
      icon: Icons.inventory_2_outlined,
    ),
    'Glass': WasteCategoryGuide(
      index: 1,
      label: 'Glass',
      binCategory: 'Recyclable (Glass Bottles & Jars)',
      summary:
          'Empty glass bottles and jars, such as beverage bottles and food jars, may be accepted by local junkshops or barangay MRFs.',
      preparationSteps: [
        'Empty the container and rinse away leftover contents.',
        'Separate caps and lids according to the materials accepted locally.',
        'Keep broken glass separate, wrap it securely, and label it before disposal. Follow barangay collection guidance.',
      ],
      color: Color(0xFF00897B),
      icon: Icons.wine_bar_outlined,
    ),
    'Metal': WasteCategoryGuide(
      index: 2,
      label: 'Metal',
      binCategory: 'Recyclable (Metal Cans & Scrap)',
      summary:
          'Empty sardine and tuna cans, beverage cans, and other accepted metal containers may be collected by junkshops or barangay MRFs.',
      preparationSteps: [
        'Empty and rinse cans to remove food or drink residue.',
        'Let the cans dry before storing them for collection.',
        'Handle sharp edges and lids carefully to prevent cuts.',
      ],
      color: Color(0xFF546E7A),
      icon: Icons.takeout_dining_outlined,
    ),
    'Paper': WasteCategoryGuide(
      index: 3,
      label: 'Paper',
      binCategory: 'Recyclable (Clean, Dry Paper)',
      summary:
          'Clean newspapers, notebooks, office paper, paper bags, and suitable paper packaging may be brought to a junkshop or barangay MRF.',
      preparationSteps: [
        'Keep paper clean and dry before sorting.',
        'Remove plastic covers, bindings, and other non-paper materials when practical.',
        'Place wet, greasy, or food-soiled paper in the appropriate Residual Waste stream unless local composting guidance allows otherwise.',
      ],
      color: Color(0xFF1E88E5),
      icon: Icons.description_outlined,
    ),
    'Plastic': WasteCategoryGuide(
      index: 4,
      label: 'Plastic',
      binCategory: 'Recyclable (Accepted Rigid Plastics)',
      summary:
          'Clean plastic bottles, beverage containers, and other accepted rigid plastics may be brought to a junkshop or barangay MRF. Acceptance depends on local facilities.',
      preparationSteps: [
        'Empty and rinse bottles or food containers.',
        'Let containers dry and flatten them only when safe and practical.',
        'Check local collection rules for caps and labels. Sachets from 3-in-1 coffee, shampoo, and similar products are often not accepted in regular recycling and may need Residual Waste disposal.',
      ],
      color: Color(0xFFFB8C00),
      icon: Icons.local_drink_outlined,
    ),
    'Trash': WasteCategoryGuide(
      index: 5,
      label: 'Trash',
      binCategory: 'Residual Waste (Non-Recyclable / Di-Nabubulok)',
      summary:
          'Residual waste includes contaminated packaging and other household items that cannot be reused, recycled, or composted through available local services.',
      preparationSteps: [
        'Separate recyclable bottles, cans, cardboard, and paper before disposal.',
        'Place food-soiled wrappers and non-recyclable sachets in the appropriate residual waste container.',
        'Contain leaking or messy waste securely and follow barangay collection and segregation rules.',
      ],
      color: Color(0xFF616161),
      icon: Icons.delete_outline,
    ),
  };

  static WasteCategoryGuide forLabel(String label) {
    return guides[label] ?? guides['Trash']!;
  }
}

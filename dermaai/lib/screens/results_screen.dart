import 'package:flutter/material.dart';

import '../theme/app_colors.dart';

class ResultsScreen extends StatelessWidget {
  final List<Map<String, dynamic>> topPredictions;
  final String severity;

  const ResultsScreen({
    super.key,
    required this.topPredictions,
    required this.severity,
  });

  Color _severityColor(String severity) {
    switch (severity) {
      case 'High':
        return AppColors.danger;
      case 'Moderate':
        return AppColors.warning;
      default:
        return AppColors.success;
    }
  }

  @override
  Widget build(BuildContext context) {
    final topResult = topPredictions.first;
    final topDisease = topResult['disease'] as String;
    final topConfidence = topResult['confidence'] as double;

    return Scaffold(
      appBar: AppBar(title: const Text('نتيجة الفحص')),
      body: SafeArea(
        child: Padding(
          padding: const EdgeInsets.all(24.0),
          child: ListView(
            children: [
              const Text(
                'الحالة المحتملة',
                style: TextStyle(fontSize: 14, color: AppColors.muted),
              ),
              const SizedBox(height: 4),
              Text(
                topDisease,
                style: const TextStyle(
                  fontSize: 32,
                  fontWeight: FontWeight.bold,
                ),
              ),
              const SizedBox(height: 12),

              Chip(
                label: Text(
                  '${(topConfidence * 100).toStringAsFixed(1)}% نسبة ثقة',
                  style: const TextStyle(
                    color: AppColors.primaryDark,
                    fontWeight: FontWeight.w600,
                  ),
                ),
                backgroundColor: AppColors.sageTint,
                side: const BorderSide(color: AppColors.border),
              ),
              const SizedBox(height: 24),

              Row(
                children: [
                  const Text('الخطورة: ', style: TextStyle(fontSize: 16)),
                  Chip(
                    label: Text(
                      severity,
                      style: const TextStyle(color: Colors.white),
                    ),
                    backgroundColor: _severityColor(severity),
                  ),
                ],
              ),
              const SizedBox(height: 24),

              Container(
                padding: const EdgeInsets.all(16),
                decoration: BoxDecoration(
                  color: AppColors.surfaceMuted,
                  border: Border.all(color: AppColors.border),
                  borderRadius: BorderRadius.circular(12),
                ),
                child: const Text(
                  'هاد تحليل أولي بالذكاء الاصطناعي، مش تشخيص طبي. '
                      'راجع طبيب جلدية للتأكد.',
                  style: TextStyle(fontSize: 13),
                ),
              ),
              const SizedBox(height: 32),

              const Text(
                'تصنيفات أخرى محتملة',
                style: TextStyle(fontSize: 16, fontWeight: FontWeight.bold),
              ),
              const SizedBox(height: 12),

              ...topPredictions.skip(1).map((prediction) {
                final disease = prediction['disease'] as String;
                final confidence = prediction['confidence'] as double;
                return Padding(
                  padding: const EdgeInsets.symmetric(vertical: 6),
                  child: Row(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [
                      Text(disease),
                      Text('${(confidence * 100).toStringAsFixed(1)}%'),
                    ],
                  ),
                );
              }),

              const SizedBox(height: 32),

              SizedBox(
                width: double.infinity,
                height: 50,
                child: ElevatedButton(
                  onPressed: () {
                    Navigator.of(context).popUntil((route) => route.isFirst);
                  },
                  child: const Text('العودة للرئيسية'),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
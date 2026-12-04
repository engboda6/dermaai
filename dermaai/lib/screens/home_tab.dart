import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import 'package:cloud_firestore/cloud_firestore.dart';

import '../services/auth_service.dart';
import '../services/firestore_service.dart';
import '../theme/app_colors.dart';
import 'scanner_screen.dart';
import '../widgets/gradient_button.dart';

class HomeTab extends StatelessWidget {
  const HomeTab({super.key});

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
    final userId = context.read<AuthService>().currentUser?.uid;
    final firestoreService = context.read<FirestoreService>();

    if (userId == null) {
      return const Center(child: Text('لازم تسجّل دخول أول'));
    }

    return SafeArea(
      child: ListView(
        padding: const EdgeInsets.all(20),
        children: [
          FutureBuilder<DocumentSnapshot>(
            future: firestoreService.getUserProfile(userId),
            builder: (context, snapshot) {
              final data = snapshot.data?.data() as Map<String, dynamic>?;
              final name = data?['name'] as String? ?? 'مستخدم';
              return Text(
                'أهلاً، $name 👋',
                style: const TextStyle(
                  fontSize: 24,
                  fontWeight: FontWeight.bold,
                ),
              );
            },
          ),
          const SizedBox(height: 4),
          const Text(
            'كيف بشرتك اليوم؟',
            style: TextStyle(color: AppColors.muted),
          ),
          const SizedBox(height: 24),

          GradientButton(
            label: 'ابدأ فحص جديد',
            icon: Icons.camera_alt,
            onPressed: () {
              Navigator.push(
                context,
                MaterialPageRoute(builder: (_) => const ScannerScreen()),
              );
            },
          ),

          const SizedBox(height: 32),

          const Text(
            'آخر الفحوصات',
            style: TextStyle(fontSize: 18, fontWeight: FontWeight.bold),
          ),
          const SizedBox(height: 12),

          StreamBuilder<QuerySnapshot>(
            stream: firestoreService.getUserAnalyses(userId),
            builder: (context, snapshot) {
              if (snapshot.connectionState == ConnectionState.waiting) {
                return const Center(child: CircularProgressIndicator());
              }

              final allDocs = snapshot.data?.docs ?? [];
              final docs = allDocs.take(3).toList();

              if (docs.isEmpty) {
                return const Text(
                  'ما في فحوصات سابقة لسا — ابدأ أول فحص!',
                  style: TextStyle(color: AppColors.muted),
                );
              }

              return Column(
                children: docs.map((doc) {
                  final data = doc.data() as Map<String, dynamic>;
                  final severity = data['severity'] as String? ?? 'Mild';
                  final topPredictions = List<Map<String, dynamic>>.from(
                    (data['topPredictions'] as List<dynamic>? ?? []).map(
                          (e) => Map<String, dynamic>.from(e as Map),
                    ),
                  );
                  final topDisease = topPredictions.isNotEmpty
                      ? topPredictions.first['disease'] as String
                      : 'غير معروف';
                  final topConfidence = topPredictions.isNotEmpty
                      ? topPredictions.first['confidence'] as double
                      : 0.0;

                  return Card(
                    margin: const EdgeInsets.only(bottom: 10),
                    child: ListTile(
                      title: Text(topDisease),
                      subtitle: Text(
                        '${(topConfidence * 100).toStringAsFixed(1)}%',
                      ),
                      trailing: Chip(
                        label: Text(
                          severity,
                          style: const TextStyle(
                            color: Colors.white,
                            fontSize: 12,
                          ),
                        ),
                        backgroundColor: _severityColor(severity),
                      ),
                    ),
                  );
                }).toList(),
              );
            },
          ),
        ],
      ),
    );
  }
}
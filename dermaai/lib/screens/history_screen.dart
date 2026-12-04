import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import 'package:cloud_firestore/cloud_firestore.dart';

import '../services/firestore_service.dart';
import '../services/auth_service.dart';
import '../theme/app_colors.dart';
import 'results_screen.dart';

class HistoryScreen extends StatelessWidget {
  const HistoryScreen({super.key});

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

  String _formatDate(Timestamp? timestamp) {
    if (timestamp == null) return '';
    final date = timestamp.toDate();
    return '${date.day}/${date.month}/${date.year}';
  }

  @override
  Widget build(BuildContext context) {
    final userId = context.read<AuthService>().currentUser?.uid;
    final firestoreService = context.read<FirestoreService>();

    if (userId == null) {
      return const Scaffold(
        body: Center(child: Text('لازم تسجّل دخول أول')),
      );
    }

    return Scaffold(
      appBar: AppBar(title: const Text('سجل الفحوصات')),
      body: StreamBuilder<QuerySnapshot>(
        stream: firestoreService.getUserAnalyses(userId),
        builder: (context, snapshot) {
          if (snapshot.connectionState == ConnectionState.waiting) {
            return const Center(child: CircularProgressIndicator());
          }

          if (snapshot.hasError) {
            return Center(
              child: Text('صار خطأ: ${snapshot.error}'),
            );
          }

          final docs = snapshot.data?.docs ?? [];

          if (docs.isEmpty) {
            return const Center(
              child: Text('ما في فحوصات سابقة لسا'),
            );
          }

          return ListView.builder(
            padding: const EdgeInsets.all(16),
            itemCount: docs.length,
            itemBuilder: (context, index) {
              final data = docs[index].data() as Map<String, dynamic>;

              final imageUrl = data['imageUrl'] as String? ?? '';
              final severity = data['severity'] as String? ?? 'Mild';
              final createdAt = data['createdAt'] as Timestamp?;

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
                margin: const EdgeInsets.only(bottom: 12),
                child: ListTile(
                  contentPadding: const EdgeInsets.all(12),
                  leading: ClipRRect(
                    borderRadius: BorderRadius.circular(8),
                    child: imageUrl.isNotEmpty
                        ? Image.network(
                      imageUrl,
                      width: 56,
                      height: 56,
                      fit: BoxFit.cover,
                      errorBuilder: (_, _, _) => const Icon(
                        Icons.image_not_supported,
                        size: 56,
                      ),
                    )
                        : const Icon(Icons.image, size: 56),
                  ),
                  title: Text(
                    topDisease,
                    style: const TextStyle(fontWeight: FontWeight.bold),
                  ),
                  subtitle: Text(
                    '${(topConfidence * 100).toStringAsFixed(1)}% • ${_formatDate(createdAt)}',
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
                  onTap: () {
                    if (topPredictions.isNotEmpty) {
                      Navigator.push(
                        context,
                        MaterialPageRoute(
                          builder: (_) => ResultsScreen(
                            topPredictions: topPredictions,
                            severity: severity,
                          ),
                        ),
                      );
                    }
                  },
                ),
              );
            },
          );
        },
      ),
    );
  }
}
import 'package:flutter/material.dart';

import '../theme/app_colors.dart';

class AboutScreen extends StatelessWidget {
  const AboutScreen({super.key});

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('عن DermaAI')),
      body: ListView(
        padding: const EdgeInsets.all(20),
        children: [
          // شعار واسم التطبيق
          Center(
            child: Column(
              children: [
                Container(
                  width: 80,
                  height: 80,
                  decoration: BoxDecoration(
                    color: Theme.of(context).colorScheme.primary.withValues(
                      alpha: 0.15,
                    ),
                    shape: BoxShape.circle,
                  ),
                  child: Icon(
                    Icons.auto_awesome,
                    size: 40,
                    color: Theme.of(context).colorScheme.primary,
                  ),
                ),
                const SizedBox(height: 12),
                const Text(
                  'DermaAI',
                  style: TextStyle(fontSize: 24, fontWeight: FontWeight.bold),
                ),
                const Text(
                  'AI-Powered Skin Health Assistant',
                  style: TextStyle(color: AppColors.muted),
                ),
              ],
            ),
          ),
          const SizedBox(height: 32),

          // وصف المشروع
          Card(
            child: Padding(
              padding: const EdgeInsets.all(16.0),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'عن المشروع',
                    style: Theme.of(context).textTheme.titleMedium?.copyWith(
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                  const SizedBox(height: 8),
                  const Text(
                    'DermaAI هو مشروع تخرج بعنوان "AI-Powered Mobile System '
                    'for Preliminary Skin Cancer Screening and Skin Lesion '
                    'Classification Using Deep Learning"، مقدّم استكمالاً '
                    'لمتطلبات الحصول على درجة البكالوريوس في علوم الحاسب '
                    'ونظم المعلومات.\n\n'
                    'التطبيق مخصص للفحص الأولي التوعوي فقط، ولا يُغني عن '
                    'استشارة طبيب جلدية مختص.',
                    style: TextStyle(height: 1.6),
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(height: 24),
        ],
      ),
    );
  }
}

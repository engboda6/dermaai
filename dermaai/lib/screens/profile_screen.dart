import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import 'package:cloud_firestore/cloud_firestore.dart';

import '../services/auth_service.dart';
import '../services/firestore_service.dart';
import '../theme/app_colors.dart';
import 'reminders_screen.dart';
import 'about_screen.dart';

class ProfileScreen extends StatefulWidget {
  const ProfileScreen({super.key});

  @override
  State<ProfileScreen> createState() => _ProfileScreenState();
}

class _ProfileScreenState extends State<ProfileScreen> {
  bool _isArabic = true;
  bool _isUpdatingLanguage = false;

  Future<void> _toggleLanguage(bool value, String userId) async {
    setState(() {
      _isArabic = value;
      _isUpdatingLanguage = true;
    });

    final firestoreService = context.read<FirestoreService>();
    await firestoreService.updateLanguage(userId, value ? 'ar' : 'en');

    if (mounted) setState(() => _isUpdatingLanguage = false);
  }

  Future<void> _confirmLogout() async {
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('تسجيل الخروج'),
        content: const Text('متأكد إنك بدك تسجّل خروج؟'),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context, false),
            child: const Text('إلغاء'),
          ),
          TextButton(
            onPressed: () => Navigator.pop(context, true),
            child: const Text('تسجيل خروج'),
          ),
        ],
      ),
    );

    if (confirmed == true && mounted) {
      await context.read<AuthService>().logout();
    }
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
      appBar: AppBar(title: const Text('الملف الشخصي')),
      body: FutureBuilder<DocumentSnapshot>(
        future: firestoreService.getUserProfile(userId),
        builder: (context, snapshot) {
          if (snapshot.connectionState == ConnectionState.waiting) {
            return const Center(child: CircularProgressIndicator());
          }

          final data = snapshot.data?.data() as Map<String, dynamic>?;
          final name = data?['name'] as String? ?? 'مستخدم';
          final email = data?['email'] as String? ?? '';
          final language = data?['language'] as String? ?? 'ar';

          // نضبط حالة السويتش أول مرة بس، حسب البيانات المحفوظة
          _isArabic = language == 'ar';

          return ListView(
            padding: const EdgeInsets.all(20),
            children: [
              // بطاقة معلومات المستخدم
              Card(
                child: ListTile(
                  contentPadding: const EdgeInsets.all(16),
                  leading: CircleAvatar(
                    radius: 28,
                    child: Text(
                      name.isNotEmpty ? name[0].toUpperCase() : '?',
                      style: const TextStyle(fontSize: 24),
                    ),
                  ),
                  title: Text(
                    name,
                    style: const TextStyle(
                      fontSize: 18,
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                  subtitle: Text(email),
                ),
              ),
              const SizedBox(height: 24),

              // خيارات القائمة
              _buildMenuItem(Icons.person_outline, 'المعلومات الشخصية'),
              _buildMenuItem(
                Icons.notifications_outlined,
                'التذكيرات',
                onTap: () {
                  Navigator.push(
                    context,
                    MaterialPageRoute(
                      builder: (_) => const RemindersScreen(),
                    ),
                  );
                },
              ),
              _buildMenuItem(Icons.shield_outlined, 'سياسة الخصوصية'),
              _buildMenuItem(Icons.help_outline, 'المساعدة والدعم'),
              _buildMenuItem(
                Icons.info_outline,
                'عن DermaAI',
                onTap: () {
                  Navigator.push(
                    context,
                    MaterialPageRoute(builder: (_) => const AboutScreen()),
                  );
                },
              ),

              const SizedBox(height: 16),

              // مفتاح تبديل اللغة
              Card(
                child: SwitchListTile(
                  title: const Text('اللغة العربية'),
                  value: _isArabic,
                  onChanged: _isUpdatingLanguage
                      ? null
                      : (value) => _toggleLanguage(value, userId),
                ),
              ),

              const SizedBox(height: 24),

              // زر تسجيل الخروج
              SizedBox(
                width: double.infinity,
                child: OutlinedButton.icon(
                  onPressed: _confirmLogout,
                  icon: const Icon(Icons.logout, color: AppColors.danger),
                  label: const Text(
                    'تسجيل الخروج',
                    style: TextStyle(color: AppColors.danger),
                  ),
                  style: OutlinedButton.styleFrom(
                    side: const BorderSide(color: AppColors.danger),
                    padding: const EdgeInsets.symmetric(vertical: 14),
                  ),
                ),
              ),
            ],
          );
        },
      ),
    );
  }

  Widget _buildMenuItem(IconData icon, String title, {VoidCallback? onTap}) {
    return Card(
      margin: const EdgeInsets.only(bottom: 8),
      child: ListTile(
        leading: Icon(icon),
        title: Text(title),
        trailing: const Icon(Icons.chevron_left),
        onTap: onTap ??
                () {
              // هاي الشاشات (المعلومات الشخصية، الخصوصية...) لسا placeholder
              ScaffoldMessenger.of(context).showSnackBar(
                SnackBar(content: Text('$title — قريباً')),
              );
            },
      ),
    );
  }
}
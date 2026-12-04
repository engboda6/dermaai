import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import 'package:cloud_firestore/cloud_firestore.dart';

import '../services/firestore_service.dart';
import '../services/auth_service.dart';
import '../services/notification_service.dart';

class RemindersScreen extends StatefulWidget {
  const RemindersScreen({super.key});

  @override
  State<RemindersScreen> createState() => _RemindersScreenState();
}

class _RemindersScreenState extends State<RemindersScreen> {
  final _titleController = TextEditingController();
  DateTime? _selectedDateTime;

  Future<void> _pickDateTime() async {
    final date = await showDatePicker(
      context: context,
      initialDate: DateTime.now().add(const Duration(days: 1)),
      firstDate: DateTime.now(),
      lastDate: DateTime.now().add(const Duration(days: 365)),
    );
    if (date == null || !mounted) return;

    final time = await showTimePicker(
      context: context,
      initialTime: TimeOfDay.now(),
    );
    if (time == null) return;

    setState(() {
      _selectedDateTime = DateTime(
        date.year,
        date.month,
        date.day,
        time.hour,
        time.minute,
      );
    });
  }

  Future<void> _addReminder() async {
    final title = _titleController.text.trim();
    if (title.isEmpty || _selectedDateTime == null) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('اكتب عنوان التذكير واختار الوقت')),
      );
      return;
    }

    final userId = context.read<AuthService>().currentUser?.uid;
    if (userId == null) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('لازم تسجّل دخول أول')),
      );
      return;
    }

    try {
      final firestoreService = context.read<FirestoreService>();
      final notificationService = context.read<NotificationService>();

      final docRef = await firestoreService.addReminderAndGetRef(
        userId: userId,
        title: title,
        scheduledAt: _selectedDateTime!,
      );

      await notificationService.scheduleReminder(
        id: docRef.id.hashCode,
        title: title,
        scheduledDate: _selectedDateTime!,
      );

      _titleController.clear();
      setState(() => _selectedDateTime = null);

      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(content: Text('تم إضافة التذكير')),
        );
      }
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('صار خطأ: $e')),
        );
      }
    }
  }

  Future<void> _deleteReminder(String reminderId) async {
    final firestoreService = context.read<FirestoreService>();
    final notificationService = context.read<NotificationService>();

    await notificationService.cancelReminder(reminderId.hashCode);
    await firestoreService.updateReminderStatus(reminderId, 'cancelled');
  }

  String _formatDateTime(Timestamp? timestamp) {
    if (timestamp == null) return '';
    final date = timestamp.toDate();
    final hour = date.hour.toString().padLeft(2, '0');
    final minute = date.minute.toString().padLeft(2, '0');
    return '${date.day}/${date.month}/${date.year} - $hour:$minute';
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
      appBar: AppBar(title: const Text('التذكيرات')),
      body: Column(
        children: [
          Padding(
            padding: const EdgeInsets.all(16.0),
            child: Card(
              child: Padding(
                padding: const EdgeInsets.all(16.0),
                child: Column(
                  children: [
                    TextField(
                      controller: _titleController,
                      decoration: const InputDecoration(
                        labelText: 'عنوان التذكير',
                        hintText: 'مثلاً: إعادة فحص المنطقة',
                      ),
                    ),
                    const SizedBox(height: 12),
                    Row(
                      children: [
                        Expanded(
                          child: OutlinedButton.icon(
                            onPressed: _pickDateTime,
                            icon: const Icon(Icons.calendar_today),
                            label: Text(
                              _selectedDateTime == null
                                  ? 'اختار الوقت'
                                  : '${_selectedDateTime!.day}/${_selectedDateTime!.month} - ${_selectedDateTime!.hour}:${_selectedDateTime!.minute.toString().padLeft(2, '0')}',
                            ),
                          ),
                        ),
                        const SizedBox(width: 12),
                        ElevatedButton(
                          onPressed: _addReminder,
                          child: const Text('إضافة'),
                        ),
                      ],
                    ),
                  ],
                ),
              ),
            ),
          ),

          const Divider(),

          Expanded(
            child: StreamBuilder<QuerySnapshot>(
              stream: firestoreService.getUserReminders(userId),
              builder: (context, snapshot) {
                if (snapshot.connectionState == ConnectionState.waiting) {
                  return const Center(child: CircularProgressIndicator());
                }

                final docs = (snapshot.data?.docs ?? []).where((doc) {
                  final data = doc.data() as Map<String, dynamic>;
                  return data['status'] != 'cancelled';
                }).toList();

                if (docs.isEmpty) {
                  return const Center(child: Text('ما في تذكيرات لسا'));
                }

                return ListView.builder(
                  padding: const EdgeInsets.all(16),
                  itemCount: docs.length,
                  itemBuilder: (context, index) {
                    final doc = docs[index];
                    final data = doc.data() as Map<String, dynamic>;

                    final title = data['title'] as String? ?? '';
                    final scheduledAt = data['scheduledAt'] as Timestamp?;

                    return Card(
                      margin: const EdgeInsets.only(bottom: 8),
                      child: ListTile(
                        leading: const Icon(Icons.notifications_active),
                        title: Text(title),
                        subtitle: Text(_formatDateTime(scheduledAt)),
                        trailing: IconButton(
                          icon: const Icon(Icons.delete_outline),
                          onPressed: () => _deleteReminder(doc.id),
                        ),
                      ),
                    );
                  },
                );
              },
            ),
          ),
        ],
      ),
    );
  }

  @override
  void dispose() {
    _titleController.dispose();
    super.dispose();
  }
}